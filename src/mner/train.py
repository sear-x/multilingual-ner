"""Fine-tune a multilingual encoder for NER, pick the best epoch on dev, then score every test set.

Everything a run produces goes in ``<output_root>/<name>__seed<seed>/``:

* ``config.yaml``         the exact configuration used
* ``metrics.json``        dev curve, best dev score, test scores per corpus, environment
* ``predictions.jsonl``   every test prediction (for error analysis)
* ``model/``              the best checkpoint and its tokenizer
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
import yaml
from transformers import (
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from mner.config import RunConfig
from mner.data.registry import load_many
from mner.evaluate import evaluate_specs
from mner.labels import ID2LABEL, IGNORE_INDEX
from mner.metrics import entity_scores
from mner.modeling import LABEL_SUBWORD_ATTR, EncodedDataset, load_tokenizer_and_model


def _precision_flags(choice: str) -> dict:
    cuda = torch.cuda.is_available()
    if choice == "fp32" or not cuda:
        return {}
    if choice == "bf16" or (choice == "auto" and torch.cuda.is_bf16_supported()):
        return {"bf16": True}
    return {"fp16": True}


def _compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    gold_seqs, pred_seqs = [], []
    for p_row, l_row in zip(preds, labels, strict=True):
        keep = l_row != IGNORE_INDEX
        gold_seqs.append([ID2LABEL[int(x)] for x in l_row[keep]])
        pred_seqs.append([ID2LABEL[int(x)] for x in p_row[keep]])
    s = entity_scores(gold_seqs, pred_seqs)
    return {"precision": s["precision"] or 0.0, "recall": s["recall"] or 0.0, "f1": s["f1"] or 0.0}


def _environment() -> dict:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": gpu,
    }


def run(cfg: RunConfig, output_root: str | Path, keep_model: bool = True) -> dict:
    started = time.time()
    set_seed(cfg.seed)
    out = Path(output_root) / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False, allow_unicode=True)

    print(f"[{cfg.run_id}] loading {cfg.model}")
    tokenizer, model = load_tokenizer_and_model(cfg.model)

    train_sents = load_many(cfg.train, "train", limit=cfg.train_limit, seed=cfg.seed)
    dev_sents = load_many(cfg.dev, "dev", limit=cfg.dev_limit, seed=cfg.seed)
    setattr(model.config, LABEL_SUBWORD_ATTR, cfg.label_subword)
    train_ds = EncodedDataset(train_sents, tokenizer, cfg.max_length, cfg.label_subword)
    dev_ds = EncodedDataset(dev_sents, tokenizer, cfg.max_length, cfg.label_subword)
    print(
        f"[{cfg.run_id}] {len(train_ds)} train / {len(dev_ds)} dev sentences; "
        f"{train_ds.n_truncated_words} train words lost to truncation"
    )

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        disable_tqdm=not sys.stderr.isatty(),  # plain logs when written to a file
        seed=cfg.seed,
        data_seed=cfg.seed,
        dataloader_num_workers=2 if torch.cuda.is_available() else 0,
        **_precision_flags(cfg.precision),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=_compute_metrics,
    )
    trainer.train()
    best_dev = trainer.evaluate()

    print(f"[{cfg.run_id}] test evaluation")
    test = evaluate_specs(
        trainer.model,
        tokenizer,
        cfg.test,
        "test",
        cfg.test_limit,
        cfg.eval_batch_size,
        cfg.max_length,
        out / "predictions.jsonl",
    )

    if keep_model:
        trainer.save_model(str(out / "model"))
        tokenizer.save_pretrained(str(out / "model"))
    shutil.rmtree(out / "checkpoints", ignore_errors=True)

    metrics = {
        "run_id": cfg.run_id,
        "config": cfg.to_dict(),
        "n_train": len(train_ds),
        "n_dev": len(dev_ds),
        "best_dev": {k.removeprefix("eval_"): v for k, v in best_dev.items()},
        "history": trainer.state.log_history,
        "test": test,
        "environment": _environment(),
        "minutes": round((time.time() - started) / 60, 1),
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    print(f"[{cfg.run_id}] done in {metrics['minutes']} min -> {out}")
    return metrics
