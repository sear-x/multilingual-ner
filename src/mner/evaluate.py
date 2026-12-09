"""Score a trained model on one or more test corpora, keeping per-sentence predictions."""

from __future__ import annotations

import json
from pathlib import Path

from mner.data.registry import has_split, load_corpus
from mner.metrics import entity_scores
from mner.modeling import predict_words


def evaluate_specs(
    model,
    tokenizer,
    specs: list[str],
    split: str = "test",
    limit: int | None = None,
    batch_size: int = 64,
    max_length: int = 256,
    predictions_path: Path | None = None,
) -> dict[str, dict]:
    """Return ``{corpus_spec: scores}``; optionally write every prediction as JSON lines."""
    results: dict[str, dict] = {}
    pred_fh = open(predictions_path, "w", encoding="utf-8") if predictions_path else None
    try:
        for spec in specs:
            if not has_split(spec, split):
                continue
            sentences = load_corpus(spec, split, limit=limit)
            preds = predict_words(model, tokenizer, [s.tokens for s in sentences], batch_size, max_length)
            scores = entity_scores([s.tags for s in sentences], preds)
            scores["n_sentences"] = len(sentences)
            scores["lang"] = sentences[0].lang if sentences else None
            results[spec] = scores
            if pred_fh:
                for s, p in zip(sentences, preds, strict=True):
                    record = {
                        "corpus": spec,
                        "lang": s.lang,
                        "id": s.sent_id,
                        "tokens": s.tokens,
                        "gold": s.tags,
                        "pred": p,
                    }
                    pred_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            f1 = scores["f1"]
            print(f"  {spec:<22} F1={'n/a' if f1 is None else f'{f1:.3f}'}  ({len(sentences)} sents)")
    finally:
        if pred_fh:
            pred_fh.close()
    return results
