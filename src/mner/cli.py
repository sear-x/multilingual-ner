"""Command-line entry points (installed as ``mner-train``, ``mner-evaluate``, ``mner-analyze``,
``mner-report``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def train_main(argv: list[str] | None = None) -> None:
    from mner.config import RunConfig
    from mner.train import run

    p = argparse.ArgumentParser(description="Fine-tune and evaluate one NER experiment.")
    p.add_argument("--config", required=True, help="YAML file under configs/")
    p.add_argument("--output-root", default="runs", help="where run folders are written")
    p.add_argument(
        "--seed",
        type=int,
        action="append",
        help="seed(s) to run; repeat the flag for several (default: the config's seed)",
    )
    p.add_argument("--no-save-model", action="store_true", help="skip saving model weights")
    args = p.parse_args(argv)

    for seed in args.seed or [None]:
        cfg = RunConfig.from_yaml(args.config, seed=seed)
        run(cfg, args.output_root, keep_model=not args.no_save_model)


def evaluate_main(argv: list[str] | None = None) -> None:
    from mner.evaluate import evaluate_specs
    from mner.modeling import load_tokenizer_and_model

    p = argparse.ArgumentParser(description="Score a saved model on extra test corpora.")
    p.add_argument("--model", required=True, help="a run's model/ folder")
    p.add_argument("--corpus", action="append", required=True, help="e.g. uner:de_pud (repeatable)")
    p.add_argument("--split", default="test")
    p.add_argument("--out", help="write scores to this JSON file")
    args = p.parse_args(argv)

    import torch

    tokenizer, model = load_tokenizer_and_model(args.model)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    scores = evaluate_specs(model, tokenizer, args.corpus, args.split)
    if args.out:
        Path(args.out).write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")


def analyze_main(argv: list[str] | None = None) -> None:
    from transformers import AutoTokenizer

    from mner.analysis import error_table, fragmentation_table

    p = argparse.ArgumentParser(description="Error types and tokenizer fragmentation for one run.")
    p.add_argument("--run", required=True, help="a run folder containing predictions.jsonl")
    p.add_argument(
        "--tokenizer", help="tokenizer for the fragmentation table (default: the run's model/ folder)"
    )
    args = p.parse_args(argv)

    run_dir = Path(args.run)
    errors = error_table(run_dir / "predictions.jsonl")
    errors.to_csv(run_dir / "errors.csv")
    print(errors.to_string())

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(args.tokenizer or str(run_dir / "model"))
    frag = fragmentation_table(tok, list(metrics["test"]))
    frag.to_csv(run_dir / "fragmentation.csv")
    print(frag.to_string())


def report_main(argv: list[str] | None = None) -> None:
    import pandas as pd

    from mner.report import f1_long_table, f1_summary, load_runs, plot_fragmentation, plot_transfer

    p = argparse.ArgumentParser(description="Build result tables and figures from finished runs.")
    p.add_argument("--runs", default="results", help="folder of run folders")
    p.add_argument("--out", default="docs", help="where tables and figures go")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit(f"no metrics.json found under {args.runs}/*/")
    long = f1_long_table(runs)
    long.to_csv(out / "f1_all_runs.csv", index=False)

    uner = long[long["corpus"].str.startswith("uner:")]
    wiki = long[long["corpus"].str.startswith("wikiann:")]
    sections = []
    for label, part in (("Universal NER (gold labels)", uner), ("WikiAnn (silver labels)", wiki)):
        if not part.empty:
            sections.append(
                f"### {label}\n\nEntity F1 × 100, mean ± std over seeds.\n\n"
                + f1_summary(part).to_markdown()
                + "\n"
            )
    (out / "results_tables.md").write_text("\n".join(sections), encoding="utf-8")

    configs = sorted(long["config"].unique())
    uner_en = [c for c in ("uner_en_xlmr-large", "uner_en_xlmr-base", "uner_en_mbert") if c in configs]
    plot_transfer(
        uner,
        uner_en,
        out / "fig_uner_zero_shot.png",
        "Trained on English only (UNER en_ewt), tested on every UNER treebank",
        "uner:en_ewt",
    )
    uner_cmp = [c for c in ("uner_multi_xlmr-base", "uner_en_xlmr-base") if c in configs]
    plot_transfer(
        uner,
        uner_cmp,
        out / "fig_uner_multi_vs_en.png",
        "Multilingual training vs English-only (XLM-R base)",
        "uner:en_ewt",
    )
    label_fix = [
        c
        for c in (
            "uner_en_xlmr-large_skipmark",
            "uner_en_xlmr-large",
            "uner_en_xlmr-base_skipmark",
            "uner_en_xlmr-base",
        )
        if c in configs
    ]
    plot_transfer(
        uner,
        label_fix,
        out / "fig_uner_label_fix.png",
        'English-only XLM-R: label on the first subword vs on the first real subword ("_skipmark")',
        "uner:en_ewt",
    )
    wiki_en = [c for c in ("wikiann_en_xlmr-base", "wikiann_en_mbert") if c in configs]
    plot_transfer(
        wiki,
        wiki_en,
        out / "fig_wikiann_zero_shot.png",
        "Trained on English WikiAnn, tested on 16 languages",
        "wikiann:en",
    )

    for run_dir in sorted(Path(args.runs).glob("*__seed42")):
        frag_csv = run_dir / "fragmentation.csv"
        if frag_csv.exists():
            name = run_dir.name.split("__")[0]
            frag = pd.read_csv(frag_csv, index_col="corpus")
            f1 = long[(long["config"] == name)].groupby("corpus")["f1"].mean()
            rho = plot_fragmentation(frag, f1, out / f"fig_fragmentation_{name}.png", name)
            print(f"{name}: Spearman(subwords per entity word, F1) = {rho:.2f}")
    print(f"wrote tables and figures to {out}/")
