"""Collect finished runs into tables and figures for ``docs/REPORT.md``.

Input: a folder of run directories, each with a ``metrics.json``. Runs with the
same config name but different seeds are averaged (mean and standard deviation).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def load_runs(runs_dir: str | Path) -> list[dict]:
    runs = []
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        with open(path, encoding="utf-8") as fh:
            runs.append(json.load(fh))
    return runs


def f1_long_table(runs: list[dict]) -> pd.DataFrame:
    """One row per (config, seed, test corpus)."""
    rows = []
    for r in runs:
        for corpus, s in r["test"].items():
            if s.get("f1") is None:
                continue
            rows.append(
                {
                    "config": r["config"]["name"],
                    "seed": r["config"]["seed"],
                    "corpus": corpus,
                    "lang": s.get("lang"),
                    "f1": s["f1"],
                    "support": s["support"],
                }
            )
    return pd.DataFrame(rows)


def f1_summary(long: pd.DataFrame) -> pd.DataFrame:
    """Corpus x config table of 'mean ± std' F1 (x100), plus the seed count."""
    g = long.groupby(["corpus", "config"])["f1"]
    stats = pd.DataFrame({"mean": g.mean() * 100, "std": g.std(ddof=0) * 100, "n": g.count()})

    def fmt(row) -> str:
        return f"{row['mean']:.1f}" if row["n"] < 2 else f"{row['mean']:.1f} ± {row['std']:.1f}"

    stats["cell"] = stats.apply(fmt, axis=1)
    return stats["cell"].unstack("config").fillna("")


def plot_transfer(
    long: pd.DataFrame, configs: list[str], out_path: str | Path, title: str, source_corpus: str | None = None
) -> None:
    """Grouped bars: F1 per test corpus for each config, sorted by the first config's score."""
    sub = long[long["config"].isin(configs)]
    if sub.empty:
        return
    means = sub.groupby(["corpus", "config"])["f1"].mean().unstack("config")[configs] * 100
    means = means.sort_values(configs[0], ascending=False)
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(means)), 3.6), dpi=150)
    means.plot.bar(ax=ax, width=0.8)
    ax.set_ylabel("Entity F1 (strict)")
    ax.set_xlabel("")
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=10, pad=24)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, frameon=False, ncols=len(configs), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    labels = [c.split(":", 1)[1] for c in means.index]
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    if source_corpus and source_corpus in means.index:
        pos = list(means.index).index(source_corpus)
        ax.get_xticklabels()[pos].set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fragmentation(frag: pd.DataFrame, f1: pd.Series, out_path: str | Path, title: str) -> float:
    """Scatter of subwords-per-entity-word vs F1; returns the Spearman correlation."""
    joined = frag.join(f1.rename("f1"), how="inner").dropna()
    if len(joined) < 3:
        return float("nan")
    rho = joined["subwords_per_entity_word"].corr(joined["f1"], method="spearman")
    fig, ax = plt.subplots(figsize=(4.8, 3.6), dpi=150)
    ax.scatter(joined["subwords_per_entity_word"], joined["f1"] * 100, s=18)
    for corpus, row in joined.iterrows():
        ax.annotate(
            corpus.split(":", 1)[1],
            (row["subwords_per_entity_word"], row["f1"] * 100),
            fontsize=7,
            xytext=(3, 2),
            textcoords="offset points",
        )
    ax.set_xlabel("Subwords per entity word")
    ax.set_ylabel("Entity F1")
    ax.set_title(f"{title}  (Spearman ρ = {rho:.2f})", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return float(rho)
