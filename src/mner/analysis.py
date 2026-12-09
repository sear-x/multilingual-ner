"""Error analysis: *how* a model fails in each language, not just how often.

Two views:

1. **Error types** per corpus, from a run's ``predictions.jsonl``. Every gold
   entity the model did not get exactly right is put in one bucket:

   * ``wrong_type``: right words, wrong label (an ORG called a LOC)
   * ``wrong_boundary``: overlaps a prediction, but the edges differ
   * ``missed``: nothing predicted anywhere on it

   Predictions that touch no gold entity at all are ``spurious``.

2. **Fragmentation**: how many subwords the tokenizer cuts each word into, per
   corpus. Languages whose words get chopped into many short pieces tend to
   transfer worse, and this makes that claim checkable.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from mner.align import subwords_per_word
from mner.data.registry import has_split, load_corpus
from mner.spans import Span, tags_to_spans

ERROR_KINDS = ("correct", "wrong_type", "wrong_boundary", "missed", "spurious")


def _overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def classify_errors(gold_tags: list[str], pred_tags: list[str]) -> Counter:
    gold, pred = tags_to_spans(gold_tags), tags_to_spans(pred_tags)
    pred_set = set(pred)
    counts: Counter = Counter()
    for g in gold:
        if g in pred_set:
            counts["correct"] += 1
        elif any(p.start == g.start and p.end == g.end for p in pred):
            counts["wrong_type"] += 1
        elif any(_overlaps(p, g) for p in pred):
            counts["wrong_boundary"] += 1
        else:
            counts["missed"] += 1
    for p in pred:
        if p not in set(gold) and not any(_overlaps(p, g) for g in gold):
            counts["spurious"] += 1
    return counts


def error_table(predictions_path: str | Path) -> pd.DataFrame:
    per_corpus: dict[str, Counter] = defaultdict(Counter)
    with open(predictions_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            per_corpus[rec["corpus"]] += classify_errors(rec["gold"], rec["pred"])
    rows = [
        {"corpus": c, **{k: counts.get(k, 0) for k in ERROR_KINDS}}
        for c, counts in sorted(per_corpus.items())
    ]
    df = pd.DataFrame(rows).set_index("corpus")
    n_gold = df[["correct", "wrong_type", "wrong_boundary", "missed"]].sum(axis=1)
    for k in ("wrong_type", "wrong_boundary", "missed"):
        df[f"{k}_pct"] = (100 * df[k] / n_gold).round(1)
    return df


def fragmentation_table(tokenizer, specs: list[str], split: str = "test") -> pd.DataFrame:
    rows = []
    for spec in specs:
        if not has_split(spec, split):
            continue
        all_counts: list[int] = []
        entity_counts: list[int] = []
        for s in load_corpus(spec, split):
            counts = subwords_per_word(s.tokens, tokenizer)
            all_counts.extend(counts)
            entity_counts.extend(c for c, t in zip(counts, s.tags, strict=True) if t != "O")
        rows.append(
            {
                "corpus": spec,
                "subwords_per_word": sum(all_counts) / max(len(all_counts), 1),
                "subwords_per_entity_word": sum(entity_counts) / max(len(entity_counts), 1),
                "pct_words_split": 100 * sum(c > 1 for c in all_counts) / max(len(all_counts), 1),
            }
        )
    return pd.DataFrame(rows).set_index("corpus").round(3)
