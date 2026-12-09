"""Entity-level scoring with seqeval in strict IOB2 mode.

Strict mode only counts an entity as correct when its type *and* both
boundaries match the gold span exactly, which is the standard for NER papers
(CoNLL-style exact match).
"""

from __future__ import annotations

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from mner.labels import ENTITY_TYPES, repair_iob2


def entity_scores(gold: list[list[str]], pred: list[list[str]]) -> dict:
    if len(gold) != len(pred):
        raise ValueError(f"{len(gold)} gold sentences vs {len(pred)} predicted")
    for g, p in zip(gold, pred, strict=True):
        if len(g) != len(p):
            raise ValueError("gold and predicted tag sequences differ in length")

    gold = [repair_iob2(s) for s in gold]
    pred = [repair_iob2(s) for s in pred]
    n_gold_entities = sum(t.startswith("B-") for s in gold for t in s)
    if n_gold_entities == 0:
        return {"precision": None, "recall": None, "f1": None, "support": 0, "per_type": {}}

    report = classification_report(gold, pred, mode="strict", scheme=IOB2, output_dict=True, zero_division=0)
    micro = report["micro avg"]
    per_type = {
        etype: {k: float(report[etype][k]) for k in ("precision", "recall", "f1-score")}
        | {"support": int(report[etype]["support"])}
        for etype in ENTITY_TYPES
        if etype in report
    }
    return {
        "precision": float(micro["precision"]),
        "recall": float(micro["recall"]),
        "f1": float(micro["f1-score"]),
        "support": int(micro["support"]),
        "per_type": per_type,
    }
