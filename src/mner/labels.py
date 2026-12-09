"""The shared IOB2 tag set used by every corpus in this project.

Universal NER and WikiAnn both annotate the same three entity types, so one label
space covers all training and evaluation data. Anything outside it (for example
UNER's rare ``OTH`` tag) is mapped to ``O``, following the UNER authors' own
preprocessing.
"""

from __future__ import annotations

ENTITY_TYPES: tuple[str, ...] = ("PER", "ORG", "LOC")

LABELS: tuple[str, ...] = ("O",) + tuple(
    f"{prefix}-{etype}" for etype in ENTITY_TYPES for prefix in ("B", "I")
)
LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = dict(enumerate(LABELS))

# Ignored by the cross-entropy loss in PyTorch / transformers.
IGNORE_INDEX = -100


def normalize_tag(tag: str) -> str:
    """Map any raw corpus tag onto the shared label set."""
    tag = tag.strip()
    if tag in LABEL2ID:
        return tag
    return "O"


def repair_iob2(tags: list[str]) -> list[str]:
    """Turn an ``I-X`` that does not continue an entity of type X into ``B-X``.

    Models (and occasionally annotators) produce such sequences; seqeval would
    otherwise silently treat them differently in strict and lenient modes.
    """
    fixed: list[str] = []
    prev = "O"
    for tag in tags:
        if tag.startswith("I-") and prev[2:] != tag[2:]:
            tag = "B-" + tag[2:]
        fixed.append(tag)
        prev = tag
    return fixed
