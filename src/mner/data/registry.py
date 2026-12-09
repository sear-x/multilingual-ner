"""One entry point for every corpus: ``load_corpus("uner:en_ewt", "train")``."""

from __future__ import annotations

import random

from mner.data import uner, wikiann
from mner.data.types import Sentence

SPLITS = ("train", "dev", "test")


def parse_spec(spec: str) -> tuple[str, str]:
    """``"uner:en_ewt"`` -> ``("uner", "en_ewt")``."""
    source, sep, name = spec.partition(":")
    if not sep or source not in {"uner", "wikiann"} or not name:
        raise ValueError(f"corpus spec must look like 'uner:en_ewt' or 'wikiann:hi', got {spec!r}")
    return source, name


def has_split(spec: str, split: str) -> bool:
    source, name = parse_spec(spec)
    if source == "uner":
        return split in uner.splits(name)
    return split in SPLITS


def load_corpus(spec: str, split: str, limit: int | None = None, seed: int = 0) -> list[Sentence]:
    """Load one split of one corpus.

    ``limit`` keeps a reproducible random sample, used for smoke runs and for
    equal-size multilingual mixes.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    source, name = parse_spec(spec)
    sentences = uner.load(name, split) if source == "uner" else wikiann.load(name, split)
    if limit is not None and limit < len(sentences):
        rng = random.Random(seed)
        sentences = rng.sample(sentences, limit)
    return sentences


def load_many(specs: list[str], split: str, limit: int | None = None, seed: int = 0) -> list[Sentence]:
    out: list[Sentence] = []
    for spec in specs:
        out.extend(load_corpus(spec, split, limit=limit, seed=seed))
    return out
