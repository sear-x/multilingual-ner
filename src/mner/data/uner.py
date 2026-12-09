"""Universal NER (UNER v1): gold, human-annotated PER/ORG/LOC over Universal Dependencies text.

The Hugging Face copy of UNER relies on a loading script, which recent versions of
``datasets`` no longer run, so this module reads the official ``.iob2`` files
straight from the UNER GitHub organisation.

Paper: Mayhew et al., 2024, "Universal NER: A Gold-Standard Multilingual Named
Entity Recognition Benchmark" (NAACL). Licence: CC BY-SA 4.0.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from mner.data.cache import data_dir, fetch
from mner.data.types import Sentence
from mner.labels import normalize_tag

_PREFIX = "https://raw.githubusercontent.com/UniversalNER/"

# treebank -> (GitHub repo, branch, splits it ships)
TREEBANKS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "ceb_gja": ("UNER_Cebuano-GJA", "master", ("test",)),
    "zh_gsd": ("UNER_Chinese-GSD", "master", ("train", "dev", "test")),
    "zh_gsdsimp": ("UNER_Chinese-GSDSIMP", "master", ("train", "dev", "test")),
    "zh_pud": ("UNER_Chinese-PUD", "master", ("test",)),
    "hr_set": ("UNER_Croatian-SET", "main", ("train", "dev", "test")),
    "da_ddt": ("UNER_Danish-DDT", "main", ("train", "dev", "test")),
    "en_ewt": ("UNER_English-EWT", "master", ("train", "dev", "test")),
    "en_pud": ("UNER_English-PUD", "master", ("test",)),
    "de_pud": ("UNER_German-PUD", "master", ("test",)),
    "pt_bosque": ("UNER_Portuguese-Bosque", "master", ("train", "dev", "test")),
    "pt_pud": ("UNER_Portuguese-PUD", "master", ("test",)),
    "ru_pud": ("UNER_Russian-PUD", "master", ("test",)),
    "sr_set": ("UNER_Serbian-SET", "main", ("train", "dev", "test")),
    "sk_snk": ("UNER_Slovak-SNK", "master", ("train", "dev", "test")),
    "sv_pud": ("UNER_Swedish-PUD", "master", ("test",)),
    "sv_talbanken": ("UNER_Swedish-Talbanken", "master", ("train", "dev", "test")),
    "tl_trg": ("UNER_Tagalog-TRG", "master", ("test",)),
    "tl_ugnayan": ("UNER_Tagalog-Ugnayan", "master", ("test",)),
}


def splits(treebank: str) -> tuple[str, ...]:
    return TREEBANKS[treebank][2]


def parse_iob2(lines: Iterable[str], treebank: str) -> list[Sentence]:
    """Parse UNER's CoNLL-style ``.iob2`` format.

    Columns: index, token, tag, misc, annotator. ``#`` lines carry metadata; a
    blank line ends a sentence.
    """
    lang = treebank.split("_")[0]
    sentences: list[Sentence] = []
    tokens: list[str] = []
    tags: list[str] = []
    sent_id = ""

    def flush() -> None:
        nonlocal tokens, tags, sent_id
        if tokens:
            sentences.append(Sentence(tokens, tags, lang, f"uner:{treebank}", sent_id))
        tokens, tags, sent_id = [], [], ""

    for raw in lines:
        line = raw.rstrip("\n").rstrip("\r")
        if not line.strip():
            flush()
            continue
        if line.startswith("#"):
            if line.startswith("# sent_id"):
                sent_id = line.split("=", 1)[1].strip()
            continue
        cols = line.split("\t")
        if len(cols) < 3:
            raise ValueError(f"{treebank}: malformed line {line!r}")
        # Multi-word token ranges (1-2) and empty nodes (1.1) carry no tag of their own.
        if "-" in cols[0] or "." in cols[0]:
            continue
        tokens.append(cols[1])
        tags.append(normalize_tag(cols[2]))
    flush()
    return sentences


def load(treebank: str, split: str) -> list[Sentence]:
    if treebank not in TREEBANKS:
        raise KeyError(f"unknown UNER treebank {treebank!r}; known: {sorted(TREEBANKS)}")
    repo, branch, available = TREEBANKS[treebank]
    if split not in available:
        raise KeyError(f"UNER {treebank} has no {split!r} split (has {available})")
    filename = f"{treebank}-ud-{split}.iob2"
    path: Path = fetch(f"{_PREFIX}{repo}/{branch}/{filename}", data_dir() / "uner" / filename)
    with open(path, encoding="utf-8") as fh:
        return parse_iob2(fh, treebank)
