"""WikiAnn (Pan et al., 2017; Rahimi et al., 2019 splits): silver-standard PER/ORG/LOC
for 176 languages, derived automatically from Wikipedia links.

Labels are noisier than UNER's, so it is used for breadth (languages UNER does
not cover, including Hindi from the original version of this project), and the
report never mixes UNER and WikiAnn numbers in one comparison.
"""

from __future__ import annotations

from mner.data.cache import data_dir
from mner.data.types import Sentence
from mner.labels import normalize_tag

HF_ID = "unimelb-nlp/wikiann"
_SPLIT_NAMES = {"train": "train", "dev": "validation", "test": "test"}


def load(lang: str, split: str) -> list[Sentence]:
    from datasets import load_dataset  # heavy import, only when needed

    ds = load_dataset(HF_ID, lang, split=_SPLIT_NAMES[split], cache_dir=str(data_dir() / "hf"))
    names = ds.features["ner_tags"].feature.names
    return [
        Sentence(
            tokens=list(row["tokens"]),
            tags=[normalize_tag(names[t]) for t in row["ner_tags"]],
            lang=lang,
            corpus=f"wikiann:{lang}",
            sent_id=str(i),
        )
        for i, row in enumerate(ds)
    ]
