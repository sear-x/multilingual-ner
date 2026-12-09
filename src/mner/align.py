"""Word <-> subword alignment.

The corpora label *words*; the transformer sees *subwords*. The convention used
here (and in the original BERT NER setup) is:

* the first subword of each word carries the word's label;
* every other subword, and the special tokens, get ``IGNORE_INDEX`` so the loss
  skips them;
* at prediction time the label of a word is read from its first subword.

Words that disappear entirely (some tokenizers drop zero-width or control
characters) or fall beyond ``max_length`` get no subword. They are predicted as
``O`` so evaluation still scores every gold word: truncation costs recall
instead of being silently hidden.
"""

from __future__ import annotations

from dataclasses import dataclass

from mner.data.types import Sentence
from mner.labels import IGNORE_INDEX, LABEL2ID


@dataclass
class Encoded:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    # first_subword[w] = index of word w's first subword, or -1 if it has none.
    first_subword: list[int]

    @property
    def n_truncated_words(self) -> int:
        return sum(1 for i in self.first_subword if i < 0)


def encode_words(words: list[str], tags: list[str] | None, tokenizer, max_length: int) -> Encoded:
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=max_length)
    word_ids = enc.word_ids()
    first_subword = [-1] * len(words)
    labels: list[int] = []
    prev = None
    for pos, wid in enumerate(word_ids):
        if wid is None or wid == prev:
            labels.append(IGNORE_INDEX)
        else:
            first_subword[wid] = pos
            labels.append(LABEL2ID[tags[wid]] if tags is not None else IGNORE_INDEX)
        prev = wid
    return Encoded(list(enc["input_ids"]), list(enc["attention_mask"]), labels, first_subword)


def encode_sentence(sentence: Sentence, tokenizer, max_length: int) -> Encoded:
    return encode_words(sentence.tokens, sentence.tags, tokenizer, max_length)


def subwords_per_word(words: list[str], tokenizer) -> list[int]:
    """How many subwords each word becomes (no truncation). Used for the fragmentation analysis."""
    enc = tokenizer(words, is_split_into_words=True, add_special_tokens=False, truncation=False)
    counts = [0] * len(words)
    for wid in enc.word_ids():
        if wid is not None:
            counts[wid] += 1
    return counts
