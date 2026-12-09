"""Word <-> subword alignment.

The corpora label *words*; the transformer sees *subwords*. The convention used
here (and in the original BERT NER setup) is:

* one subword per word carries the word's label: by default the first one;
* every other subword, and the special tokens, get ``IGNORE_INDEX`` so the loss
  skips them;
* at prediction time the label of a word is read from that same subword.

``label_subword="skip_marker"`` changes which subword carries the label. SentencePiece
tokenizers (XLM-R) start a word with a bare ``▁`` token whenever the word's first
characters do not form a ``▁``-prefixed piece. That happens for most Chinese words but
rarely for English ones, so with the default the label of a Chinese word sits on a token
with no characters in it. ``skip_marker`` moves the label to the next subword in that
case. Tokenizers without the marker (WordPiece, as in mBERT) are unaffected.

Words that disappear entirely (some tokenizers drop zero-width or control
characters) or fall beyond ``max_length`` get no subword. They are predicted as
``O`` so evaluation still scores every gold word: truncation costs recall
instead of being silently hidden.
"""

from __future__ import annotations

from dataclasses import dataclass

from mner.data.types import Sentence
from mner.labels import IGNORE_INDEX, LABEL2ID

LABEL_SUBWORD_MODES = ("first", "skip_marker")
SENTENCEPIECE_MARKER = "▁"


@dataclass
class Encoded:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    # label_pos[w] = index of the subword that carries word w's label, or -1 if it has none.
    label_pos: list[int]

    @property
    def n_truncated_words(self) -> int:
        return sum(1 for i in self.label_pos if i < 0)


def _check_mode(label_subword: str) -> None:
    if label_subword not in LABEL_SUBWORD_MODES:
        raise ValueError(f"label_subword must be one of {LABEL_SUBWORD_MODES}, got {label_subword!r}")


def encode_words(
    words: list[str],
    tags: list[str] | None,
    tokenizer,
    max_length: int,
    label_subword: str = "first",
) -> Encoded:
    _check_mode(label_subword)
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=max_length)
    word_ids = enc.word_ids()
    tokens = enc.tokens()
    label_pos = [-1] * len(words)
    for pos, wid in enumerate(word_ids):
        if wid is None:
            continue
        if label_pos[wid] < 0:
            label_pos[wid] = pos
        elif (
            label_subword == "skip_marker"
            and label_pos[wid] == pos - 1
            and tokens[label_pos[wid]] == SENTENCEPIECE_MARKER
        ):
            label_pos[wid] = pos  # the word's first subword was a bare marker: use the next one

    labels = [IGNORE_INDEX] * len(word_ids)
    if tags is not None:
        for wid, pos in enumerate(label_pos):
            if pos >= 0:
                labels[pos] = LABEL2ID[tags[wid]]
    return Encoded(list(enc["input_ids"]), list(enc["attention_mask"]), labels, label_pos)


def encode_sentence(sentence: Sentence, tokenizer, max_length: int, label_subword: str = "first") -> Encoded:
    return encode_words(sentence.tokens, sentence.tags, tokenizer, max_length, label_subword)


def subwords_per_word(words: list[str], tokenizer) -> list[int]:
    """How many subwords each word becomes (no truncation). Used for the fragmentation analysis."""
    enc = tokenizer(words, is_split_into_words=True, add_special_tokens=False, truncation=False)
    counts = [0] * len(words)
    for wid in enc.word_ids():
        if wid is not None:
            counts[wid] += 1
    return counts
