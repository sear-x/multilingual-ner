"""Alignment tests against a real (tiny) fast tokenizer, downloaded once from the HF Hub."""

import pytest

from mner.align import encode_words, subwords_per_word
from mner.labels import IGNORE_INDEX, LABEL2ID

pytestmark = pytest.mark.network
TINY = "hf-internal-testing/tiny-xlm-roberta"


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TINY)


def test_only_first_subword_of_each_word_is_labelled(tokenizer):
    words = ["Internationalization", "in", "Constantinople"]
    tags = ["O", "O", "B-LOC"]
    enc = encode_words(words, tags, tokenizer, max_length=64)
    labelled = [(i, lab) for i, lab in enumerate(enc.labels) if lab != IGNORE_INDEX]
    assert [lab for _, lab in labelled] == [LABEL2ID[t] for t in tags]
    assert [i for i, _ in labelled] == enc.first_subword
    # Special tokens at both ends are ignored by the loss.
    assert enc.labels[0] == IGNORE_INDEX and enc.labels[-1] == IGNORE_INDEX


def test_truncated_words_are_marked_missing_not_dropped(tokenizer):
    words = ["word"] * 50
    enc = encode_words(words, ["O"] * 50, tokenizer, max_length=12)
    assert len(enc.first_subword) == 50
    assert enc.n_truncated_words > 0
    assert all(i == -1 for i in enc.first_subword[-enc.n_truncated_words :])


def test_subword_counts_cover_every_word(tokenizer):
    counts = subwords_per_word(["Internationalization", "a"], tokenizer)
    assert len(counts) == 2 and counts[0] >= counts[1] >= 1
