"""Alignment tests against a real (tiny) fast tokenizer, downloaded once from the HF Hub."""

import pytest

from mner.align import SENTENCEPIECE_MARKER, encode_words, subwords_per_word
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
    assert [i for i, _ in labelled] == enc.label_pos
    # Special tokens at both ends are ignored by the loss.
    assert enc.labels[0] == IGNORE_INDEX and enc.labels[-1] == IGNORE_INDEX


def test_truncated_words_are_marked_missing_not_dropped(tokenizer):
    words = ["word"] * 50
    enc = encode_words(words, ["O"] * 50, tokenizer, max_length=12)
    assert len(enc.label_pos) == 50
    assert enc.n_truncated_words > 0
    assert all(i == -1 for i in enc.label_pos[-enc.n_truncated_words :])


CHINESE = ["马云", "在", "杭州", "Paris"]
CHINESE_TAGS = ["B-PER", "O", "B-LOC", "B-LOC"]


def test_default_labels_the_bare_marker(tokenizer):
    enc = encode_words(CHINESE, CHINESE_TAGS, tokenizer, max_length=64)
    tokens = tokenizer.convert_ids_to_tokens(enc.input_ids)
    # The SentencePiece tokenizer starts Chinese words with a bare "▁"; by default that carries the label.
    assert tokens[enc.label_pos[0]] == SENTENCEPIECE_MARKER


def test_skip_marker_moves_label_to_first_real_subword(tokenizer):
    first = encode_words(CHINESE, CHINESE_TAGS, tokenizer, max_length=64)
    skip = encode_words(CHINESE, CHINESE_TAGS, tokenizer, max_length=64, label_subword="skip_marker")
    tokens = tokenizer.convert_ids_to_tokens(skip.input_ids)
    assert skip.input_ids == first.input_ids  # only the label position changes, never the input
    for wid, pos in enumerate(skip.label_pos):
        assert tokens[pos] != SENTENCEPIECE_MARKER
        assert skip.labels[pos] == LABEL2ID[CHINESE_TAGS[wid]]
    # A word that starts with a "▁"-prefixed piece ("▁Par") keeps its first subword.
    assert skip.label_pos[3] == first.label_pos[3]
    assert sum(lab != IGNORE_INDEX for lab in skip.labels) == len(CHINESE)


def test_unknown_label_subword_mode_is_rejected(tokenizer):
    with pytest.raises(ValueError):
        encode_words(CHINESE, None, tokenizer, max_length=64, label_subword="last")


def test_subword_counts_cover_every_word(tokenizer):
    counts = subwords_per_word(["Internationalization", "a"], tokenizer)
    assert len(counts) == 2 and counts[0] >= counts[1] >= 1
