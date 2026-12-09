import pytest

from mner.analysis import classify_errors
from mner.metrics import entity_scores
from mner.spans import Span, tags_to_spans


def test_tags_to_spans():
    tags = ["B-PER", "I-PER", "O", "B-LOC", "B-LOC", "I-ORG"]
    assert tags_to_spans(tags) == [Span("PER", 0, 2), Span("LOC", 3, 4), Span("LOC", 4, 5), Span("ORG", 5, 6)]


def test_perfect_prediction_scores_one():
    gold = [["B-PER", "I-PER", "O", "B-LOC"]]
    s = entity_scores(gold, gold)
    assert s["f1"] == pytest.approx(1.0) and s["support"] == 2


def test_strict_mode_gives_no_credit_for_partial_spans():
    gold = [["B-PER", "I-PER", "O", "B-LOC"]]
    pred = [["B-PER", "O", "O", "B-LOC"]]  # person span cut short
    s = entity_scores(gold, pred)
    assert s["precision"] == pytest.approx(0.5)
    assert s["recall"] == pytest.approx(0.5)
    assert s["per_type"]["PER"]["f1-score"] == pytest.approx(0.0)


def test_no_gold_entities_returns_none_instead_of_a_fake_score():
    s = entity_scores([["O", "O"]], [["B-PER", "O"]])
    assert s["f1"] is None and s["support"] == 0


def test_length_mismatch_is_an_error():
    with pytest.raises(ValueError):
        entity_scores([["O", "O"]], [["O"]])


def test_error_buckets():
    gold = ["B-PER", "I-PER", "O", "B-ORG", "O", "B-LOC", "I-LOC", "O", "B-PER", "O"]
    pred = ["B-PER", "I-PER", "O", "B-LOC", "O", "B-LOC", "O", "O", "O", "B-ORG"]
    c = classify_errors(gold, pred)
    assert c["correct"] == 1  # the first person
    assert c["wrong_type"] == 1  # ORG predicted as LOC
    assert c["wrong_boundary"] == 1  # LOC cut short
    assert c["missed"] == 1  # second person
    assert c["spurious"] == 1  # ORG out of nowhere
