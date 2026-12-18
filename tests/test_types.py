import pytest

from src.sentiment.types import probs_to_result


def test_negative_wins():
    r = probs_to_result([0.1, 0.7, 0.2])
    assert r.label == "negative"
    assert r.score == pytest.approx(0.7)
    assert (r.positive, r.negative, r.neutral) == (0.1, 0.7, 0.2)


def test_positive_wins():
    assert probs_to_result([0.8, 0.1, 0.1]).label == "positive"


def test_neutral_wins():
    assert probs_to_result([0.2, 0.2, 0.6]).label == "neutral"


def test_wrong_length_raises():
    with pytest.raises(ValueError):
        probs_to_result([0.5, 0.5])
