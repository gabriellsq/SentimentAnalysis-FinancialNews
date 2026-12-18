import pytest

from src.sentiment.smoke import HEADLINES

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def analyzer():
    from src.sentiment.analyzer import SentimentAnalyzer
    return SentimentAnalyzer()


@pytest.mark.parametrize("text,expected", HEADLINES)
def test_known_headlines(analyzer, text, expected):
    assert analyzer.analyze(text).label == expected


def test_batch_matches_single(analyzer):
    texts = [t for t, _ in HEADLINES]
    batch = analyzer.analyze_batch(texts, batch_size=2)
    assert [r.label for r in batch] == [e for _, e in HEADLINES]
