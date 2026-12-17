import pytest

pytestmark = pytest.mark.model

HEADLINES = [
    ("Company X misses earnings estimates, shares plunge 20%", "negative"),
    ("Company X beats revenue expectations and raises full-year guidance", "positive"),
    ("Company X will hold its annual shareholder meeting on Tuesday", "neutral"),
]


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
