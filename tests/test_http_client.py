from fastapi.testclient import TestClient

from src.api.app import MAX_BATCH, create_app
from src.sentiment import http_client
from src.sentiment.http_client import HttpAnalyzer
from tests.test_api import FakeAnalyzer


def test_max_batch_matches_api():
    assert http_client.MAX_BATCH == MAX_BATCH


class NoTimeout:
    """TestClient warns on timeout=; requests.Session needs it. Drop it in tests."""
    def __init__(self, client):
        self.client = client

    def post(self, url, json, timeout):
        return self.client.post(url, json=json)


def test_batches_through_the_real_api():
    with TestClient(create_app(analyzer_factory=FakeAnalyzer)) as client:
        analyzer = HttpAnalyzer("http://testserver", session=NoTimeout(client))
        results = analyzer.analyze_batch(["stocks plunge"] + ["calm day"] * 70)  # two requests
        long_text = analyzer.analyze("x" * 20_000)  # truncated, not rejected
    assert len(results) == 71
    assert results[0].label == "negative" and results[1].label == "neutral"
    assert long_text.label == "neutral"
