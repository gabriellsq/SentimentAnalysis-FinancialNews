import pytest
from fastapi.testclient import TestClient

from src.api.app import MAX_BATCH, create_app
from src.sentiment.types import probs_to_result


class FakeAnalyzer:
    model_source = "fake-finbert"
    device = "cpu"

    def analyze(self, text):
        return self.analyze_batch([text])[0]

    def analyze_batch(self, texts):
        return [probs_to_result([0.1, 0.8, 0.1] if "plunge" in t else [0.1, 0.1, 0.8]) for t in texts]


@pytest.fixture
def client():
    with TestClient(create_app(analyzer_factory=FakeAnalyzer)) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ready_reports_model(client):
    assert client.get("/ready").json() == {"status": "ready", "model_source": "fake-finbert", "device": "cpu"}


def test_predict(client):
    body = client.post("/predict", json={"text": "Shares plunge"}).json()
    assert body["label"] == "negative"
    assert body["negative"] == pytest.approx(0.8)


def test_predict_rejects_empty_text(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_batch_keeps_order(client):
    body = client.post("/predict/batch", json={"texts": ["calm day", "stocks plunge"]}).json()
    assert [p["label"] for p in body] == ["neutral", "negative"]


def test_batch_size_limit(client):
    assert client.post("/predict/batch", json={"texts": ["x"] * (MAX_BATCH + 1)}).status_code == 422


def test_metrics_count_predictions(client):
    client.post("/predict", json={"text": "Shares plunge"})
    text = client.get("/metrics").text
    assert 'sentiment_predictions_total{label="negative"} 1.0' in text
    assert 'sentiment_model_info{device="cpu",model_source="fake-finbert"} 1.0' in text
    assert "sentiment_request_seconds_bucket" in text


def test_not_ready_before_startup():
    c = TestClient(create_app(analyzer_factory=FakeAnalyzer))  # no `with`: lifespan never runs
    assert c.get("/ready").status_code == 503
