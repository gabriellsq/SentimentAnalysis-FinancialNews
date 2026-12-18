import src.main as main
from src.sentiment.http_client import HttpAnalyzer
from src.sentiment.model_uri import parse_alias_uri


def test_ingest_uses_api_when_url_set(monkeypatch):
    monkeypatch.setattr(main, "SENTIMENT_API_URL", "http://sentiment:8000")
    assert isinstance(main.make_analyzer(), HttpAnalyzer)


def test_parse_alias_uri():
    assert parse_alias_uri("models:/finbert-sentiment@champion") == ("finbert-sentiment", "champion")
    assert parse_alias_uri("models:/finbert-sentiment/3") is None
    assert parse_alias_uri("ProsusAI/finbert") is None
