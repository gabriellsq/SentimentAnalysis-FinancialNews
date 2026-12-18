from datetime import datetime
from types import SimpleNamespace

from src.scrapers import finnhub_scraper, rss_scraper, yfinance_scraper


def test_finnhub_parses_items(monkeypatch):
    class FakeClient:
        def __init__(self, api_key):
            pass

        def company_news(self, ticker, _from, to):
            return [{"headline": "NVDA rallies", "summary": "Up 5%", "source": "Reuters",
                     "url": "https://x/1", "datetime": 1765000000}]

    monkeypatch.setattr(finnhub_scraper, "FINNHUB_API_KEY", "test-key")
    monkeypatch.setattr(finnhub_scraper.finnhub, "Client", FakeClient)
    [a] = finnhub_scraper.fetch_news("NVDA")
    assert (a.title, a.source, a.ticker) == ("NVDA rallies", "finnhub/Reuters", "NVDA")
    assert a.published == datetime.fromtimestamp(1765000000)


def test_finnhub_without_key_returns_empty(monkeypatch):
    monkeypatch.setattr(finnhub_scraper, "FINNHUB_API_KEY", "")
    assert finnhub_scraper.fetch_news("NVDA") == []


def test_finnhub_api_error_returns_empty(monkeypatch):
    class Boom:
        def __init__(self, api_key):
            pass

        def company_news(self, *a, **k):
            raise RuntimeError("429 Too Many Requests")

    monkeypatch.setattr(finnhub_scraper, "FINNHUB_API_KEY", "test-key")
    monkeypatch.setattr(finnhub_scraper.finnhub, "Client", Boom)
    assert finnhub_scraper.fetch_news("NVDA") == []


def test_yfinance_parses_content(monkeypatch):
    item = {"content": {"title": "Apple ships", "summary": "s", "pubDate": "2026-12-15T14:00:00Z",
                        "provider": {"displayName": "Yahoo"}, "canonicalUrl": {"url": "https://y/1"}}}
    monkeypatch.setattr(yfinance_scraper.yf, "Ticker", lambda t: SimpleNamespace(news=[item]))
    [a] = yfinance_scraper.fetch_news("AAPL")
    assert (a.title, a.source, a.url) == ("Apple ships", "yfinance/Yahoo", "https://y/1")
    assert a.published.year == 2026


def test_rss_parses_entries(monkeypatch):
    entry = SimpleNamespace(published="Mon, 15 Dec 2026 14:00:00 GMT")
    entry.get = {"title": "AMD news", "summary": "", "link": "https://r/1"}.get
    feed = SimpleNamespace(entries=[entry], feed={"title": "Google News"})
    monkeypatch.setattr(rss_scraper.feedparser, "parse", lambda url: feed)
    [a] = rss_scraper.fetch_rss("AMD", ["https://feed"])
    assert (a.title, a.source, a.url) == ("AMD news", "rss/Google News", "https://r/1")
    assert a.published.day == 15
