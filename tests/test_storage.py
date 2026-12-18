import os
from datetime import datetime

import pytest

from src.storage import count_articles, get_engine, is_seen, save_article, save_rows

# Postgres too when TEST_DATABASE_URL is set (e.g. postgresql+psycopg://...); SQLite always.
URLS = ["sqlite"] + ([os.environ["TEST_DATABASE_URL"]] if os.getenv("TEST_DATABASE_URL") else [])


@pytest.fixture(params=URLS)
def conn(request, tmp_path):
    url = f"sqlite:///{tmp_path / 'data' / 'articles.db'}" if request.param == "sqlite" else request.param
    engine = get_engine(url)
    with engine.connect() as c:
        yield c
    from src.storage import articles
    with engine.begin() as c:
        c.execute(articles.delete())
    engine.dispose()


def _save(conn, title="Shares Plunge ", ticker="AAPL"):
    save_article(conn, ticker, title, "summary", "finnhub", "http://x", datetime(2026, 12, 1, 9, 30),
                 "negative", 0.9, 0.05, 0.9, 0.05)


def test_save_then_seen_normalizes_title(conn):
    assert not is_seen(conn, "AAPL", "shares plunge")
    _save(conn)
    assert is_seen(conn, "AAPL", "  SHARES PLUNGE")
    assert not is_seen(conn, "MSFT", "shares plunge")


def test_duplicate_is_ignored(conn):
    _save(conn)
    _save(conn)
    assert count_articles(conn) == 1


def test_save_rows_counts_only_new(conn):
    row = {"ticker": "NVDA", "title": "chips rally", "processed_at": "2026-12-01T10:00:00",
           "sentiment_label": "positive", "id": 99}
    assert save_rows(conn, [row, dict(row, title="chips fall")]) == 2
    assert save_rows(conn, [row]) == 0
    assert count_articles(conn) == 2
