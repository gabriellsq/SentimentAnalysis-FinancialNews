"""Article storage.

SQLite file locally (default), Postgres in the cluster: set DATABASE_URL, e.g.
postgresql+psycopg://sentiment:<password>@postgres.platform.svc.cluster.local:5432/sentiment
"""
from datetime import datetime
from pathlib import Path

from sqlalchemy import (Column, Float, Index, Integer, MetaData, Table, Text, UniqueConstraint,
                        create_engine, func, select)
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Connection, Engine

from src.config import DATABASE_URL

metadata = MetaData()

# Same columns as the original SQLite table, so the 27k existing rows import 1:1.
articles = Table(
    "articles", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ticker", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column("summary", Text),
    Column("source", Text),
    Column("url", Text),
    Column("published", Text),
    Column("sentiment_label", Text),
    Column("sentiment_score", Float),
    Column("positive", Float),
    Column("negative", Float),
    Column("neutral", Float),
    Column("processed_at", Text, nullable=False),
    UniqueConstraint("ticker", "title", name="uq_articles_ticker_title"),
    Index("idx_ticker", "ticker"),
    Index("idx_processed", "processed_at"),
)

COLUMNS = [c.name for c in articles.columns if c.name != "id"]


def get_engine(url: str | None = None) -> Engine:
    """Create the engine and the table (if missing)."""
    url = url or DATABASE_URL
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url)
    metadata.create_all(engine)
    return engine


def _normalize(title: str) -> str:
    return title.lower().strip()


def _insert_ignore(conn: Connection):
    """INSERT ... ON CONFLICT DO NOTHING for both dialects (dedupe on ticker + title)."""
    dialect = postgresql if conn.dialect.name == "postgresql" else sqlite
    return dialect.insert(articles).on_conflict_do_nothing(index_elements=["ticker", "title"])


def is_seen(conn: Connection, ticker: str, title: str) -> bool:
    stmt = select(articles.c.id).where(articles.c.ticker == ticker, articles.c.title == _normalize(title))
    return conn.execute(stmt).first() is not None


def save_article(conn: Connection, ticker: str, title: str, summary: str,
                 source: str, url: str, published: datetime,
                 sentiment_label: str, sentiment_score: float,
                 positive: float, negative: float, neutral: float) -> None:
    row = {
        "ticker": ticker, "title": _normalize(title), "summary": summary, "source": source, "url": url,
        "published": published.isoformat() if isinstance(published, datetime) else str(published),
        "sentiment_label": sentiment_label, "sentiment_score": sentiment_score,
        "positive": positive, "negative": negative, "neutral": neutral,
        "processed_at": datetime.now().isoformat(),
    }
    conn.execute(_insert_ignore(conn), [row])
    conn.commit()


def save_rows(conn: Connection, rows: list[dict]) -> int:
    """Bulk insert already-normalized rows (used by the SQLite import). Returns rows inserted."""
    if not rows:
        return 0
    before = count_articles(conn)
    conn.execute(_insert_ignore(conn), [{k: r.get(k) for k in COLUMNS} for r in rows])
    conn.commit()
    return count_articles(conn) - before


def count_articles(conn: Connection) -> int:
    return conn.execute(select(func.count()).select_from(articles)).scalar_one()
