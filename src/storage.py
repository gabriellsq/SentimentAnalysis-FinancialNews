import sqlite3
from datetime import datetime
from pathlib import Path

from src.config import BASE_DIR

DB_PATH = BASE_DIR / "data" / "articles.db"


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            title TEXT NOT NULL,
            summary TEXT,
            source TEXT,
            url TEXT,
            published TEXT,
            sentiment_label TEXT,
            sentiment_score REAL,
            positive REAL,
            negative REAL,
            neutral REAL,
            processed_at TEXT NOT NULL,
            UNIQUE(ticker, title)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ticker ON articles(ticker)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_processed ON articles(processed_at)")
    conn.commit()
    return conn


def is_seen(conn: sqlite3.Connection, ticker: str, title: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM articles WHERE ticker = ? AND title = ?",
        (ticker, title.lower().strip()),
    ).fetchone()
    return row is not None


def save_article(conn: sqlite3.Connection, ticker: str, title: str, summary: str,
                 source: str, url: str, published: datetime,
                 sentiment_label: str, sentiment_score: float,
                 positive: float, negative: float, neutral: float):
    conn.execute(
        """INSERT OR IGNORE INTO articles
           (ticker, title, summary, source, url, published,
            sentiment_label, sentiment_score, positive, negative, neutral, processed_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (ticker, title.lower().strip(), summary, source, url,
         published.isoformat() if isinstance(published, datetime) else str(published),
         sentiment_label, sentiment_score, positive, negative, neutral,
         datetime.now().isoformat()),
    )
    conn.commit()
