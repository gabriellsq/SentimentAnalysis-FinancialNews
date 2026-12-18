"""One-off: copy the local SQLite history into the database at DATABASE_URL (idempotent).

Usage (from the repo root, Postgres reachable via port-forward):
  DATABASE_URL=postgresql+psycopg://sentiment:<password>@localhost:5433/sentiment \
    PYTHONPATH=. python scripts/import_sqlite.py data/articles.db
"""
import sqlite3
import sys

from src.storage import COLUMNS, count_articles, get_engine, save_rows

BATCH = 1000


def main(path: str) -> int:
    src = sqlite3.connect(path)
    src.row_factory = sqlite3.Row
    total_src = src.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    engine = get_engine()
    inserted = 0
    with engine.connect() as conn:
        cur = src.execute(f"SELECT {', '.join(COLUMNS)} FROM articles ORDER BY id")
        while rows := cur.fetchmany(BATCH):
            inserted += save_rows(conn, [dict(r) for r in rows])
        total_dst = count_articles(conn)
    print(f"source rows: {total_src}, inserted: {inserted}, destination rows: {total_dst}")
    return 0 if total_dst >= total_src else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "data/articles.db"))
