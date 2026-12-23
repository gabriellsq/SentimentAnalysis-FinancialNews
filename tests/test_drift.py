"""Drift job tests. Need the drift image's dependencies (requirements-drift.txt); skipped otherwise."""
from datetime import datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("evidently")

from sqlalchemy import select  # noqa: E402

from src.monitoring import drift  # noqa: E402
from src.storage import get_engine, save_rows  # noqa: E402

NOW = datetime(2026, 12, 20, 12, 0)
rng = np.random.default_rng(7)


def _rows(n, start, days, neg_share, score_low, words):
    rows = []
    for i in range(n):
        label = rng.choice(["positive", "negative", "neutral"], p=[0.3, neg_share, 0.7 - neg_share])
        ts = start + timedelta(seconds=float(rng.uniform(0, days * 86400)))
        rows.append({"ticker": str(rng.choice(["AAPL", "MSFT", "NVDA"])), "title": f"t{start:%j}-{i} " + "w " * words,
                     "summary": "", "sentiment_label": str(label), "sentiment_score": float(rng.uniform(score_low, 1)),
                     "processed_at": ts.isoformat()})
    return rows


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    eng = get_engine(f"sqlite:///{tmp_path / 'a.db'}")
    drift.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def emails(monkeypatch):
    sent = []
    monkeypatch.setattr(drift, "send_email", lambda subject, html: sent.append(subject) or True)
    return sent


def _load(engine, reference, current):
    with engine.connect() as conn:
        save_rows(conn, reference + current)


def test_stable_data_is_not_drift(engine, emails):
    _load(engine, _rows(700, NOW - timedelta(days=8), 7, 0.2, 0.5, 10),
          _rows(120, NOW - timedelta(days=1), 1, 0.2, 0.5, 10))
    summary = drift.run(NOW, engine)
    assert summary["dataset_drift"] is False
    assert summary["current_rows"] == 120 and summary["reference_rows"] == 700
    assert emails == []


def test_stable_data_is_not_drift_with_a_large_reference(engine, emails):
    """Evidently switches from p-values to distances above 1000 reference rows (the usual size in the cluster)."""
    _load(engine, _rows(3900, NOW - timedelta(days=8), 7, 0.2, 0.5, 10),
          _rows(800, NOW - timedelta(days=1), 1, 0.2, 0.5, 10))
    assert drift.run(NOW, engine)["dataset_drift"] is False
    assert emails == []


def test_shifted_data_is_drift_with_a_large_reference(engine, emails):
    _load(engine, _rows(3900, NOW - timedelta(days=8), 7, 0.1, 0.5, 10),
          _rows(800, NOW - timedelta(days=1), 1, 0.6, 0.9, 40))
    assert drift.run(NOW, engine)["dataset_drift"] is True
    assert emails


def test_shifted_data_is_drift_and_recorded(engine, emails):
    _load(engine, _rows(700, NOW - timedelta(days=8), 7, 0.1, 0.5, 10),
          _rows(120, NOW - timedelta(days=1), 1, 0.6, 0.9, 40))
    summary = drift.run(NOW, engine)
    assert summary["dataset_drift"] is True
    assert summary["details"]["sentiment_label"]["drifted"]
    assert summary["details"]["text_length"]["drifted"]
    assert emails and emails[0].startswith("[DRIFT]")
    with engine.connect() as conn:
        row = conn.execute(select(drift.drift_reports)).mappings().one()
    assert row["dataset_drift"] and row["current_rows"] == 120


def test_too_little_data_is_skipped(engine, emails):
    _load(engine, _rows(700, NOW - timedelta(days=8), 7, 0.2, 0.5, 10),
          _rows(5, NOW - timedelta(days=1), 1, 0.2, 0.5, 10))
    assert drift.run(NOW, engine) is None


def test_rows_outside_the_windows_are_ignored(engine, emails):
    _load(engine, _rows(300, NOW - timedelta(days=30), 5, 0.2, 0.5, 10), [])
    assert drift.run(NOW, engine) is None
