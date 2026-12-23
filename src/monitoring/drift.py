"""Nightly data-drift report: the last 24 h of scored articles vs the 7 days before (Evidently).

Run:  python -m src.monitoring.drift
Writes: a row in table drift_reports (Grafana reads it), an MLflow run in experiment
"sentiment-drift" with the HTML report (when MLFLOW_TRACKING_URI is set), and an email
when at least DRIFT_SHARE of the monitored columns drifted.
"""
import json
import logging
import os
import tempfile
from datetime import datetime, timedelta

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sqlalchemy import Boolean, Column, Float, Integer, Table, Text, select

from src.alerting.email_sender import send_email
from src.storage import articles, get_engine, metadata

logger = logging.getLogger(__name__)

NUMERICAL = ["sentiment_score", "text_length"]
CATEGORICAL = ["sentiment_label", "ticker"]
FEATURES = NUMERICAL + CATEGORICAL
CURRENT_DAYS = 1
REFERENCE_DAYS = 7
MIN_ROWS = 30                                              # below this, a test is noise
DRIFT_SHARE = float(os.getenv("DRIFT_SHARE", "0.5"))       # share of drifted columns that counts as drift
EXPERIMENT = os.getenv("DRIFT_EXPERIMENT", "sentiment-drift")  # drills use a separate experiment

drift_reports = Table(
    "drift_reports", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_at", Text, nullable=False),
    Column("current_rows", Integer),
    Column("reference_rows", Integer),
    Column("drifted_columns", Integer),
    Column("share_drifted", Float),
    Column("dataset_drift", Boolean),
    Column("details", Text),          # JSON: {column: {"method": .., "value": .., "threshold": .., "drifted": ..}}
)


def load_windows(conn, now: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reference = the REFERENCE_DAYS before the current window; current = the last CURRENT_DAYS."""
    cur_start = (now - timedelta(days=CURRENT_DAYS)).isoformat()
    ref_start = (now - timedelta(days=CURRENT_DAYS + REFERENCE_DAYS)).isoformat()
    cols = [articles.c.ticker, articles.c.title, articles.c.summary,
            articles.c.sentiment_label, articles.c.sentiment_score, articles.c.processed_at]
    rows = conn.execute(select(*cols).where(articles.c.processed_at >= ref_start,
                                            articles.c.processed_at < now.isoformat())).all()
    df = pd.DataFrame(rows, columns=[c.name for c in cols])
    df["text_length"] = (df["title"].fillna("") + " " + df["summary"].fillna("")).str.len()
    current = df[df["processed_at"] >= cur_start]
    reference = df[df["processed_at"] < cur_start]
    return reference[FEATURES].reset_index(drop=True), current[FEATURES].reset_index(drop=True)


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame):
    """Return (summary dict, Evidently snapshot).

    Evidently picks the method by size: up to 1000 reference rows, p-values (K-S, chi-square; LOW = drift);
    above that, distances (normed Wasserstein, Jensen-Shannon; HIGH = drift).
    """
    definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)
    snapshot = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )
    details = {}
    for metric in snapshot.dict()["metrics"]:
        name = metric["metric_name"]
        if name.startswith("ValueDrift("):
            params = dict(p.split("=", 1) for p in name[len("ValueDrift("):-1].split(","))
            value, threshold = float(metric["value"]), float(params["threshold"])
            is_drifted = value < threshold if "p_value" in params["method"] else value >= threshold
            details[params["column"]] = {"method": params["method"], "value": value,
                                         "threshold": threshold, "drifted": is_drifted}
    drifted = sum(d["drifted"] for d in details.values())
    share = drifted / len(details) if details else 0.0
    summary = {
        "current_rows": len(current),
        "reference_rows": len(reference),
        "drifted_columns": drifted,
        "share_drifted": share,
        "dataset_drift": share >= DRIFT_SHARE,
        "details": details,
    }
    return summary, snapshot


def log_to_mlflow(summary: dict, snapshot, now: datetime) -> None:
    import mlflow
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"drift-{now:%Y-%m-%d}"):
        mlflow.log_metrics({
            "share_drifted": summary["share_drifted"],
            "drifted_columns": summary["drifted_columns"],
            "current_rows": summary["current_rows"],
            "reference_rows": summary["reference_rows"],
            **{f"drift_{col}": d["value"] for col, d in summary["details"].items()},
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "drift_report.html")
            snapshot.save_html(path)
            mlflow.log_artifact(path)


def _email(summary: dict, now: datetime) -> None:
    rows = "".join(
        f"<tr><td>{col}</td><td>{d['method']}</td><td>{d['value']:.4g}</td><td>{d['threshold']:g}</td><td>{'DRIFT' if d['drifted'] else 'ok'}</td></tr>"
        for col, d in summary["details"].items())
    html = (f"<h2>Data drift detected ({now:%Y-%m-%d})</h2>"
            f"<p>{summary['drifted_columns']} of {len(summary['details'])} columns drifted "
            f"(last 24 h: {summary['current_rows']} articles vs {summary['reference_rows']} in the 7 days before).</p>"
            f"<table border=1 cellpadding=4><tr><th>column</th><th>method</th><th>value</th><th>threshold</th><th></th></tr>{rows}</table>"
            f"<p>Full report: MLflow experiment <b>{EXPERIMENT}</b>.</p>")
    send_email(f"[DRIFT] sentiment data drift {now:%Y-%m-%d}", html)


def run(now: datetime | None = None, engine=None) -> dict | None:
    now = now or datetime.now()
    engine = engine or get_engine()
    with engine.connect() as conn:
        reference, current = load_windows(conn, now)
    if len(current) < MIN_ROWS or len(reference) < MIN_ROWS:
        logger.warning("Not enough data for a drift test (current=%d, reference=%d); skipping.",
                       len(current), len(reference))
        return None

    summary, snapshot = compute_drift(reference, current)
    logger.info("Drift: %d/%d columns drifted (share %.2f), dataset_drift=%s",
                summary["drifted_columns"], len(summary["details"]), summary["share_drifted"],
                summary["dataset_drift"])

    with engine.begin() as conn:
        conn.execute(drift_reports.insert().values(
            run_at=now.isoformat(),
            **{k: summary[k] for k in ("current_rows", "reference_rows", "drifted_columns",
                                       "share_drifted", "dataset_drift")},
            details=json.dumps(summary["details"]),
        ))
    if os.getenv("MLFLOW_TRACKING_URI"):
        log_to_mlflow(summary, snapshot, now)
    if summary["dataset_drift"]:
        _email(summary, now)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run()
