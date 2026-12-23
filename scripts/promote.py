"""The only way to move @champion: compare @challenger with it and promote if it passes the gate.

Usage (from the repo root, MLflow reachable):
  MLFLOW_TRACKING_URI=http://localhost:5000 PYTHONPATH=. python scripts/promote.py --dry-run
  ... promote.py --rollout              # promote, restart the API, check /ready
  ... promote.py --rollback --rollout   # back to the previous champion, no gate

Rules: config/eval_gate.yaml. Every decision is a run in the MLflow experiment "finbert-eval-gate".
Exit codes: 0 passed (or rolled back), 1 rejected by the gate, 2 nothing to compare or the rollout failed.
"""
import argparse
import os
import subprocess
import time

import mlflow
import requests
from mlflow import MlflowClient

from src.evaluation.datasets import EVAL_SETS
from src.evaluation.gate import Check, dataset_names, decide, load_gate_config, smoke_check
from src.evaluation.metrics import delta_interval, summarize
from src.evaluation.registry import REGISTERED_NAME, alias_version
from src.sentiment.analyzer import SentimentAnalyzer

EXPERIMENT = "finbert-eval-gate"
NAMESPACE = DEPLOYMENT = "sentiment"
# macOS Python can't resolve *.localhost, so call the ingress by IP and name the host in a header.
READY_URL, READY_HOST = "http://127.0.0.1:8080/ready", "sentiment.localhost"


def score_version(role: str, version: str, datasets: list) -> tuple[Check, dict[str, list[str]], dict[str, float]]:
    """Load one registered version as the API does, score it, and log a nested MLflow run."""
    with mlflow.start_run(run_name=f"{role}-v{version}", nested=True):
        analyzer = SentimentAnalyzer(f"models:/{REGISTERED_NAME}/{version}", cache_dir=".mlflow-download")
        smoke = smoke_check(analyzer)
        mlflow.log_params({"role": role, "version": version, "smoke": smoke.detail})
        predictions, macro = {}, {}
        for data in datasets:
            predictions[data.name] = [r.label for r in analyzer.analyze_batch(data.texts)]
            scores = summarize(data.labels, predictions[data.name])
            macro[data.name] = scores["macro_f1"]
            mlflow.log_metrics({f"{data.name}.{k}": v for k, v in scores.items()})
            print(f"  {role} v{version} on {data.name}: macro-F1 {scores['macro_f1']:.4f}", flush=True)
    return smoke, predictions, macro


def run_gate(client: MlflowClient, champion: str, challenger: str, dry_run: bool) -> bool:
    config = load_gate_config()
    datasets = [EVAL_SETS[name]() for name in dataset_names(config)]
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"gate-v{challenger}-vs-v{champion}") as run:
        mlflow.log_params({"champion": champion, "challenger": challenger, "dry_run": dry_run,
                           **{f"digest.{d.name}": d.digest for d in datasets}})
        mlflow.log_dict(config, "eval_gate.yaml")
        _, old_pred, old = score_version("champion", champion, datasets)
        smoke, new_pred, new = score_version("challenger", challenger, datasets)
        checks = decide(config, old, new, smoke)
        passed = all(check.passed for check in checks)

        primary = datasets[0]
        low, high = delta_interval(primary.labels, old_pred[primary.name], new_pred[primary.name])
        mlflow.log_metrics({f"delta.{name}": new[name] - old[name] for name in new})
        mlflow.log_metrics({"primary_delta_ci_low": low, "primary_delta_ci_high": high})
        mlflow.log_dict({"passed": passed, "checks": [vars(check) for check in checks]}, "decision.json")
        mlflow.set_tag("gate", "passed" if passed else "failed")

    if not dry_run:
        client.set_model_version_tag(REGISTERED_NAME, challenger, "gate", "passed" if passed else "failed")
        client.set_model_version_tag(REGISTERED_NAME, challenger, "gate_run_id", run.info.run_id)
    for check in checks:
        print(f"[{'PASS' if check.passed else 'FAIL'}] {check.name}: {check.detail}")
    print(f"Primary delta, 95% interval: {low:+.4f} to {high:+.4f}"
          + (" (includes 0: could be noise)" if low <= 0 <= high else ""))
    return passed


def move_champion(client: MlflowClient, old: str, new: str) -> None:
    client.set_registered_model_alias(REGISTERED_NAME, "previous", old)
    client.set_registered_model_alias(REGISTERED_NAME, "champion", new)


def roll_out(version: str) -> bool:
    """Restart the API so it resolves @champion again, then check that it serves this version."""
    target = ["-n", NAMESPACE, f"deploy/{DEPLOYMENT}"]
    for command in (["kubectl", "rollout", "restart", *target],
                    ["kubectl", "rollout", "status", *target, "--timeout=600s"]):
        if subprocess.run(command).returncode != 0:
            return False
    expected = f"models:/{REGISTERED_NAME}/{version}"
    for _ in range(15):
        try:
            source = requests.get(READY_URL, headers={"Host": READY_HOST}, timeout=5).json().get("model_source")
        except (requests.RequestException, ValueError):
            source = None
        if source == expected:
            print(f"Serving {source}")
            return True
        time.sleep(2)
    print(f"/ready reports {source}, expected {expected}")
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="run the comparison, move nothing")
    parser.add_argument("--rollout", action="store_true", help="restart the API after moving @champion")
    parser.add_argument("--rollback", action="store_true", help="point @champion back at @previous, no gate")
    args = parser.parse_args(argv)
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

    client = MlflowClient()
    champion = alias_version(client, "champion")
    target = alias_version(client, "previous" if args.rollback else "challenger")
    if not champion:
        print("No @champion yet. First install: scripts/register_finbert.py --alias champion")
        return 2
    if not target or target == champion:
        print(f"Nothing to do: @champion is v{champion}, "
              f"@{'previous' if args.rollback else 'challenger'} is {f'v{target}' if target else 'not set'}.")
        return 2

    if not args.rollback and not run_gate(client, champion, target, args.dry_run):
        print(f"REJECTED: @champion stays v{champion}")
        return 1
    if args.dry_run:
        print(f"Dry run: would move @champion v{champion} -> v{target}")
        return 0

    if args.rollback:
        client.set_registered_model_alias(REGISTERED_NAME, "champion", target)
    else:
        move_champion(client, champion, target)
        client.delete_registered_model_alias(REGISTERED_NAME, "challenger")
    print(f"@champion v{champion} -> v{target}")

    if args.rollout and not roll_out(target):
        # A champion that can't be served would take the API down at its next restart.
        client.set_registered_model_alias(REGISTERED_NAME, "champion", champion)
        print(f"ROLLOUT FAILED: @champion is back to v{champion}. Restarting the API on it.")
        roll_out(champion)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
