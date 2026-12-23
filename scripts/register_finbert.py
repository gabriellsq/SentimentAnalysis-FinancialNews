"""Register a pretrained Hugging Face model in the MLflow registry and point an alias at it.

Usage (from the repo root, MLflow reachable):
  MLFLOW_TRACKING_URI=http://localhost:5000 PYTHONPATH=. python scripts/register_finbert.py
  ... --alias champion        # first install only: refused once a champion exists (use scripts/promote.py)
"""
import argparse
import os

import mlflow
from mlflow import MlflowClient
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.evaluation.gate import smoke_check
from src.evaluation.registry import REGISTERED_NAME, alias_version, log_and_register
from src.sentiment.analyzer import SentimentAnalyzer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-model", default="ProsusAI/finbert")
    parser.add_argument("--alias", choices=["challenger", "champion"], default="challenger")
    args = parser.parse_args(argv)
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

    client = MlflowClient()
    current = alias_version(client, "champion")
    if args.alias == "champion" and current:
        print(f"@champion is already v{current}. Register as challenger, then run scripts/promote.py.")
        return 2

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.hf_model)

    mlflow.set_experiment(REGISTERED_NAME)
    with mlflow.start_run(run_name=f"register-{args.hf_model.replace('/', '-')}"):
        mlflow.log_params({"hf_model": args.hf_model, "labels": ",".join(model.config.id2label.values())})
        version = log_and_register(model, tokenizer)

        # Load it back exactly as the API will, and check the fixed headlines.
        smoke = smoke_check(SentimentAnalyzer(f"models:/{REGISTERED_NAME}/{version}", cache_dir=".mlflow-download"))
        mlflow.log_param("smoke", smoke.detail)
        if not smoke.passed:
            print(f"Smoke check failed ({smoke.detail}); alias not moved.")
            return 1

    client.set_registered_model_alias(REGISTERED_NAME, args.alias, version)
    print(f"Registered {REGISTERED_NAME} v{version}; @{args.alias} -> v{version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
