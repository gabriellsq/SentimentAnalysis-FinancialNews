"""Register the pretrained FinBERT in the MLflow model registry and point an alias at it.

Usage (from the repo root, MLflow reachable):
  MLFLOW_TRACKING_URI=http://mlflow.localhost:8080 PYTHONPATH=. python scripts/register_finbert.py
  ... --alias challenger      # register a new version without touching champion
"""
import argparse
import os

import mlflow
import torch
import transformers
from mlflow import MlflowClient
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.sentiment.analyzer import SentimentAnalyzer
from src.sentiment.smoke import HEADLINES

REGISTERED_NAME = "finbert-sentiment"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-model", default="ProsusAI/finbert")
    parser.add_argument("--alias", default="champion")
    args = parser.parse_args()
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.hf_model)

    mlflow.set_experiment(REGISTERED_NAME)
    with mlflow.start_run(run_name=f"register-{args.hf_model.replace('/', '-')}"):
        mlflow.log_params({"hf_model": args.hf_model, "labels": ",".join(model.config.id2label.values())})
        info = mlflow.transformers.log_model(
            transformers_model={"model": model, "tokenizer": tokenizer},
            name="model",
            task="text-classification",
            registered_model_name=REGISTERED_NAME,
            # Explicit: MLflow's default list always adds torchvision, which this model doesn't use.
            pip_requirements=[f"transformers=={transformers.__version__}", f"torch=={torch.__version__}"],
        )
        version = info.registered_model_version

        # Load it back exactly as the API will, and check the fixed headlines.
        loaded = SentimentAnalyzer(f"models:/{REGISTERED_NAME}/{version}", cache_dir=".mlflow-download")
        correct = sum(loaded.analyze(text).label == expected for text, expected in HEADLINES)
        mlflow.log_metric("smoke_accuracy", correct / len(HEADLINES))
        if correct != len(HEADLINES):
            print(f"Smoke check failed ({correct}/{len(HEADLINES)}); alias not moved.")
            return 1

    MlflowClient().set_registered_model_alias(REGISTERED_NAME, args.alias, version)
    print(f"Registered {REGISTERED_NAME} v{version}; @{args.alias} -> v{version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
