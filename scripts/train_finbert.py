"""Fine-tune the champion on labeled financial tweets and register the result as @challenger.

Usage (from the repo root, MLflow reachable; uses the Mac's GPU through MPS when available):
  MLFLOW_TRACKING_URI=http://localhost:5000 PYTHONPATH=. python scripts/train_finbert.py
  ... --shuffle-labels --limit 1000 --epochs 1   # a deliberately broken model, for the gate drill

It never touches @champion: scripts/promote.py decides that.
"""
import argparse
import os
import random

import mlflow
import torch
from mlflow import MlflowClient
from transformers import get_linear_schedule_with_warmup

from src.evaluation.datasets import twitter_train
from src.evaluation.metrics import summarize
from src.evaluation.registry import REGISTERED_NAME, log_and_register
from src.sentiment.analyzer import SentimentAnalyzer
from src.sentiment.types import LABELS


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(model, tokenizer, rows, epochs: int, lr: float, batch_size: int, device: str) -> None:
    model.to(device).train()
    steps = epochs * -(-len(rows) // batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    step = 0
    for epoch in range(epochs):
        random.shuffle(rows)
        for start in range(0, len(rows), batch_size):
            texts, labels = zip(*rows[start:start + batch_size])
            batch = tokenizer(list(texts), return_tensors="pt", truncation=True, max_length=128, padding=True)
            targets = torch.tensor([LABELS.index(label) for label in labels])
            loss = model(**batch.to(device), labels=targets.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % 20 == 0 or step == steps:
                mlflow.log_metric("train_loss", loss.item(), step=step)
                print(f"epoch {epoch + 1}/{epochs} step {step}/{steps} loss {loss.item():.4f}", flush=True)
    model.to("cpu").eval()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=f"models:/{REGISTERED_NAME}@champion",
                        help="model to start from: MLflow URI or Hugging Face id")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="use only this many training rows (0 = all)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--shuffle-labels", action="store_true", help="gate drill: train on random labels")
    args = parser.parse_args(argv)
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = twitter_train()
    rows = list(zip(data.texts, data.labels))
    random.shuffle(rows)
    rows = rows[:args.limit] if args.limit else rows
    dev, rows = rows[:len(rows) // 10], rows[len(rows) // 10:]   # the gate's own split stays unseen
    if args.shuffle_labels:
        labels = [label for _, label in rows]
        random.shuffle(labels)
        rows = [(text, label) for (text, _), label in zip(rows, labels)]

    analyzer = SentimentAnalyzer(args.base, cache_dir=".mlflow-download")
    device = pick_device()
    print(f"Base {analyzer.model_source}, {len(rows)} training rows, {len(dev)} dev rows, device {device}")

    mlflow.set_experiment(REGISTERED_NAME)
    with mlflow.start_run(run_name="train-shuffled-labels" if args.shuffle_labels else "train-twitter"):
        mlflow.log_params({**vars(args), "base_resolved": analyzer.model_source, "device": device,
                           "dataset": data.name, "dataset_digest": data.digest, "train_rows": len(rows)})
        train(analyzer.model, analyzer.tokenizer, rows, args.epochs, args.lr, args.batch_size, device)
        predicted = [r.label for r in analyzer.analyze_batch([text for text, _ in dev])]
        scores = summarize([label for _, label in dev], predicted)
        mlflow.log_metrics({f"dev_{k}": v for k, v in scores.items()})
        version = log_and_register(analyzer.model, analyzer.tokenizer)

    MlflowClient().set_registered_model_alias(REGISTERED_NAME, "challenger", version)
    print(f"dev macro-F1 {scores['macro_f1']:.4f}. Registered {REGISTERED_NAME} v{version} as @challenger")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
