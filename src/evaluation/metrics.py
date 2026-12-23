"""Classification metrics for the promotion gate (numpy only)."""
import numpy as np

from src.sentiment.types import LABELS


def f1_per_class(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    true, pred = np.asarray(y_true), np.asarray(y_pred)
    scores = {}
    for label in LABELS:
        tp = int(((true == label) & (pred == label)).sum())
        wrong = int(((true == label) ^ (pred == label)).sum())   # false positives + false negatives
        scores[label] = 2 * tp / (2 * tp + wrong) if tp else 0.0
    return scores


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    return float(np.mean(list(f1_per_class(y_true, y_pred).values())))


def summarize(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    per_class = f1_per_class(y_true, y_pred)
    return {
        "macro_f1": float(np.mean(list(per_class.values()))),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        **{f"f1_{label}": score for label, score in per_class.items()},
    }


def delta_interval(y_true: list[str], champion: list[str], challenger: list[str],
                   rounds: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of (challenger - champion) macro-F1, resampling the same rows for both."""
    true, a, b = np.asarray(y_true), np.asarray(champion), np.asarray(challenger)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(rounds):
        rows = rng.integers(0, len(true), len(true))
        deltas.append(macro_f1(true[rows], b[rows]) - macro_f1(true[rows], a[rows]))
    low, high = np.percentile(deltas, [2.5, 97.5])
    return float(low), float(high)
