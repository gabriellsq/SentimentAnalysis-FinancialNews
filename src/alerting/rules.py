from dataclasses import dataclass
from typing import Protocol

from src.sentiment.types import SentimentResult


class HasSentiment(Protocol):
    sentiment: SentimentResult


@dataclass
class Alert:
    alert_type: str  # "BEARISH" or "BULLISH"
    label: str  # "negative" or "positive"
    ratio: float
    articles: list  # triggering articles, strongest first


def evaluate_alerts(analyzed: list[HasSentiment], sentiment_config: dict) -> list[Alert]:
    """Return the alerts this batch of new articles should trigger (pure function, no I/O)."""
    total = len(analyzed)
    if total == 0:
        return []

    min_articles = sentiment_config.get("min_articles", 2)
    rules = [
        ("BEARISH", "negative", sentiment_config.get("very_negative_threshold", 0.6)),
        ("BULLISH", "positive", sentiment_config.get("very_positive_threshold", 0.6)),
    ]

    alerts = []
    for alert_type, label, threshold in rules:
        matching = [a for a in analyzed if a.sentiment.label == label]
        ratio = len(matching) / total
        if ratio >= threshold and len(matching) >= min_articles:
            matching.sort(key=lambda a: getattr(a.sentiment, label), reverse=True)
            alerts.append(Alert(alert_type=alert_type, label=label, ratio=ratio, articles=matching))
    return alerts
