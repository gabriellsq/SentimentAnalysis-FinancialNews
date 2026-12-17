from dataclasses import dataclass

from src.alerting.rules import evaluate_alerts
from src.sentiment.types import probs_to_result

CONFIG = {"very_negative_threshold": 0.6, "very_positive_threshold": 0.6, "min_articles": 2}

NEG = [0.1, 0.8, 0.1]
NEG_STRONG = [0.0, 0.95, 0.05]
POS = [0.8, 0.1, 0.1]
NEU = [0.1, 0.1, 0.8]


@dataclass
class Item:
    title: str
    sentiment: object


def items(*probs):
    return [Item(title=f"a{i}", sentiment=probs_to_result(p)) for i, p in enumerate(probs)]


def test_no_articles_no_alerts():
    assert evaluate_alerts([], CONFIG) == []


def test_bearish_at_exact_threshold():
    # 3 of 5 negative = 0.6 -> alert
    alerts = evaluate_alerts(items(NEG, NEG, NEG, NEU, POS), CONFIG)
    assert [a.alert_type for a in alerts] == ["BEARISH"]
    assert alerts[0].ratio == 0.6
    assert len(alerts[0].articles) == 3


def test_below_threshold_no_alert():
    # 2 of 4 negative = 0.5 -> no alert
    assert evaluate_alerts(items(NEG, NEG, NEU, POS), CONFIG) == []


def test_min_articles_blocks_single_article():
    # 1 of 1 negative = 100%, but fewer than min_articles
    assert evaluate_alerts(items(NEG), CONFIG) == []


def test_bullish():
    alerts = evaluate_alerts(items(POS, POS, NEU), CONFIG)
    assert [a.alert_type for a in alerts] == ["BULLISH"]


def test_articles_sorted_strongest_first():
    alerts = evaluate_alerts(items(NEG, NEG_STRONG, NEG), CONFIG)
    assert alerts[0].articles[0].sentiment.negative == 0.95


def test_defaults_when_config_empty():
    assert [a.alert_type for a in evaluate_alerts(items(NEG, NEG), {})] == ["BEARISH"]
