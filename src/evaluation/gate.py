"""The promotion rule. Pure functions: no MLflow, no downloads, no torch."""
from dataclasses import dataclass

import yaml

from src.config import CONFIG_DIR
from src.sentiment.smoke import HEADLINES


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def load_gate_config(path=CONFIG_DIR / "eval_gate.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def dataset_names(config: dict) -> list[str]:
    return [config["primary"]["dataset"], *(g["dataset"] for g in config.get("guards", []))]


def smoke_check(analyzer) -> Check:
    correct = sum(analyzer.analyze(text).label == expected for text, expected in HEADLINES)
    return Check("smoke headlines", correct == len(HEADLINES), f"{correct}/{len(HEADLINES)} correct")


def decide(config: dict, champion: dict[str, float], challenger: dict[str, float], smoke: Check) -> list[Check]:
    """champion / challenger: macro-F1 per dataset. The challenger is promoted only if every check passed."""
    primary = config["primary"]
    rules = [("primary", primary["dataset"], primary["min_delta"])]
    rules += [("guard", g["dataset"], -g["max_drop"]) for g in config.get("guards", [])]
    checks = [smoke]
    for kind, dataset, min_delta in rules:
        old, new = champion[dataset], challenger[dataset]
        checks.append(Check(f"{kind} {dataset}", new - old >= min_delta,
                            f"champion {old:.4f}, challenger {new:.4f}, "
                            f"delta {new - old:+.4f} (needs >= {min_delta:+.4f})"))
    return checks
