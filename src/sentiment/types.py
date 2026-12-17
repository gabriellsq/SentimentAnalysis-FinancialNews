from dataclasses import dataclass

# Order of FinBERT's output logits (ProsusAI/finbert id2label: 0=positive, 1=negative, 2=neutral)
LABELS = ["positive", "negative", "neutral"]


@dataclass
class SentimentResult:
    label: str
    score: float
    positive: float
    negative: float
    neutral: float


def probs_to_result(probs: list[float]) -> SentimentResult:
    if len(probs) != len(LABELS):
        raise ValueError(f"expected {len(LABELS)} probabilities, got {len(probs)}")
    best = max(range(len(probs)), key=lambda i: probs[i])
    return SentimentResult(
        label=LABELS[best],
        score=probs[best],
        positive=probs[0],
        negative=probs[1],
        neutral=probs[2],
    )
