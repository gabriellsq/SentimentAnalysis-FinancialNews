import logging
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.config import MODEL_NAME, MODEL_CACHE_DIR

logger = logging.getLogger(__name__)

LABELS = ["positive", "negative", "neutral"]


@dataclass
class SentimentResult:
    label: str
    score: float
    positive: float
    negative: float
    neutral: float


class SentimentAnalyzer:
    def __init__(self):
        logger.info("Loading model %s...", MODEL_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=MODEL_CACHE_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, cache_dir=MODEL_CACHE_DIR)
        self.model.eval()
        logger.info("Model loaded.")

    def analyze(self, text: str) -> SentimentResult:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1).squeeze().tolist()

        positive, negative, neutral = probs[0], probs[1], probs[2]
        label = LABELS[probs.index(max(probs))]

        return SentimentResult(
            label=label,
            score=max(probs),
            positive=positive,
            negative=negative,
            neutral=neutral,
        )

    def analyze_batch(self, texts: list[str]) -> list[SentimentResult]:
        return [self.analyze(text) for text in texts]
