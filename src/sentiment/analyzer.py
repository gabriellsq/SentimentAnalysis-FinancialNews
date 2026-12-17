import logging

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import MODEL_CACHE_DIR, MODEL_NAME
from src.sentiment.types import LABELS, SentimentResult, probs_to_result

__all__ = ["LABELS", "SentimentAnalyzer", "SentimentResult"]

logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    def __init__(self, model_source: str = MODEL_NAME, cache_dir: str = MODEL_CACHE_DIR):
        """model_source: a Hugging Face model id or a local directory with saved weights."""
        logger.info("Loading model %s...", model_source)
        self.model_source = model_source
        self.tokenizer = AutoTokenizer.from_pretrained(model_source, cache_dir=cache_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_source, cache_dir=cache_dir)
        self.model.eval()
        logger.info("Model loaded.")

    def analyze(self, text: str) -> SentimentResult:
        return self.analyze_batch([text])[0]

    def analyze_batch(self, texts: list[str], batch_size: int = 16) -> list[SentimentResult]:
        results: list[SentimentResult] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            inputs = self.tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512, padding=True)
            with torch.no_grad():
                logits = self.model(**inputs).logits
            for row in torch.softmax(logits, dim=1).tolist():
                results.append(probs_to_result(row))
        return results
