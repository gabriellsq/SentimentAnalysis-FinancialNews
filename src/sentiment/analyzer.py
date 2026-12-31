import logging
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import DEVICE, MODEL_CACHE_DIR, MODEL_NAME
from src.sentiment.model_uri import parse_alias_uri
from src.sentiment.types import LABELS, SentimentResult, probs_to_result

__all__ = ["LABELS", "SentimentAnalyzer", "SentimentResult"]

logger = logging.getLogger(__name__)


def resolve_device(name: str) -> str:
    """Turn the DEVICE setting into the device to use, and fail if it asks for a GPU that isn't there."""
    if name not in ("auto", "cpu", "cuda"):
        raise ValueError(f"DEVICE must be auto, cpu or cuda, not {name!r}")
    available = torch.cuda.is_available()
    if name == "cuda" and not available:
        raise RuntimeError("DEVICE=cuda, but PyTorch sees no NVIDIA GPU")
    return "cuda" if available and name != "cpu" else "cpu"


class SentimentAnalyzer:
    def __init__(self, model_source: str = MODEL_NAME, cache_dir: str = MODEL_CACHE_DIR, device: str = DEVICE):
        """model_source: a Hugging Face model id, a local directory with saved weights,
        or an MLflow registry URI (models:/<name>@<alias> or models:/<name>/<version>)."""
        self.device = resolve_device(device)  # first, so a missing GPU fails before the download
        logger.info("Loading model %s on %s...", model_source, self.device)
        if model_source.startswith("models:/"):
            self.model_source, self.tokenizer, self.model = _load_from_mlflow(model_source, cache_dir)
        else:
            self.model_source = model_source
            self.tokenizer = AutoTokenizer.from_pretrained(model_source, cache_dir=cache_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_source, cache_dir=cache_dir)
        self.model.to(self.device).eval()
        logger.info("Model loaded: %s on %s", self.model_source, self.device)

    def analyze(self, text: str) -> SentimentResult:
        return self.analyze_batch([text])[0]

    def analyze_batch(self, texts: list[str], batch_size: int = 16) -> list[SentimentResult]:
        results: list[SentimentResult] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            inputs = self.tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512, padding=True).to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits
            for row in torch.softmax(logits, dim=1).tolist():
                results.append(probs_to_result(row))
        return results


def _load_from_mlflow(uri: str, cache_dir: str):
    """Resolve an alias to a fixed version first, so the reported version is the one loaded."""
    import mlflow.transformers
    from mlflow import MlflowClient

    parsed = parse_alias_uri(uri)
    if parsed:
        name, alias = parsed
        version = MlflowClient().get_model_version_by_alias(name, alias).version
        uri = f"models:/{name}/{version}"
    os.makedirs(cache_dir, exist_ok=True)
    components = mlflow.transformers.load_model(uri, dst_path=cache_dir, return_type="components")
    return uri, components["tokenizer"], components["model"]
