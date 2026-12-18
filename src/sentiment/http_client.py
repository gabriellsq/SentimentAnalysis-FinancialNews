"""Score text through the sentiment API (used by the ingest job in the cluster: no torch, small memory)."""
import requests

from src.sentiment.types import SentimentResult

MAX_BATCH = 64          # must match src.api.app.MAX_BATCH
MAX_TEXT_CHARS = 10_000  # the API rejects longer texts


class HttpAnalyzer:
    def __init__(self, base_url: str, timeout: float = 120, session=None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.model_source = f"api:{self.base_url}"

    def analyze(self, text: str) -> SentimentResult:
        return self.analyze_batch([text])[0]

    def analyze_batch(self, texts: list[str], batch_size: int = MAX_BATCH) -> list[SentimentResult]:
        results: list[SentimentResult] = []
        for start in range(0, len(texts), batch_size):
            chunk = [t[:MAX_TEXT_CHARS] for t in texts[start:start + batch_size]]
            resp = self.session.post(f"{self.base_url}/predict/batch", json={"texts": chunk}, timeout=self.timeout)
            resp.raise_for_status()
            results.extend(SentimentResult(**p) for p in resp.json())
        return results
