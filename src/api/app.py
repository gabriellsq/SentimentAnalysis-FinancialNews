"""HTTP inference API for the sentiment model.

Run locally:  uvicorn src.api.app:app --host 0.0.0.0 --port 8000
"""
import logging
import time
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.config import MODEL_NAME

logger = logging.getLogger(__name__)

MAX_BATCH = 64


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10_000)


class BatchRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    label: str
    score: float
    positive: float
    negative: float
    neutral: float


def _default_analyzer_factory():
    from src.sentiment.analyzer import SentimentAnalyzer  # imported lazily: pulls in torch
    return SentimentAnalyzer(MODEL_NAME)


def create_app(analyzer_factory: Callable[[], object] = _default_analyzer_factory) -> FastAPI:
    registry = CollectorRegistry()
    latency = Histogram("sentiment_request_seconds", "Inference latency", ["endpoint"], registry=registry)
    predictions = Counter("sentiment_predictions_total", "Predictions by label", ["label"], registry=registry)
    model_info = Gauge("sentiment_model_info", "Loaded model", ["model_source", "device"], registry=registry)
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        analyzer = analyzer_factory()
        state["analyzer"] = analyzer
        model_info.labels(model_source=getattr(analyzer, "model_source", "unknown"),
                          device=getattr(analyzer, "device", "unknown")).set(1)
        yield
        state.clear()

    app = FastAPI(title="sentiment-api", lifespan=lifespan)

    def _analyzer():
        analyzer = state.get("analyzer")
        if analyzer is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return analyzer

    def _record(endpoint: str, started: float, results) -> list[Prediction]:
        latency.labels(endpoint=endpoint).observe(time.perf_counter() - started)
        for r in results:
            predictions.labels(label=r.label).inc()
        return [Prediction(**vars(r)) for r in results]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        analyzer = _analyzer()
        return {"status": "ready", "model_source": getattr(analyzer, "model_source", "unknown"),
                "device": getattr(analyzer, "device", "unknown")}

    @app.post("/predict", response_model=Prediction)
    def predict(req: PredictRequest):
        started = time.perf_counter()
        return _record("predict", started, [_analyzer().analyze(req.text)])[0]

    @app.post("/predict/batch", response_model=list[Prediction])
    def predict_batch(req: BatchRequest):
        started = time.perf_counter()
        return _record("predict_batch", started, _analyzer().analyze_batch(req.texts))

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
