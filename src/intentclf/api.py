import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from intentclf.config import DEFAULT_MODEL_DIR, confidence_threshold
from intentclf.predict import Predictor, load_predictor, needs_person

MODEL_DIR_ENV = "INTENTCLF_MODEL_DIR"
THRESHOLD_ENV = "INTENTCLF_THRESHOLD"


class PredictRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=20)


class IntentOut(BaseModel):
    intent: str
    score: float


class PredictResponse(BaseModel):
    intents: list[IntentOut]
    # Null when neither the service nor the model has a threshold.
    needs_person: bool | None


def create_app(
    model: str | Path | Predictor | None = None, threshold: float | None = None
) -> FastAPI:
    """The service for a model folder, or for a model that is already loaded."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load once per process; reloading weights per request would dominate latency.
        source = model or os.environ.get(MODEL_DIR_ENV, DEFAULT_MODEL_DIR)
        limit = os.environ.get(THRESHOLD_ENV) if threshold is None else threshold
        given = None if limit in (None, "") else confidence_threshold(limit)
        app.state.predictor = source if isinstance(source, Predictor) else load_predictor(source)
        app.state.threshold = app.state.predictor.threshold if given is None else given
        yield

    app = FastAPI(title="intentclf", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict[str, str | int | float | None]:
        predictor: Predictor = request.app.state.predictor
        return {
            "status": "ok",
            "model": predictor.model_dir.name,
            "num_intents": len(predictor.labels),
            "threshold": request.app.state.threshold,
        }

    # A plain `def` endpoint runs in FastAPI's threadpool, so the CPU-bound forward pass
    # does not block the event loop.
    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        predictor: Predictor = request.app.state.predictor
        scores = predictor.predict([body.text], top_k=body.top_k)[0]
        return PredictResponse(
            intents=[IntentOut(intent=s.intent, score=s.score) for s in scores],
            needs_person=needs_person(scores, request.app.state.threshold),
        )

    return app


app = create_app()
