import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from intentclf.config import DEFAULT_MODEL_DIR
from intentclf.predict import IntentPredictor

MODEL_DIR_ENV = "INTENTCLF_MODEL_DIR"


class PredictRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=20)


class IntentOut(BaseModel):
    intent: str
    score: float


class PredictResponse(BaseModel):
    intents: list[IntentOut]


def create_app(model_dir: str | Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load once per process; reloading weights per request would dominate latency.
        path = model_dir or os.environ.get(MODEL_DIR_ENV, DEFAULT_MODEL_DIR)
        app.state.predictor = IntentPredictor(path)
        yield

    app = FastAPI(title="intentclf", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict[str, str | int]:
        predictor: IntentPredictor = request.app.state.predictor
        return {
            "status": "ok",
            "model": predictor.model_dir.name,
            "num_intents": len(predictor.labels),
        }

    # A plain `def` endpoint runs in FastAPI's threadpool, so the CPU-bound forward pass
    # does not block the event loop.
    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        predictor: IntentPredictor = request.app.state.predictor
        scores = predictor.predict([body.text], top_k=body.top_k)[0]
        return PredictResponse(intents=[IntentOut(intent=s.intent, score=s.score) for s in scores])

    return app


app = create_app()
