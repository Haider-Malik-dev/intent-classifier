from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from intentclf.api import create_app
from intentclf.predict import IntentScore
from tests.helpers import LABELS


@pytest.fixture(scope="module")
def client(tiny_model_dir: Path) -> Iterator[TestClient]:
    # The context manager runs the lifespan handler, which is where the model loads.
    with TestClient(create_app(tiny_model_dir)) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["num_intents"] == len(LABELS)


def test_predict_returns_top_k(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "I lost my card", "top_k": 2})
    assert response.status_code == 200
    intents = response.json()["intents"]
    assert len(intents) == 2
    assert intents[0]["intent"] in LABELS
    assert intents[0]["score"] >= intents[1]["score"]
    assert all(0.0 <= item["score"] <= 1.0 for item in intents)


def test_predict_defaults_to_three(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "exchange rate please"})
    assert len(response.json()["intents"]) == 3


@pytest.mark.parametrize(
    "body",
    [
        {"text": ""},
        {"text": "   "},
        {"text": "hi", "top_k": 0},
        {"text": "hi", "top_k": 1000},
        {"top_k": 3},
    ],
)
def test_predict_rejects_bad_input(client: TestClient, body: dict) -> None:
    assert client.post("/predict", json=body).status_code == 422


class SixtyPercentSure:
    """Stands in for the model, so that a test knows the score."""

    threshold = None

    def __init__(self, model_dir: str | Path) -> None:
        self.labels = LABELS

    def predict(self, texts: list[str], top_k: int) -> list[list[IntentScore]]:
        return [[IntentScore(LABELS[0], 0.6), IntentScore(LABELS[1], 0.4)] for _ in texts]


@pytest.mark.parametrize(
    ("threshold", "env", "needs_person"),
    [
        (None, None, None),
        (None, "", None),
        (0.6, None, False),
        (0.61, None, True),
        (None, "0.7", True),
        (0.5, "0.7", False),
    ],
)
def test_low_confidence_is_flagged_for_a_person(
    monkeypatch: pytest.MonkeyPatch,
    threshold: float | None,
    env: str | None,
    needs_person: bool | None,
) -> None:
    monkeypatch.setattr("intentclf.api.load_predictor", SixtyPercentSure)
    monkeypatch.delenv("INTENTCLF_THRESHOLD", raising=False)
    if env is not None:
        monkeypatch.setenv("INTENTCLF_THRESHOLD", env)
    with TestClient(create_app("unused", threshold)) as client:
        body = client.post("/predict", json={"text": "I lost my card"}).json()
    assert body["needs_person"] is needs_person
    assert len(body["intents"]) == 2


def test_threshold_outside_0_to_1_stops_the_service(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("intentclf.api.load_predictor", SixtyPercentSure)
    monkeypatch.setenv("INTENTCLF_THRESHOLD", "57.8")
    with pytest.raises(ValueError, match="between 0 and 1"), TestClient(create_app("unused")):
        pass
