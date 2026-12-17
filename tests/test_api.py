from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from intentclf.api import create_app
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
