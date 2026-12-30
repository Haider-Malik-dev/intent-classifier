import json
from pathlib import Path

import numpy as np
import pytest

from intentclf.predict import IntentPredictor
from tests.helpers import LABELS, build_tiny_model


@pytest.fixture(scope="module")
def predictor(tiny_model_dir: Path) -> IntentPredictor:
    return IntentPredictor(tiny_model_dir)


def test_predict_proba_shape_and_normalisation(predictor: IntentPredictor) -> None:
    texts = ["i lost my card", "what is the exchange rate", "hello"]
    probs = predictor.predict_proba(texts, batch_size=2)  # forces two batches
    assert probs.shape == (3, len(LABELS))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)


def test_predict_proba_empty_input(predictor: IntentPredictor) -> None:
    assert predictor.predict_proba([]).shape == (0, len(LABELS))


def test_predict_returns_sorted_top_k(predictor: IntentPredictor) -> None:
    [scores] = predictor.predict(["my card was stolen"], top_k=2)
    assert len(scores) == 2
    assert scores[0].score >= scores[1].score
    assert {s.intent for s in scores} <= set(LABELS)


def test_top_k_is_clamped_to_number_of_labels(predictor: IntentPredictor) -> None:
    [scores] = predictor.predict(["hi"], top_k=50)
    assert len(scores) == len(LABELS)
    assert sum(s.score for s in scores) == pytest.approx(1.0, rel=1e-5)


def test_long_input_is_truncated(predictor: IntentPredictor) -> None:
    # Longer than max_position_embeddings; would crash without truncation.
    [scores] = predictor.predict(["card " * 500], top_k=1)
    assert len(scores) == 1


def test_missing_folder_is_not_looked_up_on_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def from_pretrained(*args: object, **kwargs: object) -> None:
        raise AssertionError("a path that does not exist reached from_pretrained")

    monkeypatch.setattr("intentclf.predict.AutoTokenizer.from_pretrained", from_pretrained)
    with pytest.raises(FileNotFoundError, match="no model folder at"):
        IntentPredictor(tmp_path / "bert-tny")


def test_label_map_mismatch_is_rejected(tmp_path: Path) -> None:
    model_dir = build_tiny_model(tmp_path / "model")
    (model_dir / "labels.json").write_text(json.dumps(["only_one"]), encoding="utf-8")
    with pytest.raises(ValueError, match="label map"):
        IntentPredictor(model_dir)
