import io

import pytest

from intentclf.cli import main
from intentclf.predict import IntentScore


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], "reports/distilbert"),
        (["--model-dir", "models/bert-tiny-banking77"], "reports/bert-tiny"),
        (["--model-dir", "models/smoke-bert-tiny/"], "reports/smoke-bert-tiny"),
        (["--model-dir", "models/smoke-bert-tiny", "--out", "elsewhere"], "elsewhere"),
    ],
)
def test_evaluate_writes_each_model_to_its_own_folder(
    monkeypatch: pytest.MonkeyPatch, args: list[str], expected: str
) -> None:
    written = []

    def evaluate_model(model_dir: str, out: str, batch_size: int) -> dict[str, float]:
        written.append(out)
        return {"accuracy": 0.5, "macro_f1": 0.5}

    monkeypatch.setattr("intentclf.evaluate.evaluate_model", evaluate_model)
    main(["evaluate", *args])
    assert written == [expected]


def test_predict_prints_an_emoji_into_a_windows_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    class Predictor:
        def __init__(self, model_dir: str) -> None:
            pass

        def predict(self, texts: list[str], top_k: int) -> list[list[IntentScore]]:
            return [[IntentScore("card_arrival", 0.9)] for _ in texts]

    text = "Where is my card? \U0001f621"
    pipe = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr("intentclf.predict.IntentPredictor", Predictor)
    monkeypatch.setattr("sys.stdout", pipe)

    main(["predict", text])

    pipe.flush()
    lines = pipe.buffer.getvalue().decode("utf-8").splitlines()
    assert lines == [text, "  0.900  card_arrival"]
