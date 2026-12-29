import pytest

from intentclf.cli import main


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
