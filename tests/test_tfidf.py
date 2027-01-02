import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from intentclf import baseline, evaluate
from intentclf.api import create_app
from intentclf.baseline import BASELINES, run_baseline
from intentclf.cli import main
from intentclf.config import TrainConfig
from intentclf.data import Banking77, Split
from intentclf.predict import load_predictor
from intentclf.tfidf import TfidfPredictor, save_tfidf
from tests.helpers import LABELS, make_split

SELECTED = "tfidf-wordchar-logreg"
TEXTS = [
    "I LOST my card!",
    "what's the exchange rate for \u20ac50?",
    "crad delivrey is late",
    "\u06a9\u0627\u0631\u0688 \u06a9\u06c1\u0627\u06ba \u06c1\u06d2",
    "",
]


def fitted(kind: str = SELECTED, labels: list[str] = LABELS) -> Pipeline:
    split = make_split(labels)
    return BASELINES[kind].build(0.1).fit(split.texts, split.labels)


@pytest.fixture
def saved(tmp_path: Path) -> Path:
    return save_tfidf(fitted(), LABELS, tmp_path / "model", SELECTED, threshold=0.6)


@pytest.fixture
def toy_banking77(monkeypatch: pytest.MonkeyPatch, synthetic_split: Split) -> Banking77:
    test = Split([f"{text} thanks" for text in synthetic_split.texts], synthetic_split.labels)
    data = Banking77(train=synthetic_split, test=test, label_names=LABELS)
    monkeypatch.setattr(baseline, "load_banking77", lambda: data)
    monkeypatch.setattr(evaluate, "load_banking77", lambda: data)
    return data


@pytest.mark.parametrize("labels", [LABELS, LABELS[:2]])
@pytest.mark.parametrize("kind", ["tfidf-logreg", SELECTED])
def test_saved_model_scores_exactly_like_the_fitted_one(
    kind: str, labels: list[str], tmp_path: Path
) -> None:
    model = fitted(kind, labels)
    predictor = load_predictor(save_tfidf(model, labels, tmp_path, kind, threshold=None))

    assert isinstance(predictor, TfidfPredictor)
    assert predictor.labels == labels
    np.testing.assert_array_equal(predictor.predict_proba(TEXTS), model.predict_proba(TEXTS))
    assert predictor.predict_proba([]).shape == (0, len(labels))


def test_label_map_of_another_length_is_rejected(saved: Path) -> None:
    (saved / "labels.json").write_text(json.dumps(LABELS[:2]), encoding="utf-8")
    with pytest.raises(ValueError, match="label map has 2 entries but the model has 3 outputs"):
        load_predictor(saved)


def test_weights_that_need_pickle_are_refused(saved: Path) -> None:
    np.savez(saved / "tfidf.npz", idf_word=np.array([{"any": "object"}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        load_predictor(saved)


@pytest.mark.parametrize("command", [["predict", "hi"], ["serve", "--port", "0"], ["evaluate"]])
@pytest.mark.parametrize(
    ("file", "content"),
    [
        ("tfidf.json", b"{"),
        ("tfidf.json", b"{}"),
        ("tfidf.npz", b"PK"),
        ("labels.json", b'"card_arrival"'),
        ("labels.json", None),
        ("tfidf.json", None),
    ],
)
def test_a_damaged_model_folder_ends_with_one_line(
    saved: Path, command: list[str], file: str, content: bytes | None
) -> None:
    if content is None:
        (saved / file).unlink()
    else:
        (saved / file).write_bytes(content)
    with pytest.raises(SystemExit) as stopped:
        main([*command, "--model-dir", str(saved)])
    message = str(stopped.value)
    assert message.startswith(f"intentclf {command[0]}: ")
    assert str(saved) in message
    assert "\n" not in message


def test_models_without_a_score_per_intent_are_not_saved(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no scores between 0 and 1"):
        save_tfidf(fitted("tfidf-wordchar-svm"), LABELS, tmp_path, "svm", None)
    with pytest.raises(ValueError, match="did not see every intent"):
        save_tfidf(fitted(labels=LABELS[:2]), LABELS, tmp_path, SELECTED, None)
    with pytest.raises(SystemExit, match="no scores between 0 and 1"):
        main(["baseline", "--model", "tfidf-wordchar-svm", "--save-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_evaluate_repeats_the_baseline_report_from_the_saved_folder(
    toy_banking77: Banking77, tmp_path: Path
) -> None:
    config = TrainConfig(val_fraction=0.3, seed=1)
    fresh = run_baseline(config, tmp_path / "fresh", SELECTED, save_dir=tmp_path / "model")
    again = evaluate.evaluate_model(tmp_path / "model", tmp_path / "again")

    same = ("accuracy", "macro_f1", "rejection", "calibration", "per_class", "most_confused")
    for key in same:
        assert again[key] == fresh[key], key
    chosen = next(r for r in fresh["rejection"]["rows"] if r["target_accuracy"] == 0.95)
    threshold = load_predictor(tmp_path / "model").threshold
    assert threshold == pytest.approx(chosen["threshold"], abs=1e-4)

    report = (tmp_path / "again" / "report.md").read_text(encoding="utf-8")
    assert "## Scores against accuracy" in report
    svm = run_baseline(config, tmp_path / "svm", "tfidf-wordchar-svm")
    assert "calibration" not in svm

    toy_banking77.label_names = LABELS[::-1]
    with pytest.raises(ValueError, match="does not match the BANKING77 label names"):
        evaluate.evaluate_model(tmp_path / "model", tmp_path / "again")
    with pytest.raises(SystemExit, match="^intentclf evaluate: .*label map does not match"):
        main(["evaluate", "--model-dir", str(tmp_path / "model"), "--out", str(tmp_path / "again")])


@pytest.mark.parametrize("option", ["--out", "--save-dir"])
def test_a_folder_that_cannot_be_written_to_stops_the_run_before_the_fits(
    option: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, toy_banking77: Banking77
) -> None:
    def fit_baseline(*args: object) -> None:
        raise AssertionError("the fits take minutes and their result would be lost")

    monkeypatch.setattr(baseline, "fit_baseline", fit_baseline)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("mine", encoding="utf-8")
    for taken in ("notes.txt", "notes.txt/model"):
        with pytest.raises(
            SystemExit, match="intentclf baseline: cannot write to notes"
        ) as stopped:
            main(["baseline", option, taken])
        assert "\n" not in str(stopped.value)
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_evaluate_checks_the_report_folder_first(
    saved: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def load_banking77() -> None:
        raise AssertionError("the report folder was not checked first")

    monkeypatch.setattr(evaluate, "load_banking77", load_banking77)
    (tmp_path / "report").write_text("mine", encoding="utf-8")
    with pytest.raises(SystemExit, match="intentclf evaluate: cannot write to"):
        main(["evaluate", "--model-dir", str(saved), "--out", str(tmp_path / "report")])


@pytest.mark.parametrize(
    ("threshold", "used", "flagged"), [(None, 0.6, True), (0.0, 0.0, False), (0.9, 0.9, True)]
)
def test_api_uses_the_saved_threshold_unless_told_otherwise(
    saved: Path,
    monkeypatch: pytest.MonkeyPatch,
    threshold: float | None,
    used: float,
    flagged: bool,
) -> None:
    monkeypatch.delenv("INTENTCLF_THRESHOLD", raising=False)
    with TestClient(create_app(saved, threshold)) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "model": "model",
            "num_intents": 3,
            "threshold": used,
        }
        # Nothing in the message was seen in training, so no intent gets a high score.
        body = client.post("/predict", json={"text": "zzz", "top_k": 1}).json()
    assert body["intents"][0]["score"] < 0.6
    assert body["needs_person"] is flagged


def test_predict_needs_no_transformer_libraries(saved: Path) -> None:
    code = (
        "import sys\n"
        "from intentclf.cli import main\n"
        "main(sys.argv[1:])\n"
        "loaded = {'torch', 'transformers', 'datasets'} & set(sys.modules)\n"
        "sys.exit(f'imported {loaded}' if loaded else 0)\n"
    )
    args = ["predict", "--model-dir", str(saved), "--top-k", "1", "someone took my card", "zzz"]
    done = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    sure, top, unsure, _, flag = done.stdout.splitlines()
    assert (sure, unsure) == ("someone took my card", "zzz")
    assert top.endswith("  lost_or_stolen_card")
    assert flag == "  below 0.600: send to a person"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_predict_reads_a_file_and_writes_json_lines(
    saved: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], encoding: str
) -> None:
    file = tmp_path / "messages.txt"
    file.write_bytes("someone took my card\r\n\r\n  zzz \r\n".encode(encoding))
    main(["predict", "--model-dir", str(saved), "--file", str(file), "--json", "--top-k", "1"])
    out, err = capsys.readouterr()
    sure, unsure = (json.loads(line) for line in out.splitlines())
    assert (sure["text"], unsure["text"]) == ("someone took my card", "zzz")
    assert sure["intents"][0]["intent"] == "lost_or_stolen_card"
    assert (sure["needs_person"], unsure["needs_person"]) == (False, True)
    assert err == "2 messages, 1 for a person\n"


def test_predict_reads_a_pipe_as_utf8(saved: Path) -> None:
    text = "کارڈ کہاں ہے"
    done = subprocess.run(
        [sys.executable, "-m", "intentclf.cli", "predict", "--model-dir", saved, "--file", "-"],
        input=text.encode(),
        capture_output=True,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.decode().splitlines()[0] == text


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        ([], "either messages or --file"),
        (["hi", "--file", "x.txt"], "either messages or --file"),
        ([" "], "no message"),
        (["--file", "missing.txt"], "cannot read missing.txt"),
    ],
)
def test_predict_without_a_message_says_so(saved: Path, args: list[str], reason: str) -> None:
    with pytest.raises(SystemExit, match=reason):
        main(["predict", "--model-dir", str(saved), *args])


@pytest.mark.parametrize("number", ["0", "-5"])
def test_predict_refuses_to_show_no_intents(
    saved: Path, capsys: pytest.CaptureFixture[str], number: str
) -> None:
    with pytest.raises(SystemExit):
        main(["predict", "--model-dir", str(saved), "--top-k", number, "hi"])
    assert f"--top-k: must be at least 1, got {number}" in capsys.readouterr().err
