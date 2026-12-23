import json
from pathlib import Path

import numpy as np
import pytest

from intentclf.metrics import classification_metrics, confused_intent_pairs, most_confused_pairs
from intentclf.rejection import rejection_analysis
from intentclf.report import write_report


def test_classification_metrics() -> None:
    metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert metrics["accuracy"] == pytest.approx(0.75)
    # class 0: P=1, R=0.5, F1=2/3; class 1: P=2/3, R=1, F1=0.8
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_most_confused_pairs_ignores_diagonal_and_sorts() -> None:
    cm = np.array([[50, 3, 0], [7, 40, 1], [0, 0, 60]])
    pairs = most_confused_pairs(cm, ["a", "b", "c"], k=5)
    assert pairs == [
        {"true": "b", "predicted": "a", "count": 7},
        {"true": "a", "predicted": "b", "count": 3},
        {"true": "b", "predicted": "c", "count": 1},
    ]


def test_most_confused_pairs_respects_k() -> None:
    cm = np.ones((4, 4), dtype=int)
    assert len(most_confused_pairs(cm, list("abcd"), k=2)) == 2


def test_write_report_creates_files(tmp_path: Path) -> None:
    labels = ["a", "b", "c"]
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    metrics = write_report(y_true, y_pred, labels, tmp_path, model_name="toy", extra={"alpha": 1.0})

    assert {p.name for p in tmp_path.iterdir()} == {
        "metrics.json",
        "report.md",
        "confusion_matrix.png",
    }
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert saved["accuracy"] == pytest.approx(4 / 6)
    assert saved["alpha"] == 1.0
    assert set(saved["per_class"]) == set(labels)
    assert metrics["most_confused"][0]["count"] == 1
    assert "| a | b | 1 |" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_confused_intent_pairs_counts_both_directions() -> None:
    labels = ["a", "b", "c"]
    y_true = [0, 0, 1, 1, 1, 2, 2]
    y_pred = [1, 0, 0, 0, 2, 2, 1]
    texts = [f"t{i}" for i in range(len(y_true))]

    pairs = confused_intent_pairs(y_true, y_pred, labels, texts, examples=2)

    assert [(p["a"], p["b"], p["a_as_b"], p["b_as_a"], p["total"]) for p in pairs] == [
        ("a", "b", 1, 2, 3),
        ("b", "c", 1, 1, 2),
    ]
    assert pairs[0]["examples"] == [
        {"text": "t0", "true": "a", "predicted": "b"},
        {"text": "t2", "true": "b", "predicted": "a"},
    ]


def test_confused_intent_pairs_respects_k_and_works_without_texts() -> None:
    pairs = confused_intent_pairs([0, 1, 2], [1, 2, 0], ["a", "b", "c"], k=2)
    assert len(pairs) == 2
    assert all(p["examples"] == [] for p in pairs)


def test_write_report_with_texts_and_rejection(tmp_path: Path) -> None:
    labels = ["a", "b"]
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 0]
    rejection = rejection_analysis(
        [0.9, 0.6, 0.8, 0.5], [True, False, True, False], [0.9, 0.4], [True, False]
    )
    metrics = write_report(
        y_true,
        y_pred,
        labels,
        tmp_path,
        model_name="toy",
        extra={"rejection": rejection},
        texts=["one", "two", "three", "four"],
    )

    assert metrics["confused_intent_pairs"][0]["total"] == 2
    pairs_md = (tmp_path / "confused_pairs.md").read_text(encoding="utf-8")
    assert "| a | b | 1 | 1 | 2 |" in pairs_md
    assert '"two" (a predicted as b)' in pairs_md
    report_md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "## Low-confidence rejection" in report_md
    assert "**0.95 (chosen)**" in report_md
