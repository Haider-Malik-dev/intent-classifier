from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

if TYPE_CHECKING:
    from transformers import EvalPrediction


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def trainer_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    return classification_metrics(labels, np.argmax(logits, axis=-1))


def most_confused_pairs(
    cm: np.ndarray, label_names: Sequence[str], k: int = 15
) -> list[dict[str, str | int]]:
    """Largest off-diagonal cells of a confusion matrix (rows = true, columns = predicted)."""
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    flat = np.argsort(off_diag, axis=None, kind="stable")[::-1][:k]
    pairs = []
    for idx in flat:
        true_id, pred_id = np.unravel_index(idx, cm.shape)
        count = int(off_diag[true_id, pred_id])
        if count == 0:
            break
        pairs.append(
            {"true": label_names[true_id], "predicted": label_names[pred_id], "count": count}
        )
    return pairs


def confused_intent_pairs(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_names: Sequence[str],
    texts: Sequence[str] | None = None,
    k: int = 10,
    examples: int = 3,
) -> list[dict[str, Any]]:
    """Intent pairs mixed up most often, counting both directions together.

    `most_confused_pairs` lists A -> B and B -> A separately; for error analysis the
    question is usually which two intents the model cannot tell apart, whichever way
    round. Ties are broken by intent name so the output is stable.
    """
    pairs: dict[tuple[int, int], dict[str, Any]] = {}
    for i, (true_id, pred_id) in enumerate(zip(y_true, y_pred, strict=True)):
        if true_id == pred_id:
            continue
        a, b = sorted((int(true_id), int(pred_id)))
        pair = pairs.setdefault(
            (a, b),
            {
                "a": label_names[a],
                "b": label_names[b],
                "a_as_b": 0,
                "b_as_a": 0,
                "total": 0,
                "examples": [],
            },
        )
        pair["a_as_b" if true_id == a else "b_as_a"] += 1
        pair["total"] += 1
        if texts is not None and len(pair["examples"]) < examples:
            pair["examples"].append(
                {
                    "text": texts[i],
                    "true": label_names[true_id],
                    "predicted": label_names[pred_id],
                }
            )
    ranked = sorted(pairs.values(), key=lambda p: (-p["total"], p["a"], p["b"]))
    return ranked[:k]
