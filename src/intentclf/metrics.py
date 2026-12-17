from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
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
