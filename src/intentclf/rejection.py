"""Low-confidence rejection: hand uncertain messages to a person instead of auto-routing.

A threshold is chosen on the validation split as the lowest confidence at which the
messages kept reach a target accuracy, then applied unchanged to the test split. The
test columns therefore show what the threshold does on data it was not tuned on.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

TARGET_ACCURACIES = (0.90, 0.95, 0.97, 0.99)
# The operating point reported in the README: 19 in 20 auto-routed messages correct.
CHOSEN_TARGET = 0.95


def coverage_and_accuracy(
    confidence: Sequence[float], correct: Sequence[bool], threshold: float
) -> tuple[float, float | None]:
    """Share of examples kept (confidence >= threshold) and accuracy on the kept ones."""
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=bool)
    keep = conf >= threshold
    if not keep.any():
        return 0.0, None
    return float(keep.mean()), float(ok[keep].mean())


def pick_threshold(
    confidence: Sequence[float], correct: Sequence[bool], target_accuracy: float
) -> float | None:
    """Lowest threshold whose kept examples are at least `target_accuracy` correct.

    Lowest threshold means most coverage. Accuracy is not monotonic in the threshold,
    so this scans every cut rather than stopping at the first one that fails. Returns
    None if no threshold reaches the target, not even keeping only the most confident.
    """
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=bool)
    if conf.size == 0:
        return None
    order = np.argsort(-conf, kind="stable")
    conf, ok = conf[order], ok[order]
    running_accuracy = np.cumsum(ok) / np.arange(1, conf.size + 1)
    # A threshold keeps every example scoring >= it, so tied scores are kept or dropped
    # together: only the last position in a run of ties is a real cut.
    end_of_tie = np.append(conf[1:] < conf[:-1], True)
    valid = np.flatnonzero(end_of_tie & (running_accuracy >= target_accuracy))
    if valid.size == 0:
        return None
    return float(conf[valid[-1]])


def rejection_analysis(
    val_confidence: Sequence[float],
    val_correct: Sequence[bool],
    test_confidence: Sequence[float],
    test_correct: Sequence[bool],
    targets: Sequence[float] = TARGET_ACCURACIES,
    chosen_target: float = CHOSEN_TARGET,
    score_name: str = "confidence",
) -> dict[str, Any]:
    """Coverage and accuracy on validation and test for thresholds picked on validation.

    The first row keeps everything (no threshold), for reference.
    """
    rows: list[dict[str, Any]] = []
    for target in (None, *targets):
        if target is None:
            threshold: float | None = -np.inf
        else:
            threshold = pick_threshold(val_confidence, val_correct, target)
        row: dict[str, Any] = {
            "target_accuracy": target,
            "threshold": None if threshold in (None, -np.inf) else round(threshold, 4),
        }
        if threshold is None:
            row.update(dict.fromkeys(_COLUMNS))
        else:
            val_cov, val_acc = coverage_and_accuracy(val_confidence, val_correct, threshold)
            test_cov, test_acc = coverage_and_accuracy(test_confidence, test_correct, threshold)
            row.update(
                val_coverage=_round(val_cov),
                val_accuracy=_round(val_acc),
                test_coverage=_round(test_cov),
                test_accuracy=_round(test_acc),
            )
        rows.append(row)
    return {"score": score_name, "chosen_target": chosen_target, "rows": rows}


_COLUMNS = ("val_coverage", "val_accuracy", "test_coverage", "test_accuracy")


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)
