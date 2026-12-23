import json

import numpy as np
import pytest

from intentclf.rejection import coverage_and_accuracy, pick_threshold, rejection_analysis

CONF = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
CORRECT = [True, True, False, True, True, False]


def test_coverage_and_accuracy() -> None:
    assert coverage_and_accuracy(CONF, CORRECT, 0.75) == (pytest.approx(2 / 6), 1.0)
    assert coverage_and_accuracy(CONF, CORRECT, 0.0) == (1.0, pytest.approx(4 / 6))


def test_nothing_kept_has_no_accuracy() -> None:
    assert coverage_and_accuracy(CONF, CORRECT, 0.95) == (0.0, None)


def test_pick_threshold_keeps_as_much_as_the_target_allows() -> None:
    # Keeping the top 2 is 100% correct, the top 5 is 80%, all 6 is 67%.
    assert pick_threshold(CONF, CORRECT, 1.0) == 0.8
    assert pick_threshold(CONF, CORRECT, 0.8) == 0.5
    assert pick_threshold(CONF, CORRECT, 0.5) == 0.4


def test_pick_threshold_looks_past_a_dip_in_accuracy() -> None:
    # Top 3 is 67% correct, but the top 5 is back up to 80%: the 0.8 target is met at 0.5.
    assert pick_threshold(CONF, CORRECT, 0.75) == 0.5


def test_pick_threshold_treats_ties_as_one_group() -> None:
    conf = [0.9, 0.7, 0.7, 0.5]
    correct = [True, True, False, True]
    # Cutting between the two 0.7s is impossible, so 100% is only reached at 0.9.
    assert pick_threshold(conf, correct, 1.0) == 0.9


def test_unreachable_target_gives_none() -> None:
    assert pick_threshold([0.9, 0.8], [False, True], 0.99) is None
    assert pick_threshold([], [], 0.9) is None


def test_rejection_analysis_rows() -> None:
    rng = np.random.default_rng(0)
    val_conf = rng.random(200)
    # Higher confidence -> more likely correct, as with a reasonable classifier.
    val_ok = rng.random(200) < val_conf
    test_conf = rng.random(200)
    test_ok = rng.random(200) < test_conf

    result = rejection_analysis(val_conf, val_ok, test_conf, test_ok, targets=(0.8, 0.9))

    keep_all, *rows = result["rows"]
    assert keep_all["threshold"] is None
    assert keep_all["test_coverage"] == 1.0
    assert [r["target_accuracy"] for r in rows] == [0.8, 0.9]
    # A stricter target can only raise the threshold and lower coverage.
    assert rows[0]["threshold"] <= rows[1]["threshold"]
    assert rows[0]["val_coverage"] >= rows[1]["val_coverage"]
    assert all(r["val_accuracy"] >= r["target_accuracy"] for r in rows)
    json.dumps(result)  # goes into metrics.json


def test_rejection_analysis_with_unreachable_target() -> None:
    result = rejection_analysis([0.9, 0.8], [False, True], [0.9], [True], targets=(0.99,))
    row = result["rows"][1]
    assert row["threshold"] is None
    assert row["test_coverage"] is None
