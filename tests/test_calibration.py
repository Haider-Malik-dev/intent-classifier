import pytest

from intentclf.calibration import calibration


def test_scores_that_mean_what_they_say_have_no_gap() -> None:
    report = calibration([0.75] * 4, [True, True, True, False])
    assert report["expected_calibration_error"] == 0
    assert report["bands"] == [
        {"from": 0.7, "to": 0.8, "messages": 4, "mean_score": 0.75, "accuracy": 0.75}
    ]


def test_the_gap_is_weighted_by_messages_and_does_not_cancel_out() -> None:
    # Three messages that claim too much and one that claims too little.
    report = calibration([0.95, 0.95, 0.95, 0.6], [True, True, False, True])
    too_sure = 0.95 - 2 / 3
    assert report["expected_calibration_error"] == pytest.approx(
        0.75 * too_sure + 0.25 * 0.4, abs=1e-4
    )
    assert [row["messages"] for row in report["bands"]] == [1, 3]


def test_a_score_of_one_is_in_the_last_band() -> None:
    assert calibration([1.0], [True])["bands"][0]["to"] == 1.0
