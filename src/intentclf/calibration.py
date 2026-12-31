"""Can a score be read as the chance of being right?

Test messages are put into bands by their top score. In each band the mean score is compared
with the share of messages the model got right. If the scores mean what they say, the two agree.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

BANDS = 10


def calibration(confidence: Sequence[float], correct: Sequence[bool]) -> dict[str, Any]:
    """Score against accuracy in ten bands of equal width, and the average gap between them.

    The average is weighted by the messages in each band, which is known as the expected
    calibration error. Bands without a message are left out.
    """
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=bool)
    band = np.minimum((conf * BANDS).astype(int), BANDS - 1)
    rows = []
    gap = 0.0
    for number in np.unique(band):
        inside = band == number
        score, accuracy = float(conf[inside].mean()), float(ok[inside].mean())
        gap += float(inside.mean()) * abs(score - accuracy)
        rows.append(
            {
                "from": number / BANDS,
                "to": (number + 1) / BANDS,
                "messages": int(inside.sum()),
                "mean_score": round(score, 4),
                "accuracy": round(accuracy, 4),
            }
        )
    return {"expected_calibration_error": round(gap, 4), "bands": rows}
