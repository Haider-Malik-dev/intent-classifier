import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from intentclf.calibration import calibration
from intentclf.config import BadModelError, require_writable_dir
from intentclf.data import Banking77, Split, load_banking77, train_val_split
from intentclf.predict import load_predictor
from intentclf.rejection import rejection_analysis
from intentclf.report import write_report

TRAIN_SUMMARY = "train_summary.json"


def evaluate_model(
    model_dir: str | Path, report_dir: str | Path, batch_size: int = 64
) -> dict[str, Any]:
    predictor = load_predictor(model_dir)
    require_writable_dir(report_dir)
    data = load_banking77()
    # Label ids are positions in the dataset's ClassLabel list; a model trained against a
    # different ordering would score near zero without any error, so check up front.
    if predictor.labels != data.label_names:
        raise BadModelError(f"{model_dir}: label map does not match the BANKING77 label names")

    start = time.perf_counter()
    probs = predictor.predict_proba(data.test.texts, batch_size=batch_size)
    elapsed = time.perf_counter() - start
    test_pred = probs.argmax(axis=1)

    test_correct = test_pred == np.asarray(data.test.labels)

    extra: dict[str, Any] = {
        "inference_time_s": round(elapsed, 1),
        "calibration": calibration(probs.max(axis=1), test_correct),
    }
    val = validation_split_for(model_dir, data)
    if val is not None:
        # The rejection threshold is picked on the same validation split the checkpoint
        # was selected on, never on the test set.
        val_probs = predictor.predict_proba(val.texts, batch_size=batch_size)
        extra["rejection"] = rejection_analysis(
            val_probs.max(axis=1),
            val_probs.argmax(axis=1) == np.asarray(val.labels),
            probs.max(axis=1),
            test_correct,
            score_name="top softmax probability",
        )

    return write_report(
        data.test.labels,
        test_pred.tolist(),
        data.label_names,
        report_dir,
        model_name=Path(model_dir).name,
        extra=extra,
        texts=data.test.texts,
    )


def validation_split_for(model_dir: str | Path, data: Banking77) -> Split | None:
    """Rebuild the validation split a model was trained against, from its train summary.

    Returns None for a model directory without train_summary.json (for example one
    trained elsewhere), in which case no rejection threshold can be chosen.
    """
    path = Path(model_dir) / TRAIN_SUMMARY
    if not path.exists():
        return None
    config = json.loads(path.read_text(encoding="utf-8"))["config"]
    _, val = train_val_split(
        data.train, config["val_fraction"], config["seed"], config.get("subset_size")
    )
    return val
