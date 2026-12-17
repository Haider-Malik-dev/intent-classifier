import time
from pathlib import Path
from typing import Any

from intentclf.data import load_banking77
from intentclf.predict import IntentPredictor
from intentclf.report import write_report


def evaluate_model(
    model_dir: str | Path, report_dir: str | Path, batch_size: int = 64
) -> dict[str, Any]:
    predictor = IntentPredictor(model_dir)
    data = load_banking77()
    # Label ids are positions in the dataset's ClassLabel list; a model trained against a
    # different ordering would score near zero without any error, so check up front.
    if predictor.labels != data.label_names:
        raise ValueError(f"{model_dir}: label map does not match the BANKING77 label names")

    start = time.perf_counter()
    probs = predictor.predict_proba(data.test.texts, batch_size=batch_size)
    elapsed = time.perf_counter() - start

    return write_report(
        data.test.labels,
        probs.argmax(axis=1).tolist(),
        data.label_names,
        report_dir,
        model_name=Path(model_dir).name,
        extra={"inference_time_s": round(elapsed, 1)},
    )
