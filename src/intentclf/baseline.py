import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline, make_pipeline

from intentclf.config import TrainConfig
from intentclf.data import Split, load_banking77, train_val_split
from intentclf.report import write_report

logger = logging.getLogger(__name__)

# Inverse regularisation strength grid; alpha = 1/C in scikit-learn >= 1.10.
ALPHA_GRID = (1.0, 0.1, 0.01, 0.001)


def build_baseline(alpha: float = 0.1) -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(alpha=alpha, max_iter=2000),
    )


def fit_baseline(
    train: Split, val: Split, alpha_grid: Sequence[float] = ALPHA_GRID
) -> tuple[Pipeline, dict[float, float]]:
    """Fit one model per alpha and keep the best by validation macro-F1."""
    models: dict[float, Pipeline] = {}
    val_scores: dict[float, float] = {}
    for alpha in alpha_grid:
        models[alpha] = build_baseline(alpha).fit(train.texts, train.labels)
        val_pred = models[alpha].predict(val.texts)
        val_scores[alpha] = float(f1_score(val.labels, val_pred, average="macro", zero_division=0))
        logger.info("alpha=%g val macro-F1=%.4f", alpha, val_scores[alpha])
    best = max(val_scores, key=lambda a: val_scores[a])
    return models[best], val_scores


def run_baseline(config: TrainConfig, report_dir: str | Path) -> dict[str, Any]:
    # Same seed, validation fraction and subset as the transformer run, so both models
    # see exactly the same training examples.
    data = load_banking77()
    train, val = train_val_split(data.train, config.val_fraction, config.seed, config.subset_size)

    start = time.perf_counter()
    model, val_scores = fit_baseline(train, val)
    fit_time = time.perf_counter() - start

    best_alpha = model.named_steps["logisticregression"].alpha
    return write_report(
        data.test.labels,
        model.predict(data.test.texts).tolist(),
        data.label_names,
        report_dir,
        model_name="tfidf-logreg",
        extra={
            "alpha": best_alpha,
            "val_macro_f1_by_alpha": {str(a): round(s, 4) for a, s in val_scores.items()},
            "train_examples": len(train),
            "fit_time_s": round(fit_time, 1),
        },
    )
