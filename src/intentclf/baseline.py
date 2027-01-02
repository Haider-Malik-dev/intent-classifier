import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.svm import LinearSVC

from intentclf.calibration import calibration
from intentclf.config import TrainConfig, require_writable_dir
from intentclf.data import Split, load_banking77, repeated_texts, train_val_split
from intentclf.evaluate import TRAIN_SUMMARY
from intentclf.rejection import CHOSEN_TARGET, pick_threshold, rejection_analysis
from intentclf.report import write_report
from intentclf.tfidf import save_tfidf

logger = logging.getLogger(__name__)

# Inverse regularisation strength grid; alpha = 1/C in scikit-learn >= 1.10.
ALPHA_GRID = (1.0, 0.1, 0.01, 0.001)
# LinearSVC still takes C (larger C = weaker regularisation).
C_GRID = (0.01, 0.1, 1.0, 10.0)


def word_features() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)


def word_char_features() -> FeatureUnion:
    # Character n-grams inside word boundaries catch inflections and typos that word
    # n-grams treat as unrelated tokens ("verify" / "verified" / "verifying").
    # min_df=2 drops n-grams seen in only one training message, which are mostly noise.
    return FeatureUnion(
        [
            ("word", word_features()),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2
                ),
            ),
        ]
    )


def build_baseline(alpha: float = 0.1) -> Pipeline:
    return make_pipeline(word_features(), LogisticRegression(alpha=alpha, max_iter=2000))


def build_word_char_logreg(alpha: float = 0.1) -> Pipeline:
    return make_pipeline(word_char_features(), LogisticRegression(alpha=alpha, max_iter=2000))


def build_word_char_svm(c: float = 1.0) -> Pipeline:
    return make_pipeline(word_char_features(), LinearSVC(C=c))


@dataclass(frozen=True)
class BaselineSpec:
    """One classical model family and the regularisation grid searched on validation."""

    name: str
    description: str
    param: str
    grid: tuple[float, ...]
    build: Callable[[float], Pipeline]
    report_dir: str
    # Decision values have no fixed range, so a model without probabilities is not served.
    has_probabilities: bool = True


BASELINES: dict[str, BaselineSpec] = {
    spec.name: spec
    for spec in (
        BaselineSpec(
            name="tfidf-logreg",
            description="TF-IDF word 1-2 grams + logistic regression",
            param="alpha",
            grid=ALPHA_GRID,
            build=build_baseline,
            report_dir="reports/baseline",
        ),
        BaselineSpec(
            name="tfidf-wordchar-logreg",
            description="TF-IDF word 1-2 grams + char 2-5 grams + logistic regression",
            param="alpha",
            grid=ALPHA_GRID,
            build=build_word_char_logreg,
            report_dir="reports/tfidf-wordchar-logreg",
        ),
        BaselineSpec(
            name="tfidf-wordchar-svm",
            description="TF-IDF word 1-2 grams + char 2-5 grams + linear SVM",
            param="C",
            grid=C_GRID,
            build=build_word_char_svm,
            report_dir="reports/tfidf-wordchar-svm",
            has_probabilities=False,
        ),
    )
}
DEFAULT_BASELINE = "tfidf-logreg"


@dataclass
class BaselineFit:
    model: Pipeline
    param: str
    best: float
    val_scores: dict[float, float]


def fit_baseline(
    train: Split,
    val: Split,
    kind: str = DEFAULT_BASELINE,
    grid: Sequence[float] | None = None,
) -> BaselineFit:
    """Fit one model per grid value and keep the best by validation macro-F1."""
    spec = BASELINES[kind]
    models: dict[float, Pipeline] = {}
    val_scores: dict[float, float] = {}
    for value in grid or spec.grid:
        models[value] = spec.build(value).fit(train.texts, train.labels)
        val_pred = models[value].predict(val.texts)
        val_scores[value] = float(f1_score(val.labels, val_pred, average="macro", zero_division=0))
        logger.info("%s %s=%g val macro-F1=%.4f", kind, spec.param, value, val_scores[value])
    best = max(val_scores, key=lambda v: val_scores[v])
    return BaselineFit(models[best], spec.param, best, val_scores)


def predict_with_confidence(model: Pipeline, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Predicted label ids and a per-text confidence (higher = more sure).

    Logistic regression gives the top softmax probability. LinearSVC has no
    probabilities, so its confidence is the top decision-function value; the two are
    on different scales, but a threshold only needs the ordering.
    """
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(texts)
    else:
        scores = model.decision_function(texts)
    classes = model.classes_
    return classes[scores.argmax(axis=1)], scores.max(axis=1)


def run_baseline(
    config: TrainConfig,
    report_dir: str | Path | None = None,
    kind: str = DEFAULT_BASELINE,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit, pick on validation, report on the test set and, with `save_dir`, keep the model."""
    spec = BASELINES[kind]
    report_dir = require_writable_dir(report_dir or spec.report_dir)
    if save_dir is not None:
        require_writable_dir(save_dir)
    # Same seed, validation fraction and subset as the transformer run, so both models
    # see exactly the same training examples.
    data = load_banking77()
    train, val = train_val_split(data.train, config.val_fraction, config.seed, config.subset_size)

    start = time.perf_counter()
    fit = fit_baseline(train, val, kind)
    fit_time = time.perf_counter() - start

    val_pred, val_conf = predict_with_confidence(fit.model, val.texts)
    val_correct = val_pred == np.asarray(val.labels)
    if save_dir is not None:
        threshold = pick_threshold(val_conf, val_correct, CHOSEN_TARGET)
        save_tfidf(fit.model, data.label_names, save_dir, spec.name, threshold)
        summary = {
            # What `evaluate` needs to rebuild the same validation split.
            "config": {
                "val_fraction": config.val_fraction,
                "seed": config.seed,
                "subset_size": config.subset_size,
            },
            spec.param: fit.best,
            "train_examples": len(train),
            "val_examples": len(val),
            "val_macro_f1": fit.val_scores[fit.best],
        }
        path = Path(save_dir) / TRAIN_SUMMARY
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    test_pred, test_conf = predict_with_confidence(fit.model, data.test.texts)
    test_correct = test_pred == np.asarray(data.test.labels)
    rejection = rejection_analysis(
        val_conf,
        val_correct,
        test_conf,
        test_correct,
        score_name="top softmax probability"
        if hasattr(fit.model, "predict_proba")
        else "top decision-function value",
    )
    return write_report(
        data.test.labels,
        test_pred.tolist(),
        data.label_names,
        report_dir,
        model_name=spec.name,
        texts=data.test.texts,
        extra={
            "description": spec.description,
            "param": spec.param,
            spec.param: fit.best,
            f"val_macro_f1_by_{spec.param}": {
                str(v): round(s, 4) for v, s in fit.val_scores.items()
            },
            "val_macro_f1": round(fit.val_scores[fit.best], 4),
            "train_examples": len(train),
            "val_texts_also_in_train": repeated_texts(train, val),
            "test_texts_also_in_train": repeated_texts(train, data.test),
            "fit_time_s": round(fit_time, 1),
            "grid_size": len(fit.val_scores),
            "rejection": rejection,
            # A decision value of an SVM is not a chance, so there is nothing to compare.
            **(
                {"calibration": calibration(test_conf, test_correct)}
                if spec.has_probabilities
                else {}
            ),
        },
    )
