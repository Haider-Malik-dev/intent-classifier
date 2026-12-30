"""Save a fitted TF-IDF model as plain data, and score messages with the saved copy.

`tfidf.json` holds the settings and the n-grams, `tfidf.npz` the numbers. A joblib or pickle
file would be less code, but opening one can run anything its author put in it. These two
files are only read as text and arrays.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline

from intentclf.config import confidence_threshold, require_model_dir
from intentclf.data import load_label_map, save_label_map
from intentclf.predict import TFIDF_FILE, Predictor

WEIGHTS_FILE = "tfidf.npz"
FORMAT = 1
# Every setting that changes how a message is turned into features once the model is fitted.
SETTINGS = (
    "analyzer",
    "binary",
    "lowercase",
    "ngram_range",
    "norm",
    "smooth_idf",
    "strip_accents",
    "sublinear_tf",
    "token_pattern",
    "use_idf",
)


def save_tfidf(
    model: Pipeline,
    label_names: Sequence[str],
    directory: str | Path,
    name: str,
    threshold: float | None,
) -> Path:
    """Write a pipeline from `intentclf.baseline` to a folder that `TfidfPredictor` can load."""
    features, classifier = model[0], model[-1]
    if not isinstance(classifier, LogisticRegression):
        raise ValueError(f"{name} has no scores between 0 and 1, so it cannot be saved and served")
    if classifier.classes_.tolist() != list(range(len(label_names))):
        raise ValueError(f"{name} did not see every intent, so its scores do not match the labels")

    union = isinstance(features, FeatureUnion)
    vectorizers = features.transformer_list if union else [("word", features)]
    spec = {
        "format": FORMAT,
        "model": name,
        "threshold": threshold,
        "vectorizers": [
            {
                "name": part,
                "settings": {key: vectorizer.get_params()[key] for key in SETTINGS},
                "terms": vectorizer.get_feature_names_out().tolist(),
            }
            for part, vectorizer in vectorizers
        ],
    }
    weights = {f"idf_{part}": vectorizer.idf_ for part, vectorizer in vectorizers}

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # The JSON file marks a finished folder, so it goes first when replacing and last when writing.
    (directory / TFIDF_FILE).unlink(missing_ok=True)
    np.savez(
        directory / WEIGHTS_FILE,
        coef=classifier.coef_,
        intercept=classifier.intercept_,
        **weights,
    )
    save_label_map(list(label_names), directory)
    (directory / TFIDF_FILE).write_text(json.dumps(spec), encoding="utf-8")
    return directory


class TfidfPredictor(Predictor):
    """Loads a folder written by `save_tfidf` and scores texts exactly as the fitted model did."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = require_model_dir(model_dir)
        spec = json.loads((self.model_dir / TFIDF_FILE).read_text(encoding="utf-8"))
        if spec.get("format") != FORMAT:
            raise ValueError(f"{self.model_dir}: only format {FORMAT} of {TFIDF_FILE} is supported")
        saved = spec["threshold"]
        self.threshold = None if saved is None else confidence_threshold(saved)
        self.labels = load_label_map(self.model_dir)

        with np.load(self.model_dir / WEIGHTS_FILE, allow_pickle=False) as weights:
            vectorizers = [
                (part["name"], _vectorizer(part, weights[f"idf_{part['name']}"]))
                for part in spec["vectorizers"]
            ]
            classifier = LogisticRegression()
            classifier.coef_, classifier.intercept_ = weights["coef"], weights["intercept"]
        # Two intents share one row of weights, more than two have a row each.
        outputs = 2 if len(classifier.coef_) == 1 else len(classifier.coef_)
        if len(self.labels) != outputs:
            raise ValueError(
                f"{self.model_dir}: label map has {len(self.labels)} entries but the model "
                f"has {outputs} outputs"
            )
        classifier.classes_ = np.arange(outputs)
        classifier.n_features_in_ = classifier.coef_.shape[1]
        features = vectorizers[0][1] if len(vectorizers) == 1 else FeatureUnion(vectorizers)
        self.model = make_pipeline(features, classifier)

    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        # Rows are sparse and cheap, so unlike a transformer this needs no batches.
        if not texts:
            return np.empty((0, len(self.labels)))
        return self.model.predict_proba(texts)


def _vectorizer(part: dict, idf: np.ndarray) -> TfidfVectorizer:
    settings = {**part["settings"], "ngram_range": tuple(part["settings"]["ngram_range"])}
    vocabulary = {term: column for column, term in enumerate(part["terms"])}
    vectorizer = TfidfVectorizer(**settings, vocabulary=vocabulary)
    vectorizer.idf_ = idf  # scikit-learn refuses it if the length does not match the terms
    return vectorizer
