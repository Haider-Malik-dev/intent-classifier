import numpy as np
import pytest

from intentclf.baseline import BASELINES, build_baseline, fit_baseline, predict_with_confidence
from intentclf.cli import BASELINE_NAMES
from intentclf.data import Split, train_val_split
from intentclf.metrics import classification_metrics


def test_baseline_learns_separable_toy_data(synthetic_split: Split) -> None:
    train, val = train_val_split(synthetic_split, val_fraction=0.3, seed=0)
    fit = fit_baseline(train, val, grid=(1.0, 0.1))

    assert set(fit.val_scores) == {1.0, 0.1}
    assert fit.param == "alpha"
    assert fit.model.named_steps["logisticregression"].alpha == fit.best
    metrics = classification_metrics(val.labels, fit.model.predict(val.texts))
    assert metrics["accuracy"] > 0.9


@pytest.mark.parametrize("kind", ["tfidf-wordchar-logreg", "tfidf-wordchar-svm"])
def test_stronger_baselines_learn_separable_toy_data(synthetic_split: Split, kind: str) -> None:
    train, val = train_val_split(synthetic_split, val_fraction=0.3, seed=0)
    fit = fit_baseline(train, val, kind=kind, grid=BASELINES[kind].grid[:2])

    assert fit.best == max(fit.val_scores, key=lambda v: fit.val_scores[v])
    assert fit.param == BASELINES[kind].param
    metrics = classification_metrics(val.labels, fit.model.predict(val.texts))
    assert metrics["accuracy"] > 0.9


def test_best_value_wins_on_validation_macro_f1(synthetic_split: Split) -> None:
    train, val = train_val_split(synthetic_split, val_fraction=0.3, seed=0)
    # alpha=1000 regularises so hard that every prediction collapses to one class.
    fit = fit_baseline(train, val, grid=(1000.0, 0.1))
    assert fit.val_scores[0.1] > fit.val_scores[1000.0]
    assert fit.best == 0.1


def test_baseline_handles_unseen_words(synthetic_split: Split) -> None:
    model = build_baseline().fit(synthetic_split.texts, synthetic_split.labels)
    probs = model.predict_proba(["completely unrelated words", ""])
    assert probs.shape == (2, 3)


@pytest.mark.parametrize("kind", list(BASELINES))
def test_predict_with_confidence_matches_predict(synthetic_split: Split, kind: str) -> None:
    spec = BASELINES[kind]
    model = spec.build(spec.grid[1]).fit(synthetic_split.texts, synthetic_split.labels)
    texts = ["i lost my card", "what is the exchange rate", "hello"]

    pred, conf = predict_with_confidence(model, texts)

    np.testing.assert_array_equal(pred, model.predict(texts))
    assert conf.shape == (3,)
    if hasattr(model, "predict_proba"):
        assert np.all((conf > 0) & (conf <= 1))


def test_cli_choices_match_registered_baselines() -> None:
    assert tuple(BASELINES) == BASELINE_NAMES
