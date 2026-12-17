from intentclf.baseline import build_baseline, fit_baseline
from intentclf.data import Split, train_val_split
from intentclf.metrics import classification_metrics


def test_baseline_learns_separable_toy_data(synthetic_split: Split) -> None:
    train, val = train_val_split(synthetic_split, val_fraction=0.3, seed=0)
    model, val_scores = fit_baseline(train, val, alpha_grid=(1.0, 0.1))

    assert set(val_scores) == {1.0, 0.1}
    assert model.named_steps["logisticregression"].alpha in val_scores
    metrics = classification_metrics(val.labels, model.predict(val.texts))
    assert metrics["accuracy"] > 0.9


def test_baseline_handles_unseen_words(synthetic_split: Split) -> None:
    model = build_baseline().fit(synthetic_split.texts, synthetic_split.labels)
    probs = model.predict_proba(["completely unrelated words", ""])
    assert probs.shape == (2, 3)
