import json
from pathlib import Path

from intentclf.config import TrainConfig
from intentclf.data import Banking77, Split, train_val_split
from intentclf.evaluate import validation_split_for
from tests.helpers import LABELS


def test_validation_split_is_rebuilt_from_the_train_summary(
    tmp_path: Path, synthetic_split: Split
) -> None:
    config = TrainConfig(val_fraction=0.2, seed=3)
    summary = {"config": config.to_dict()}
    (tmp_path / "train_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    data = Banking77(train=synthetic_split, test=synthetic_split, label_names=LABELS)

    val = validation_split_for(tmp_path, data)

    _, expected = train_val_split(synthetic_split, 0.2, 3)
    assert val is not None
    assert val.texts == expected.texts


def test_no_train_summary_means_no_validation_split(tmp_path: Path, synthetic_split: Split) -> None:
    data = Banking77(train=synthetic_split, test=synthetic_split, label_names=LABELS)
    assert validation_split_for(tmp_path, data) is None
