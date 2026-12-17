from collections import Counter
from pathlib import Path

import pytest
from transformers import AutoTokenizer, DataCollatorWithPadding

from intentclf.data import (
    Split,
    label_maps,
    load_banking77,
    load_label_map,
    save_label_map,
    stratified_split,
    tokenize_split,
    train_val_split,
)
from tests.helpers import LABELS


def test_label_maps_are_inverse() -> None:
    id2label, label2id = label_maps(LABELS)
    assert id2label[0] == LABELS[0]
    assert all(label2id[name] == i for i, name in id2label.items())


def test_label_maps_reject_duplicates() -> None:
    with pytest.raises(ValueError):
        label_maps(["a", "b", "a"])


def test_label_map_round_trip(tmp_path: Path) -> None:
    save_label_map(LABELS, tmp_path)
    assert load_label_map(tmp_path) == LABELS


def test_label_map_rejects_wrong_shape(tmp_path: Path) -> None:
    (tmp_path / "labels.json").write_text('{"0": "a"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_label_map(tmp_path)


def test_train_val_split_is_stratified_and_deterministic(synthetic_split: Split) -> None:
    train, val = train_val_split(synthetic_split, val_fraction=0.2, seed=0)
    again_train, again_val = train_val_split(synthetic_split, val_fraction=0.2, seed=0)

    assert len(train) + len(val) == len(synthetic_split)
    assert val.texts == again_val.texts and train.texts == again_train.texts
    assert set(train.texts).isdisjoint(val.texts)
    # 21 examples per class, 20% held out -> 4 or 5 of each class in val.
    assert all(count in (4, 5) for count in Counter(val.labels).values())


def test_subset_keeps_every_class(synthetic_split: Split) -> None:
    train, val = train_val_split(synthetic_split, val_fraction=0.25, seed=1, subset_size=36)
    assert len(train) + len(val) == 36
    assert set(train.labels) == set(range(len(LABELS)))


def test_stratified_split_accepts_a_count(synthetic_split: Split) -> None:
    rest, held = stratified_split(synthetic_split, holdout=9, seed=0)
    assert len(held) == 9
    assert Counter(held.labels) == {0: 3, 1: 3, 2: 3}
    assert len(rest) == len(synthetic_split) - 9


def test_tokenize_truncates_and_collator_pads(tiny_model_dir: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_dir)
    split = Split(["hi", "please help my card was stolen hello hello hello hello"], [0, 2])
    ds = tokenize_split(split, tokenizer, max_length=8)

    assert ds.column_names == ["label", "input_ids", "token_type_ids", "attention_mask"]
    lengths = [len(ids) for ids in ds["input_ids"]]
    assert lengths[0] == 3  # [CLS] hi [SEP]
    assert lengths[1] == 8  # truncated

    batch = DataCollatorWithPadding(tokenizer)([ds[0], ds[1]])
    assert batch["input_ids"].shape == (2, 8)
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
    assert batch["labels"].tolist() == [0, 2]


@pytest.mark.network
def test_banking77_loads_from_hub() -> None:
    data = load_banking77()
    assert len(data.label_names) == 77
    assert (len(data.train), len(data.test)) == (10003, 3080)
    assert max(data.train.labels) == 76
