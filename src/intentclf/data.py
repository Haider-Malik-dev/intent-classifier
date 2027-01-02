from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from sklearn.model_selection import train_test_split

from intentclf.config import DatasetError

# The Hugging Face libraries are slow to import and a saved TF-IDF model needs neither.
if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import PreTrainedTokenizerBase

DATASET_ID = "PolyAI/banking77"
# Pinned commit (parquet files, no loading script) so reported numbers stay reproducible
# if the Hub repo changes again.
DATASET_REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
LABELS_FILE = "labels.json"


@dataclass
class Split:
    texts: list[str]
    labels: list[int]

    def __len__(self) -> int:
        return len(self.texts)


@dataclass
class Banking77:
    train: Split
    test: Split
    label_names: list[str]


def load_banking77() -> Banking77:
    from datasets import load_dataset

    try:
        raw = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    # No network, a Hub that does not answer, and a cache that was asked for and is empty.
    except (OSError, ValueError) as error:
        reason = " ".join(str(error).split())
        raise DatasetError(
            f"cannot load {DATASET_ID}: {reason}. The first run needs a network connection"
        ) from error
    label_names = list(raw["train"].features["label"].names)
    return Banking77(
        train=Split(list(raw["train"]["text"]), list(raw["train"]["label"])),
        test=Split(list(raw["test"]["text"]), list(raw["test"]["label"])),
        label_names=label_names,
    )


def stratified_split(split: Split, holdout: float | int, seed: int) -> tuple[Split, Split]:
    """Split into (rest, holdout) keeping class proportions; holdout is a fraction or a count."""
    x_rest, x_hold, y_rest, y_hold = train_test_split(
        split.texts, split.labels, test_size=holdout, stratify=split.labels, random_state=seed
    )
    return Split(list(x_rest), list(y_rest)), Split(list(x_hold), list(y_hold))


def train_val_split(
    train: Split, val_fraction: float, seed: int, subset_size: int | None = None
) -> tuple[Split, Split]:
    # BANKING77 has no official validation set, so carve one out of train. The test set
    # is only touched by `evaluate`, never for early stopping or model selection.
    if subset_size is not None and subset_size < len(train):
        _, train = stratified_split(train, holdout=subset_size, seed=seed)
    return stratified_split(train, holdout=val_fraction, seed=seed)


def repeated_texts(train: Split, held_out: Split) -> int:
    """How many held-out messages are also in the training split, ignoring case and spacing.

    A model can remember those, so a score on them says less about new messages.
    """
    seen = {" ".join(text.lower().split()) for text in train.texts}
    return sum(" ".join(text.lower().split()) in seen for text in held_out.texts)


def label_maps(label_names: list[str]) -> tuple[dict[int, str], dict[str, int]]:
    if len(set(label_names)) != len(label_names):
        raise ValueError("label names must be unique")
    id2label = dict(enumerate(label_names))
    label2id = {name: i for i, name in id2label.items()}
    return id2label, label2id


def save_label_map(label_names: list[str], directory: str | Path) -> Path:
    path = Path(directory) / LABELS_FILE
    path.write_text(json.dumps(label_names, indent=2), encoding="utf-8")
    return path


def load_label_map(directory: str | Path) -> list[str]:
    path = Path(directory) / LABELS_FILE
    names = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{path} should be a JSON list of label names")
    return names


def tokenize_split(split: Split, tokenizer: PreTrainedTokenizerBase, max_length: int) -> Dataset:
    from datasets import Dataset

    # No padding here: DataCollatorWithPadding pads each batch to its own longest
    # example, which matters on CPU because most queries are far shorter than max_length.
    ds = Dataset.from_dict({"text": split.texts, "label": split.labels})
    return ds.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )
