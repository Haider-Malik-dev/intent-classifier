from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_MODEL_DIR = "models/distilbert-banking77"


class ModelNotFoundError(FileNotFoundError):
    """There is no model folder at the given path."""


@dataclass
class TrainConfig:
    model_name: str = "distilbert-base-uncased"
    max_length: int = 64
    learning_rate: float = 5e-5
    epochs: int = 3
    batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 2
    val_fraction: float = 0.1
    seed: int = 42
    output_dir: str = DEFAULT_MODEL_DIR
    # Train on a stratified sample of this many examples (smoke runs). None = full train set.
    subset_size: int | None = None

    def __post_init__(self) -> None:
        # PyYAML implements YAML 1.1, where "2e-5" (no decimal point) is a string, not a float.
        self.learning_rate = float(self.learning_rate)
        self.weight_decay = float(self.weight_decay)
        self.warmup_ratio = float(self.warmup_ratio)
        self.val_fraction = float(self.val_fraction)

        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in (0, 1), got {self.val_fraction}")
        if self.max_length < 8:
            raise ValueError(f"max_length is too small: {self.max_length}")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.subset_size is not None and self.subset_size < 1:
            raise ValueError(f"subset_size must be positive, got {self.subset_size}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def confidence_threshold(value: str | float) -> float:
    """A score between 0 and 1, as listed in the rejection table of report.md."""
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"the confidence threshold must be between 0 and 1, got {value}")
    return threshold


def require_model_dir(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_dir():
        raise ModelNotFoundError(f"no model folder at {path}; train a model or check --model-dir")
    return path


def load_config(path: str | Path) -> TrainConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")

    # Fail loudly on typos like "learning_rat" instead of silently using the default.
    known = {f.name for f in fields(TrainConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown keys in {path}: {unknown}")
    return TrainConfig(**raw)
