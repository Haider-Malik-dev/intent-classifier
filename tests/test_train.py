import json
from pathlib import Path

from transformers import AutoTokenizer

from intentclf.config import TrainConfig
from intentclf.data import Split, load_label_map, train_val_split
from intentclf.predict import IntentPredictor
from intentclf.train import fine_tune
from tests.helpers import LABELS


def test_fine_tune_saves_a_loadable_model(
    tiny_model_dir: Path, synthetic_split: Split, tmp_path: Path
) -> None:
    output_dir = tmp_path / "run"
    config = TrainConfig(
        model_name=str(tiny_model_dir),
        max_length=16,
        learning_rate=1e-3,
        epochs=2,
        batch_size=16,
        output_dir=str(output_dir),
    )
    train, val = train_val_split(synthetic_split, config.val_fraction, config.seed)
    summary = fine_tune(config, train, val, LABELS)

    assert summary["train_examples"] == len(train)
    assert 0.0 <= summary["val_macro_f1"] <= 1.0
    assert not (output_dir / "checkpoints").exists()
    assert load_label_map(output_dir) == LABELS
    assert AutoTokenizer.from_pretrained(output_dir).model_max_length == 16

    saved = json.loads((output_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert saved["config"]["max_length"] == 16

    [scores] = IntentPredictor(output_dir).predict(["my card was stolen"], top_k=1)
    assert scores[0].intent in LABELS
