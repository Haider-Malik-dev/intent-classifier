from pathlib import Path

import pytest

from intentclf.config import TrainConfig, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def write_yaml(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_loads_values_and_keeps_defaults(tmp_path: Path) -> None:
    config = load_config(write_yaml(tmp_path, "model_name: some/model\nepochs: 5\n"))
    assert config.model_name == "some/model"
    assert config.epochs == 5
    assert config.max_length == TrainConfig().max_length
    assert config.subset_size is None


def test_yaml_scientific_notation_without_dot_becomes_float(tmp_path: Path) -> None:
    # YAML 1.1 parses 2e-5 as the string "2e-5".
    config = load_config(write_yaml(tmp_path, "learning_rate: 2e-5\n"))
    assert isinstance(config.learning_rate, float)
    assert config.learning_rate == pytest.approx(2e-5)


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="learning_rat"):
        load_config(write_yaml(tmp_path, "learning_rat: 0.1\n"))


@pytest.mark.parametrize("body", ["val_fraction: 1.5\n", "max_length: 2\n", "subset_size: 0\n"])
def test_invalid_values_are_rejected(tmp_path: Path, body: str) -> None:
    with pytest.raises(ValueError):
        load_config(write_yaml(tmp_path, body))


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    assert load_config(write_yaml(tmp_path, "")) == TrainConfig()


@pytest.mark.parametrize("name", ["distilbert.yaml", "smoke.yaml", "bert-tiny.yaml"])
def test_shipped_configs_load(name: str) -> None:
    config = load_config(CONFIG_DIR / name)
    assert config.output_dir.startswith("models/")
