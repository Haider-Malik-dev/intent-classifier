from pathlib import Path

import pytest

from intentclf.cli import main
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


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("epochs: many\n", "epochs must be a whole number"),
        ("val_fraction: ten\n", "val_fraction must be a number"),
        ("epochs: [\n", "not valid YAML"),
        ("- epochs\n", "must contain a YAML mapping"),
        ("1: 2\n", "Unknown keys"),
        (None, "cannot read the config"),
    ],
)
def test_a_bad_config_ends_the_command_with_one_line(
    tmp_path: Path, body: str | None, reason: str
) -> None:
    path = tmp_path / "config.yaml" if body is None else write_yaml(tmp_path, body)
    with pytest.raises(SystemExit, match=reason) as stopped:
        main(["baseline", "--config", str(path)])
    message = str(stopped.value)
    assert message.startswith("intentclf baseline: ")
    assert str(path) in message
    assert "\n" not in message


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    assert load_config(write_yaml(tmp_path, "")) == TrainConfig()


@pytest.mark.parametrize("name", ["distilbert.yaml", "smoke.yaml", "bert-tiny.yaml"])
def test_shipped_configs_load(name: str) -> None:
    config = load_config(CONFIG_DIR / name)
    assert config.output_dir.startswith("models/")
