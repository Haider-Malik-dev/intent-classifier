from pathlib import Path

import pytest

from intentclf.data import Split
from tests.helpers import build_tiny_model, make_split


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_model(tmp_path_factory.mktemp("tiny-model"))


@pytest.fixture
def synthetic_split() -> Split:
    return make_split()
