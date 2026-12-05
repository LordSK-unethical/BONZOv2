"""Shared fixtures for the BONZO Level 1 live test-suite."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest

# Make the sibling helper modules importable regardless of pytest import mode.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from bonzo.live.config import ModelPaths  # noqa: E402
from bonzo.live.features import load_feature_config  # noqa: E402
from bonzo.live.logging_utils import BonzoLogger  # noqa: E402

BONZO_ROOT = _HERE.parents[1]
EXPERIMENT_DIR = (
    BONZO_ROOT
    / "training"
    / "experiments"
    / "bonzo_structural_leg_prediction_20261204T211843Z_42"
)


@pytest.fixture(scope="session")
def bonzo_root() -> Path:
    return BONZO_ROOT


@pytest.fixture(scope="session")
def experiment_dir() -> Path:
    return EXPERIMENT_DIR


@pytest.fixture(scope="session")
def model_paths() -> ModelPaths:
    return ModelPaths.from_experiment_dir(EXPERIMENT_DIR)


@pytest.fixture(scope="session")
def feature_names(model_paths: ModelPaths) -> list[str]:
    metadata = json.loads(Path(model_paths.training_metadata).read_text(encoding="utf-8"))
    return [str(name) for name in metadata["feature_names"]]


@pytest.fixture(scope="session")
def feature_config(model_paths: ModelPaths):
    return load_feature_config(model_paths.training_config)


@pytest.fixture
def test_logger() -> BonzoLogger:
    logger = logging.getLogger("bonzo.test")
    logger.handlers = [logging.NullHandler()]
    logger.propagate = False
    logger.setLevel(logging.CRITICAL)
    return BonzoLogger(logger)
