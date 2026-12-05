"""Random Forest integration tests: loading, mapping, probabilities, safety."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from bonzo.live.config import ModelPaths
from bonzo.live.features import LiveFeatureEngine
from bonzo.live.inference import ModelCompatibilityError, ModelRunner
from bonzo.live.structure import compute_raw_pivots
from bonzo.structural.config import STRUCTURAL_CLASSES

from helpers import close_frame

_MODEL_FILES = (
    "random_forest.joblib",
    "feature_manifest.json",
    "class_mapping.json",
    "training_metadata.json",
)


def _random_walk_frame(n: int = 1200, seed: int = 11):
    rng = np.random.default_rng(seed)
    return close_frame(2000.0 + np.cumsum(rng.normal(0.0, 0.5, n)))


def _feature_row(model_paths, feature_config, feature_names):
    frame = _random_walk_frame()
    engine = LiveFeatureEngine(feature_config, feature_names)
    row = engine.latest(frame, compute_raw_pivots(frame))
    return engine.validate_row(row)


def _copy_experiment(model_paths, tmp_path) -> Path:
    experiment = tmp_path / "experiment"
    (experiment / "models").mkdir(parents=True)
    source = Path(model_paths.model).parent
    for name in _MODEL_FILES:
        shutil.copy(source / name, experiment / "models" / name)
    shutil.copy(model_paths.training_config, experiment / "training_config.json")
    return experiment


def test_model_loads_exact_feature_manifest(model_paths, feature_names):
    runner = ModelRunner.load(model_paths)
    assert list(runner.feature_names) == list(feature_names)
    assert len(runner.feature_names) == 72


def test_class_mapping_is_the_four_structural_classes(model_paths):
    mapping = json.loads(Path(model_paths.class_mapping).read_text(encoding="utf-8"))
    assert tuple(mapping["classes"]) == STRUCTURAL_CLASSES


def test_prediction_has_valid_classes_and_probabilities(model_paths, feature_config, feature_names):
    runner = ModelRunner.load(model_paths)
    prediction = runner.predict_row(_feature_row(model_paths, feature_config, feature_names))

    assert prediction.predicted_class in STRUCTURAL_CLASSES
    assert set(prediction.probabilities) == set(STRUCTURAL_CLASSES)
    assert all(0.0 <= value <= 1.0 for value in prediction.probabilities.values())
    assert pytest.approx(sum(prediction.probabilities.values()), abs=1e-9) == 1.0
    assert prediction.confidence == pytest.approx(prediction.probabilities[prediction.predicted_class])


def test_direction_hint_matches_specification(model_paths, feature_config, feature_names):
    runner = ModelRunner.load(model_paths)
    mapping = {
        "HL_TO_HH": "BUY",
        "HH_TO_HL": "SELL",
        "LH_TO_LL": "SELL",
        "LL_TO_LH": "BUY",
    }
    prediction = runner.predict_row(_feature_row(model_paths, feature_config, feature_names))
    # the hint is a documentation helper and must never be used for execution
    assert mapping[prediction.predicted_class] == prediction.direction_hint()


def test_invalid_feature_row_prevents_inference(model_paths, feature_config, feature_names):
    runner = ModelRunner.load(model_paths)
    row = _feature_row(model_paths, feature_config, feature_names)
    short = row.iloc[:-1]
    short.name = row.name
    with pytest.raises((ValueError, AssertionError)):
        runner.predict_row(short)


def test_tampered_metadata_is_rejected(model_paths, tmp_path):
    experiment = _copy_experiment(model_paths, tmp_path)
    metadata_path = experiment / "models" / "training_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["feature_names"] = metadata["feature_names"][:-1] + ["__not_a_real_feature__"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    paths = ModelPaths.from_experiment_dir(experiment)
    with pytest.raises(ModelCompatibilityError):
        ModelRunner.load(paths)


def test_tampered_class_mapping_is_rejected(model_paths, tmp_path):
    experiment = _copy_experiment(model_paths, tmp_path)
    mapping_path = experiment / "models" / "class_mapping.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping["classes"] = ["HL_TO_HH", "HH_TO_HL", "LH_TO_LL", "NOT_A_CLASS"]
    mapping_path.write_text(json.dumps(mapping), encoding="utf-8")

    paths = ModelPaths.from_experiment_dir(experiment)
    with pytest.raises(ModelCompatibilityError):
        ModelRunner.load(paths)
