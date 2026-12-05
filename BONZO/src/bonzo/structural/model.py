"""Four-class Random Forest and deterministic mapping baseline.

The model consumes only the causal feature matrix.  The deterministic baseline
maps the latest *confirmed* raw pivot class to its expected destination:

    HL -> HH, HH -> HL, LH -> LL, LL -> LH

It is deliberately naive: the eventually accepted structural sequence may skip
intervening raw pivots, so the baseline is allowed to lose to the model.  Both
are evaluated on exactly the same candles.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from bonzo.training.config import RandomForestParams

from .config import LABEL_BY_ORIGIN, STRUCTURAL_CLASSES

MODEL_FORMAT = "bonzo-structural-leg-model-v1"

_CODE_TO_ORIGIN = {
    2.0: "HH",
    1.0: "HL",
    -1.0: "LH",
    -2.0: "LL",
}


def build_structural_random_forest(
    params: RandomForestParams | None = None,
    *,
    random_state: int = 42,
) -> Pipeline:
    cfg = params or RandomForestParams()
    model = RandomForestClassifier(
        n_estimators=int(cfg.n_estimators),
        max_depth=cfg.max_depth,
        min_samples_split=int(cfg.min_samples_split),
        min_samples_leaf=int(cfg.min_samples_leaf),
        max_features=cfg.max_features,
        bootstrap=bool(cfg.bootstrap),
        max_samples=cfg.max_samples,
        class_weight=cfg.class_weight,
        n_jobs=int(cfg.n_jobs),
        criterion=cfg.criterion,
        random_state=int(random_state),
    )
    return Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("model", model)])


def fit_structural_model(pipeline: Pipeline, X_train, y_train) -> Pipeline:
    observed = set(pd.Series(y_train).dropna().astype(str).unique())
    expected = set(STRUCTURAL_CLASSES)
    if observed != expected:
        raise ValueError(
            "structural training target must contain exactly the four structural "
            f"classes; observed: {sorted(observed)}"
        )
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have equal length")
    pipeline.fit(X_train, y_train)
    return pipeline


def _model_classes(pipeline: Pipeline) -> tuple[str, ...]:
    classes = tuple(str(value) for value in pipeline.named_steps["model"].classes_)
    if set(classes) != set(STRUCTURAL_CLASSES):
        raise RuntimeError(
            "fitted model does not expose exactly the four structural classes: "
            + ", ".join(classes)
        )
    return classes


def predict_proba_aligned(pipeline: Pipeline, X) -> np.ndarray:
    """Return probabilities in ``STRUCTURAL_CLASSES`` order."""

    raw = np.asarray(pipeline.predict_proba(X), dtype=np.float64)
    classes = _model_classes(pipeline)
    lookup = {name: index for index, name in enumerate(classes)}
    matrix = raw[:, [lookup[name] for name in STRUCTURAL_CLASSES]]
    if not np.isfinite(matrix).all():
        raise RuntimeError("model produced non-finite probabilities")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6):
        raise RuntimeError("model probabilities do not sum to one")
    return matrix


def predict_labels(proba: np.ndarray) -> np.ndarray:
    matrix = np.asarray(proba, dtype=np.float64)
    return np.asarray(STRUCTURAL_CLASSES, dtype=object)[matrix.argmax(axis=1)]


def rule_baseline(origin_class_code) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(prediction, available)`` from causal last-pivot class codes."""

    codes = np.asarray(origin_class_code, dtype=np.float64)
    prediction = np.full(codes.shape, "", dtype=object)
    available = np.zeros(codes.shape, dtype=bool)
    for code, origin in _CODE_TO_ORIGIN.items():
        mask = np.isfinite(codes) & (codes == code)
        prediction[mask] = LABEL_BY_ORIGIN[origin]
        available |= mask
    return prediction, available


def random_forest_importance(
    pipeline: Pipeline, feature_names: Sequence[str]
) -> pd.DataFrame:
    model = pipeline.named_steps["model"]
    values = np.asarray(model.feature_importances_, dtype=np.float64)
    frame = pd.DataFrame({"feature": list(feature_names), "importance": values})
    total = float(frame["importance"].sum())
    frame["normalised_importance"] = (
        frame["importance"] / total if total else 0.0
    )
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def save_structural_model(
    path: str | Path,
    pipeline: Pipeline,
    feature_names: Sequence[str],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "format": MODEL_FORMAT,
        "pipeline": pipeline,
        "feature_names": [str(name) for name in feature_names],
        "classes": list(STRUCTURAL_CLASSES),
        "metadata": dict(metadata or {}),
    }
    joblib.dump(bundle, target)
    return target


class StructuralLegModel:
    """Loaded inference wrapper that enforces feature and class integrity."""

    def __init__(
        self,
        pipeline: Pipeline,
        feature_names: Sequence[str],
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.feature_names = tuple(str(name) for name in feature_names)
        self.metadata = dict(metadata or {})
        _model_classes(pipeline)

    def _prepare(self, observations) -> pd.DataFrame:
        if isinstance(observations, pd.DataFrame):
            missing = [name for name in self.feature_names if name not in observations]
            if missing:
                raise ValueError(
                    "inference input is missing feature(s): " + ", ".join(missing)
                )
            extra = [name for name in observations.columns if name not in self.feature_names]
            if extra:
                raise ValueError(
                    "inference input contains unexpected feature(s): "
                    + ", ".join(extra)
                )
            return observations.loc[:, list(self.feature_names)]
        array = np.asarray(observations, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} features, got {array.shape[1]}"
            )
        return pd.DataFrame(array, columns=list(self.feature_names))

    def predict_proba(self, observations) -> pd.DataFrame:
        prepared = self._prepare(observations)
        matrix = predict_proba_aligned(self.pipeline, prepared)
        frame = pd.DataFrame(matrix, columns=list(STRUCTURAL_CLASSES), index=getattr(observations, "index", None))
        frame.insert(0, "predicted_class", predict_labels(matrix))
        return frame

    def predict(self, observations) -> np.ndarray:
        return self.predict_proba(observations)["predicted_class"].to_numpy()

    @classmethod
    def load(cls, path: str | Path) -> "StructuralLegModel":
        bundle = joblib.load(Path(path))
        if not isinstance(bundle, Mapping) or bundle.get("format") != MODEL_FORMAT:
            raise ValueError("model file is not a structural-leg model bundle")
        if list(bundle.get("classes", [])) != list(STRUCTURAL_CLASSES):
            raise ValueError("model bundle class mapping does not match the specification")
        return cls(
            pipeline=bundle["pipeline"],
            feature_names=bundle["feature_names"],
            metadata=bundle.get("metadata", {}),
        )


def model_metadata(
    *,
    config,
    feature_names: Sequence[str],
    train_rows: int,
    train_class_counts: Mapping[str, int],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    params = config.model.random_forest
    payload: dict[str, Any] = {
        "model_kind": "random_forest_multiclass",
        "framework": "scikit-learn",
        "objective": "four-class structural-leg expected destination",
        "classes": list(STRUCTURAL_CLASSES),
        "class_mapping": dict(LABEL_BY_ORIGIN),
        "feature_count": len(feature_names),
        "feature_names": list(feature_names),
        "train_rows": int(train_rows),
        "train_class_counts": {
            name: int(train_class_counts.get(name, 0)) for name in STRUCTURAL_CLASSES
        },
        "random_state": int(config.model.random_state),
        "random_forest": {
            "n_estimators": params.n_estimators,
            "max_depth": params.max_depth,
            "min_samples_split": params.min_samples_split,
            "min_samples_leaf": params.min_samples_leaf,
            "max_features": params.max_features,
            "bootstrap": params.bootstrap,
            "max_samples": params.max_samples,
            "class_weight": params.class_weight,
            "criterion": params.criterion,
            "n_jobs": params.n_jobs,
        },
    }
    if extra:
        payload.update(extra)
    return payload


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return target


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)
