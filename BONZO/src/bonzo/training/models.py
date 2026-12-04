"""Binary model construction, training, inference and persistence.

RandomForestClassifier is the primary model.  Logistic regression is kept only
as a transparent baseline.  Both are wrapped in scikit-learn pipelines so every
learned preprocessing statistic is fitted on the training split only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ModelConfig, RandomForestParams
from .features import BUY, LABELS, SELL

MODEL_RANDOM_FOREST = "random_forest"
MODEL_LOGISTIC_REGRESSION = "logistic_regression"
MODEL_MAJORITY = "majority_baseline"


def _imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", keep_empty_features=True)


def build_preprocessing_pipeline() -> Pipeline:
    """Return the train-only imputer/scaler used by the logistic baseline."""

    return Pipeline(
        [
            ("imputer", _imputer()),
            ("scaler", StandardScaler()),
        ]
    )


def build_random_forest_pipeline(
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
    return Pipeline([("imputer", _imputer()), ("model", model)])


def build_logistic_regression_pipeline(
    config: ModelConfig | None = None,
) -> Pipeline:
    cfg = config or ModelConfig()
    params = cfg.logistic_regression
    model = LogisticRegression(
        C=float(params.C),
        max_iter=int(params.max_iter),
        solver=params.solver,
        class_weight=params.class_weight,
        tol=float(params.tol),
        random_state=int(cfg.random_state),
    )
    return Pipeline([("preprocess", build_preprocessing_pipeline()), ("model", model)])


def fit_model(pipeline: Pipeline, X_train, y_train) -> Pipeline:
    """Fit a pipeline on training data only, refusing non-binary targets."""

    observed = set(pd.Series(y_train).dropna().astype(str).unique())
    if observed != set(LABELS):
        raise ValueError(
            "training target must contain exactly BUY and SELL; "
            f"observed: {sorted(observed)}"
        )
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have equal length")
    pipeline.fit(X_train, y_train)
    return pipeline


def _class_order(pipeline: Pipeline) -> tuple[str, str]:
    classes = tuple(str(value) for value in pipeline.named_steps["model"].classes_)
    if set(classes) != set(LABELS):
        raise RuntimeError(
            "binary model must expose exactly the BUY and SELL classes; "
            f"got {classes}"
        )
    return classes  # type: ignore[return-value]


def predict_binary(
    pipeline: Pipeline,
    X,
    *,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Return BUY/SELL probabilities and the thresholded prediction."""

    if not (0 < float(threshold) < 1):
        raise ValueError("threshold must be in (0, 1)")
    probabilities = pipeline.predict_proba(X)
    classes = _class_order(pipeline)
    buy_column = classes.index(BUY)
    sell_column = classes.index(SELL)
    buy_probability = probabilities[:, buy_column]
    sell_probability = probabilities[:, sell_column]
    prediction = np.where(buy_probability >= float(threshold), BUY, SELL)
    return pd.DataFrame(
        {
            "buy_probability": buy_probability,
            "sell_probability": sell_probability,
            "prediction": prediction,
        },
        index=getattr(X, "index", None),
    )


class BonzoDirectionModel:
    """Loaded inference interface for one binary BONZO model."""

    def __init__(
        self,
        pipeline: Pipeline,
        feature_names: Sequence[str],
        metadata: Mapping[str, Any] | None = None,
        threshold: float = 0.5,
    ) -> None:
        self.pipeline = pipeline
        self.feature_names = tuple(str(name) for name in feature_names)
        self.metadata = dict(metadata or {})
        self.threshold = float(threshold)
        classes = set(str(value) for value in pipeline.named_steps["model"].classes_)
        if classes != set(LABELS):
            raise ValueError(
                "loaded model does not contain exactly the BUY and SELL classes"
            )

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
        result = predict_binary(
            self.pipeline, prepared, threshold=self.threshold
        )
        result.insert(0, "predicted_class", result.pop("prediction"))
        return result

    def predict(self, observations) -> np.ndarray:
        return self.predict_proba(observations)["predicted_class"].to_numpy()

    def to_bundle(self) -> dict[str, Any]:
        return {
            "pipeline": self.pipeline,
            "feature_names": list(self.feature_names),
            "metadata": self.metadata,
            "threshold": self.threshold,
            "format": "bonzo-direction-model-v1",
        }

    @classmethod
    def from_bundle(cls, bundle: Mapping[str, Any]) -> "BonzoDirectionModel":
        if bundle.get("format") != "bonzo-direction-model-v1":
            raise ValueError("unrecognised model bundle format")
        return cls(
            pipeline=bundle["pipeline"],
            feature_names=bundle["feature_names"],
            metadata=bundle.get("metadata", {}),
            threshold=float(bundle.get("threshold", 0.5)),
        )


def save_model(
    path: str | Path,
    pipeline: Pipeline,
    feature_names: Sequence[str],
    metadata: Mapping[str, Any] | None = None,
    threshold: float = 0.5,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bundle = BonzoDirectionModel(
        pipeline=pipeline,
        feature_names=feature_names,
        metadata=metadata,
        threshold=threshold,
    ).to_bundle()
    joblib.dump(bundle, target)
    return target


def load_model(path: str | Path) -> BonzoDirectionModel:
    bundle = joblib.load(Path(path))
    if not isinstance(bundle, Mapping):
        raise ValueError("model file does not contain a BONZO model bundle")
    return BonzoDirectionModel.from_bundle(bundle)


class MajorityBaseline:
    """Constant majority-class predictor used only for comparison."""

    def __init__(self, class_counts: Mapping[str, int]) -> None:
        if not class_counts or sum(class_counts.values()) == 0:
            raise ValueError("class_counts must not be empty")
        total = float(sum(class_counts.values()))
        self.probabilities = {
            name: float(class_counts.get(name, 0)) / total for name in LABELS
        }
        self.majority = max(LABELS, key=lambda name: self.probabilities[name])

    def predict_proba(self, X) -> np.ndarray:
        rows = len(X)
        return np.tile(
            np.array([self.probabilities[SELL], self.probabilities[BUY]]),
            (rows, 1),
        )

    def predict(self, X) -> np.ndarray:
        return np.full(len(X), self.majority, dtype=object)


def random_forest_importance(
    pipeline: Pipeline, feature_names: Sequence[str]
) -> pd.DataFrame:
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        raise TypeError("pipeline does not contain a fitted tree model")
    frame = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance": np.asarray(model.feature_importances_, dtype=np.float64),
        }
    )
    total = frame["importance"].sum()
    frame["normalised_importance"] = (
        frame["importance"] / total if total else 0.0
    )
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def permutation_importance_report(
    pipeline: Pipeline,
    X,
    y,
    feature_names: Sequence[str],
    *,
    sample_size: int = 5000,
    repeats: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    rows = len(X)
    if rows == 0:
        raise ValueError("permutation importance requires at least one row")
    if sample_size and rows > sample_size:
        rng = np.random.default_rng(random_state)
        positions = np.sort(rng.choice(rows, size=int(sample_size), replace=False))
        X_work = X.iloc[positions] if isinstance(X, pd.DataFrame) else X[positions]
        y_work = y.iloc[positions] if isinstance(y, pd.Series) else np.asarray(y)[positions]
    else:
        X_work, y_work = X, y
    result = permutation_importance(
        pipeline,
        X_work,
        y_work,
        scoring="roc_auc",
        n_repeats=int(repeats),
        random_state=int(random_state),
        n_jobs=1,
    )
    frame = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return frame.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def model_metadata(
    kind: str,
    config: ModelConfig,
    feature_names: Sequence[str],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model_kind": kind,
        "framework": "scikit-learn",
        "feature_count": len(feature_names),
        "feature_names": list(feature_names),
        "classes": sorted(LABELS),
        "positive_class": BUY,
        "decision_threshold": float(config.decision_threshold),
        "random_state": int(config.random_state),
        "random_forest": {
            "n_estimators": config.random_forest.n_estimators,
            "max_depth": config.random_forest.max_depth,
            "min_samples_split": config.random_forest.min_samples_split,
            "min_samples_leaf": config.random_forest.min_samples_leaf,
            "max_features": config.random_forest.max_features,
            "bootstrap": config.random_forest.bootstrap,
            "max_samples": config.random_forest.max_samples,
            "class_weight": config.random_forest.class_weight,
            "criterion": config.random_forest.criterion,
        },
        "logistic_regression": {
            "C": config.logistic_regression.C,
            "max_iter": config.logistic_regression.max_iter,
            "solver": config.logistic_regression.solver,
            "class_weight": config.logistic_regression.class_weight,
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
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return str(value)
