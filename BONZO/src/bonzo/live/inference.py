"""Random Forest inference wrapper for the locked four-class model.

The wrapper loads the exact existing model bundle (never a substitute), verifies
its feature manifest and class mapping during startup, and turns a causal
feature row into the predicted structural class plus its class probabilities.
The RF output is a structural-state interpretation, not an order instruction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from bonzo.structural.config import STRUCTURAL_CLASSES
from bonzo.structural.model import StructuralLegModel

from .config import ModelPaths
from .logging_utils import BonzoLogger


class ModelCompatibilityError(RuntimeError):
    """Raised when the loaded model does not match its declared metadata."""


@dataclass(frozen=True)
class Prediction:
    timestamp: pd.Timestamp
    predicted_class: str
    probabilities: dict[str, float]
    confidence: float

    def direction_hint(self) -> str:
        """Documentation-only hint; the mapping is applied in ``strategy``."""

        mapping = {
            "HL_TO_HH": "BUY",
            "HH_TO_HL": "SELL",
            "LH_TO_LL": "SELL",
            "LL_TO_LH": "BUY",
        }
        return mapping[self.predicted_class]


class ModelRunner:
    """Load and run the locked structural-leg Random Forest."""

    def __init__(self, model: StructuralLegModel, logger: BonzoLogger | None = None) -> None:
        self._model = model
        self._logger = logger

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(self._model.feature_names)

    def predict_row(self, row: pd.Series) -> Prediction:
        """Return the class and probabilities for one causal feature row."""

        frame = pd.DataFrame([row.to_numpy(dtype=np.float64)], columns=list(self._model.feature_names))
        result = self._model.predict_proba(frame)
        predicted = str(result["predicted_class"].iloc[0])
        probabilities = {
            name: float(result[name].iloc[0]) for name in STRUCTURAL_CLASSES
        }
        total = sum(probabilities.values())
        if abs(total - 1.0) > 1e-6:
            raise ModelCompatibilityError(f"model probabilities do not sum to one: {total}")
        return Prediction(
            timestamp=pd.Timestamp(row.name) if row.name is not None else pd.Timestamp.utcnow(),
            predicted_class=predicted,
            probabilities=probabilities,
            confidence=float(probabilities[predicted]),
        )

    # -- loading / validation -------------------------------------------- #
    @classmethod
    def load(cls, paths: ModelPaths, logger: BonzoLogger | None = None) -> "ModelRunner":
        model = StructuralLegModel.load(paths.model)
        metadata = cls._read_json(paths.training_metadata)
        class_mapping = cls._read_json(paths.class_mapping)

        declared = [str(name) for name in metadata.get("feature_names", [])]
        if declared != list(model.feature_names):
            raise ModelCompatibilityError(
                "training metadata feature_names do not match the model bundle"
            )
        if int(metadata.get("feature_count", len(declared))) != len(model.feature_names):
            raise ModelCompatibilityError("feature_count does not match feature_names")
        if list(class_mapping.get("classes", [])) != list(STRUCTURAL_CLASSES):
            raise ModelCompatibilityError("class_mapping classes do not match the specification")
        if list(metadata.get("classes", [])) != list(STRUCTURAL_CLASSES):
            raise ModelCompatibilityError("metadata classes do not match the specification")

        if logger is not None:
            logger.info(
                "model_loaded",
                "structural-leg Random Forest loaded",
                model_path=str(paths.model),
                feature_count=len(model.feature_names),
                classes=list(STRUCTURAL_CLASSES),
            )
        return cls(model, logger)

    @staticmethod
    def _read_json(path: str | Path) -> Mapping[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))
