"""Live feature engineering that reproduces the training-time pipeline.

The live engine does **not** re-implement any feature formula.  Instead it:

1. enriches the raw OHLCV window with the causal ATR structural series
   (``atr_14``, ``atr_trend``, ``atr_swing_type``, ``atr_swing_class``,
   ``atr_swing_price``) using the repository's own ATR swing engine, whose
   labels are published on the confirmation bar (never the extreme bar); and
2. calls the existing :func:`bonzo.structural.features.build_structural_features`
   on that enriched window.

The resulting 72-column matrix is byte-for-byte the training-time schema.  A
hard guard rejects inference whenever the produced feature order differs from
the model manifest.
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from bonzo.market_structure.structure_classifier import CLASS_NAMES, SWING_NAMES
from bonzo.market_structure.swing_detection import detect_swings_numpy, prepare_arrays
from bonzo.market_structure.trend_detection import trend_name
from bonzo.structural.features import build_structural_features
from bonzo.training.config import FeatureConfig

from .logging_utils import BonzoLogger

#: ATR swing engine parameters used to build the training artefact.
ATR_PERIOD = 14
ATR_MULTIPLIER = 1.5


class FeatureSchemaError(RuntimeError):
    """Raised when the live feature matrix does not match the model manifest."""


def load_feature_config(training_config_path: str | Path) -> FeatureConfig:
    """Load the ``features`` block of a training configuration."""

    raw = json.loads(Path(training_config_path).read_text(encoding="utf-8"))
    block = raw.get("features", {})
    allowed = {item.name for item in fields(FeatureConfig)}
    unknown = set(block) - allowed
    if unknown:
        raise ValueError("unknown FeatureConfig field(s): " + ", ".join(sorted(unknown)))
    return FeatureConfig(**dict(block))


def enrich_market_structure(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the causal ATR structural columns required by the feature builder."""

    required = {"timestamp", "open", "high", "low", "close"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("OHLCV frame is missing column(s): " + ", ".join(missing))

    high, low, close, ts_ms = prepare_arrays(frame)
    result = detect_swings_numpy(high, low, close, ts_ms, ATR_PERIOD, ATR_MULTIPLIER)

    swing_type = np.array(
        [SWING_NAMES[int(value)] for value in result.swing_type], dtype=object
    )
    swing_class = np.array(
        [CLASS_NAMES[int(value)] for value in result.swing_class], dtype=object
    )
    trend = np.array([trend_name(int(value)) for value in result.trend], dtype=object)

    out = frame.copy()
    out["atr_14"] = np.asarray(result.atr, dtype=np.float64)
    out["atr_swing_type"] = swing_type
    out["atr_swing_class"] = swing_class
    out["atr_swing_price"] = np.asarray(result.swing_price, dtype=np.float64)
    out["atr_trend"] = trend
    return out


class LiveFeatureEngine:
    """Produce the exact model feature matrix for a candle window."""

    def __init__(
        self,
        feature_config: FeatureConfig,
        expected_features: Sequence[str],
        logger: BonzoLogger | None = None,
    ) -> None:
        self._config = feature_config
        self._expected = tuple(str(name) for name in expected_features)
        self._logger = logger

    @property
    def expected_features(self) -> tuple[str, ...]:
        return self._expected

    def build(self, frame: pd.DataFrame, raw_pivots: pd.DataFrame) -> pd.DataFrame:
        """Return the causal feature matrix for the whole window."""

        enriched = enrich_market_structure(frame)
        features, manifest = build_structural_features(enriched, raw_pivots, self._config)
        produced = tuple(item["name"] for item in manifest)
        if produced != self._expected:
            missing = [name for name in self._expected if name not in produced]
            extra = [name for name in produced if name not in self._expected]
            raise FeatureSchemaError(
                "live feature schema does not match the model manifest; "
                f"missing={missing} extra={extra} order_match={produced == self._expected}"
            )
        return features

    def latest(self, frame: pd.DataFrame, raw_pivots: pd.DataFrame) -> pd.Series:
        """Return the feature row for the most recent completed candle."""

        features = self.build(frame, raw_pivots)
        if features.empty:
            raise FeatureSchemaError("feature matrix is empty")
        row = features.iloc[-1]
        row.name = pd.Timestamp(frame["timestamp"].iloc[-1])
        return row

    def validate_row(self, row: pd.Series) -> pd.Series:
        """Reject rows that cannot be sent to the model."""

        if list(row.index) != list(self._expected):
            raise FeatureSchemaError("feature row order does not match the model manifest")
        values = row.to_numpy(dtype=np.float64)
        if not np.isfinite(values).any():
            raise FeatureSchemaError("feature row is entirely non-finite")
        return row
