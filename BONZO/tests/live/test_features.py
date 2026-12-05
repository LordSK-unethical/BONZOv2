"""Feature-engineering tests: schema, ordering, causality and training parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from bonzo.live.features import (
    FeatureSchemaError,
    LiveFeatureEngine,
    enrich_market_structure,
)
from bonzo.live.structure import compute_raw_pivots

from helpers import close_frame

MARKET_STRUCTURE = "data/processed/market_structure/xauusd_m5_market_structure.parquet"


def _random_walk_frame(n: int = 1200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    closes = 2000.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    return close_frame(closes)


def _engine(feature_config, feature_names, logger=None) -> LiveFeatureEngine:
    return LiveFeatureEngine(feature_config, feature_names, logger)


def test_enrich_adds_causal_atr_columns():
    frame = _random_walk_frame(400)
    enriched = enrich_market_structure(frame)
    for column in ("atr_14", "atr_swing_type", "atr_swing_class", "atr_swing_price", "atr_trend"):
        assert column in enriched.columns
    assert np.isfinite(enriched["atr_14"].iloc[-1])


def test_feature_schema_matches_manifest_exactly(feature_config, feature_names):
    frame = _random_walk_frame()
    engine = _engine(feature_config, feature_names)
    built = engine.build(frame, compute_raw_pivots(frame))
    assert built.shape[1] == 72
    assert list(built.columns) == list(feature_names)


def test_schema_mismatch_is_rejected(feature_config, feature_names):
    frame = _random_walk_frame(400)
    engine = _engine(feature_config, ["return_1", "log_return_1"])
    with pytest.raises(FeatureSchemaError):
        engine.build(frame, compute_raw_pivots(frame))


def test_validate_row_rejects_reordered_index(feature_config, feature_names):
    frame = _random_walk_frame()
    engine = _engine(feature_config, feature_names)
    row = engine.latest(frame, compute_raw_pivots(frame))
    engine.validate_row(row)  # correct order passes
    with pytest.raises(FeatureSchemaError):
        engine.validate_row(row.iloc[::-1])


def test_validate_row_rejects_all_nan_row(feature_config, feature_names):
    engine = _engine(feature_config, feature_names)
    row = pd.Series([np.nan] * len(feature_names), index=list(feature_names))
    with pytest.raises(FeatureSchemaError):
        engine.validate_row(row)


def test_no_future_information_changes_a_past_row(feature_config, feature_names):
    """Mutating candles after index k must not change row k's features."""

    frame = _random_walk_frame(600)
    engine = _engine(feature_config, feature_names)
    baseline = engine.build(frame, compute_raw_pivots(frame))
    k = 400

    mutated = frame.copy()
    mutated.loc[k + 1 :, "close"] = mutated.loc[k + 1 :, "close"] + 50.0
    rebuilt = engine.build(mutated, compute_raw_pivots(mutated))

    pd.testing.assert_series_equal(
        baseline.iloc[k], rebuilt.iloc[k], check_names=False, rtol=1e-12, atol=1e-12
    )


def test_prefix_invariance_of_feature_rows(feature_config, feature_names):
    """Row k built from frame[:k+1] equals row k built from the full frame."""

    frame = _random_walk_frame(700)
    engine = _engine(feature_config, feature_names)
    full = engine.build(frame, compute_raw_pivots(frame))
    k = 500
    prefix = frame.iloc[: k + 1].reset_index(drop=True)
    prefix_row = engine.build(prefix, compute_raw_pivots(prefix)).iloc[-1]
    pd.testing.assert_series_equal(
        full.iloc[k], prefix_row, check_names=False, rtol=1e-12, atol=1e-12
    )


# --------------------------------------------------------------------------- #
# Training parity
# --------------------------------------------------------------------------- #
_PARITY_ENDPOINTS = (1_200_000, 1_650_000)
_PARITY_WARMUP = 8000


@pytest.mark.parametrize("end", _PARITY_ENDPOINTS)
def test_parity_with_training_pipeline(end, bonzo_root, model_paths, feature_config, feature_names):
    """Live features must equal the stored training features on the same window.

    The window includes a generous warm-up (8000 completed candles) so the one
    expanding feature (``causal_leg_age_vs_past_interval``, a median over all
    past pivot-confirmation intervals) has converged.  See the Feature Parity
    Report for the warm-up requirement.
    """

    market = pq.read_table(
        Path(bonzo_root) / MARKET_STRUCTURE,
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    ).to_pandas()
    frame = market.iloc[end - _PARITY_WARMUP : end].reset_index(drop=True)

    engine = _engine(feature_config, feature_names)
    live = engine.build(frame, compute_raw_pivots(frame)).iloc[-1]

    experiment_dir = Path(model_paths.training_metadata).parents[1]
    # ``timestamp`` is stored as an ISO-8601 *string*; use the same textual
    # format for the bound so the lexicographic filter matches chronologically.
    start = str(pd.Timestamp(frame["timestamp"].iloc[0]))
    stop = str(pd.Timestamp(frame["timestamp"].iloc[-1]))
    stored = pq.read_table(
        experiment_dir / "data" / "structural_features.parquet",
        columns=["timestamp"] + list(feature_names),
        filters=[("timestamp", ">=", start), ("timestamp", "<=", stop)],
    ).to_pandas()

    assert pd.Timestamp(stored["timestamp"].iloc[-1]) == pd.Timestamp(frame["timestamp"].iloc[-1])
    train = stored.iloc[-1]

    mismatches = {}
    for name in feature_names:
        a = float(live[name])
        b = float(train[name])
        if not np.isclose(a, b, rtol=1e-6, atol=1e-8, equal_nan=True):
            mismatches[name] = (a, b)
    assert not mismatches, f"live features differ from training on {mismatches}"
