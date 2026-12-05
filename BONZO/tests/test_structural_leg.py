"""Tests for the four-class structural-leg prediction system.

The suite uses only small deterministic synthetic frames.  It never reads the
real XAUUSD dataset and never trains on the full history.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bonzo.structural.config import (  # noqa: E402
    EXPECTED_DESTINATION,
    LABEL_BY_ORIGIN,
    LEG_COMPLETED,
    LEG_INVALIDATED,
    LEG_UNRESOLVED,
    STRUCTURAL_CLASSES,
    StructuralConfig,
    StructuralLabelConfig,
)
from bonzo.structural.evaluation import (  # noqa: E402
    baseline_report,
    calibration_tables,
    event_level_report,
    multiclass_metrics,
)
from bonzo.structural.features import (  # noqa: E402
    CAUSAL_FEATURE_COLUMNS,
    build_structural_features,
)
from bonzo.structural.labels import (  # noqa: E402
    build_causal_state,
    build_structural_labels,
    reconstruct_structural_legs,
)
from bonzo.structural.model import (  # noqa: E402
    StructuralLegModel,
    build_structural_random_forest,
    fit_structural_model,
    predict_proba_aligned,
    rule_baseline,
    save_structural_model,
)
from bonzo.structural.splits import (  # noqa: E402
    assign_structural_splits,
    split_integrity_report,
)
from bonzo.training.config import FeatureConfig, RandomForestParams, SplitConfig  # noqa: E402


def _frame(n: int = 60, start: str = "2020-01-01") -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=n, freq="5min", tz="UTC")
    x = np.arange(n, dtype=np.float64)
    close = 100.0 + 0.05 * x + 2.0 * np.sin(x / 3.0)
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) + 0.4
    low = np.minimum(open_, close) - 0.4
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, 1000.0),
            "atr_14": np.full(n, 1.0),
            "atr_trend": np.full(n, "", dtype=object),
            "atr_swing_type": np.full(n, "", dtype=object),
            "atr_swing_price": np.full(n, np.nan),
            "atr_confirmed_swing_count": np.zeros(n, dtype=np.int64),
        }
    )


def _raw_pivots(frame: pd.DataFrame, points: list[tuple[int, str, float]]) -> pd.DataFrame:
    records = []
    for raw_id, (index, pivot_type, price) in enumerate(points):
        confirm = index + 2
        records.append(
            {
                "raw_id": raw_id,
                "pivot_type": pivot_type,
                "pivot_index": index,
                "pivot_time": frame["timestamp"].iloc[index],
                "pivot_price": price,
                "pivot_open": price,
                "pivot_high": price,
                "pivot_low": price,
                "pivot_close": price,
                "pivot_volume": 1000.0,
                "confirm_index": confirm,
                "confirm_time": frame["timestamp"].iloc[confirm],
                "confirm_close": price,
                "confirmation_delay_bars": 2,
                "confirmation_delay_minutes": 10.0,
                "dual_pivot": False,
                "strict_conditions_satisfied": True,
                "window_all_valid": True,
            }
        )
    return pd.DataFrame.from_records(records)


def _zigzag(frame: pd.DataFrame) -> pd.DataFrame:
    # Alternating L/H points, spaced 6 bars apart, so the sequencer can resolve.
    points = [
        (2, "LOW", 100.0),
        (8, "HIGH", 110.0),
        (14, "LOW", 105.0),
        (20, "HIGH", 120.0),
        (26, "LOW", 112.0),
        (32, "HIGH", 118.0),
        (38, "LOW", 108.0),
        (44, "HIGH", 125.0),
    ]
    return _raw_pivots(frame, points)


def test_transition_mapping():
    assert LABEL_BY_ORIGIN == {
        "HL": "HL_TO_HH",
        "HH": "HH_TO_HL",
        "LH": "LH_TO_LL",
        "LL": "LL_TO_LH",
    }
    assert EXPECTED_DESTINATION == {
        "HL": "HH",
        "HH": "HL",
        "LH": "LL",
        "LL": "LH",
    }
    assert set(STRUCTURAL_CLASSES) == set(LABEL_BY_ORIGIN.values())


def test_confirmation_timestamps_and_leg_bounds():
    frame = _frame()
    raw = _zigzag(frame)
    result = build_structural_labels(frame, raw)
    legs = result.legs
    lookup = raw.set_index("raw_id")["confirm_index"]
    assert (legs["start_index"] == legs["origin_raw_id"].map(lookup)).all()
    assert (legs["end_index"] >= legs["start_index"]).all()
    assert (legs["start_index"] < legs["end_index"]).all() or len(legs) <= 1
    # The last leg is truncated at the frame boundary and unresolved.
    assert legs.iloc[-1]["outcome"] == LEG_UNRESOLVED
    assert legs.iloc[-1]["end_index"] == len(frame) - 1


def test_leg_lifecycle_completion_and_invalidation():
    frame = _frame()
    raw = _zigzag(frame)
    legs, accepted, _ = reconstruct_structural_legs(raw, len(frame))
    assert list(accepted["classification"]) == ["", "", "HL", "HH", "HL", "LH", "LL", "HH"]
    by_origin = {str(row.origin_class): row for row in legs.itertuples(index=False) if row.origin_class}
    # HL -> HH completed; HL -> LH invalidated; LH -> LL completed; LL -> HH invalidated.
    assert any(
        row.origin_class == "HL" and row.outcome == LEG_COMPLETED
        for row in legs.itertuples(index=False)
    )
    assert any(
        row.origin_class == "HL" and row.outcome == LEG_INVALIDATED
        for row in legs.itertuples(index=False)
    )
    assert any(
        row.origin_class == "LH" and row.outcome == LEG_COMPLETED
        for row in legs.itertuples(index=False)
    )
    assert any(
        row.origin_class == "LL" and row.outcome == LEG_INVALIDATED
        for row in legs.itertuples(index=False)
    )
    assert by_origin  # at least one four-class origin exists


def test_incomplete_final_leg_can_be_excluded():
    frame = _frame()
    raw = _zigzag(frame)
    cfg = StructuralLabelConfig(include_unresolved_final_leg=False)
    result = build_structural_labels(frame, raw, cfg)
    final_leg_id = int(result.legs.iloc[-1]["leg_id"])
    rows = result.labels.loc[result.labels["leg_id"] == final_leg_id]
    if len(rows):
        assert (rows["label"] == "").all()
        assert (rows["label_exclusion_reason"] == "unresolved_final_leg").all()


def test_gap_is_reported_without_relabelling():
    frame = _frame(n=80)
    # Insert a one-day gap between rows 40 and 41.
    frame.loc[41:, "timestamp"] = frame.loc[41:, "timestamp"] + pd.Timedelta(days=1)
    raw = _zigzag(frame.iloc[:60].reset_index(drop=True))
    result = build_structural_labels(frame.iloc[:60].reset_index(drop=True), raw)
    assert bool(result.labels["gap_before_flag"].iloc[41])
    assert result.diagnostics["gap_rows"] >= 1
    assert result.diagnostics["row_class_counts"]["HL_TO_HH"] >= 0


def test_equal_extreme_origin_is_excluded_not_coerced():
    frame = _frame()
    # Two equal highs -> EQH, which has no valid four-class origin.
    points = [
        (2, "LOW", 100.0),
        (8, "HIGH", 110.0),
        (14, "LOW", 105.0),
        (20, "HIGH", 110.0),
        (26, "LOW", 112.0),
        (32, "HIGH", 118.0),
    ]
    raw = _raw_pivots(frame, points)
    result = build_structural_labels(frame, raw)
    ambiguous = result.legs.loc[result.legs["origin_class"] == "EQH"]
    assert len(ambiguous) >= 1
    assert (ambiguous["label"] == "").all()
    rows = result.labels.loc[result.labels["leg_origin_class"] == "EQH", "label"]
    assert (rows == "").all()


def test_label_feature_separation_and_four_class_only():
    frame = _frame()
    raw = _zigzag(frame)
    features, manifest = build_structural_features(frame, raw, FeatureConfig())
    assert list(features.columns) == [item["name"] for item in manifest]
    assert not any(name.startswith("struct_") for name in features.columns)
    assert not any(
        name in {"label", "leg_id", "leg_outcome", "leg_actual_destination"}
        for name in features.columns
    )
    assert all(name in features.columns for name in CAUSAL_FEATURE_COLUMNS)
    result = build_structural_labels(frame, raw)
    observed = set(result.labels["label"].astype(str).unique()) - {""}
    assert observed.issubset(set(STRUCTURAL_CLASSES))
    assert len(observed) >= 2


def test_causal_state_only_appears_after_confirmation():
    frame = _frame()
    raw = _zigzag(frame)
    state = build_causal_state(frame, raw).features
    first_confirm = int(raw["confirm_index"].min())
    assert np.isnan(state["causal_last_pivot_confirm_index"].iloc[first_confirm - 1])
    assert state["causal_last_pivot_confirm_index"].iloc[first_confirm] == first_confirm


def test_future_candles_cannot_change_earlier_features():
    frame = _frame(n=80)
    raw = _zigzag(frame)
    features, _ = build_structural_features(frame, raw, FeatureConfig())
    cut = 50
    mutated = frame.copy()
    mutated.loc[cut:, ["open", "high", "low", "close", "volume", "atr_14"]] *= 3.0
    pivots = raw.loc[raw["confirm_index"] < cut].reset_index(drop=True)
    future_features, _ = build_structural_features(mutated, pivots, FeatureConfig())
    left = features.iloc[:cut].to_numpy(dtype=np.float64)
    right = future_features.iloc[:cut].to_numpy(dtype=np.float64)
    finite = np.isfinite(left) & np.isfinite(right)
    assert np.max(np.abs(left[finite] - right[finite]), initial=0.0) <= 1e-9
    assert np.array_equal(np.isfinite(left), np.isfinite(right))


def _long_labels(n: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = _frame(n=n)
    points = []
    raw_id = 0
    for index in range(4, n - 4, 12):
        pivot_type = "LOW" if (index // 12) % 2 == 0 else "HIGH"
        price = 100.0 + 0.1 * index
        points.append((index, pivot_type, price))
        raw_id += 1
    raw = _raw_pivots(frame, points)
    return frame, raw


def test_chronological_structural_splits_are_purged():
    frame, raw = _long_labels(600)
    result = build_structural_labels(frame, raw)
    splits = assign_structural_splits(
        result.labels, SplitConfig(embargo_bars=0)
    )
    counts = splits.statistics["counts"]
    assert counts["train"] > 0 and counts["validation"] > 0 and counts["test"] > 0
    integrity = split_integrity_report(result.labels, splits)
    assert integrity["checks"]["train_end_before_validation_start"]
    assert integrity["checks"]["validation_end_before_test_start"]
    assert splits.purge_bars >= int(
        splits.statistics["structural_label_max_span_bars"]
    )


def _synthetic_training_data(rows: int = 400):
    rng = np.random.default_rng(7)
    classes = list(STRUCTURAL_CLASSES)
    y = np.array([classes[index % 4] for index in range(rows)], dtype=object)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=rows),
            "b": rng.normal(size=rows),
            "c": rng.normal(size=rows),
        }
    )
    return X, y


def test_four_class_probability_shape_and_determinism():
    X, y = _synthetic_training_data()
    params = RandomForestParams(n_estimators=10, max_depth=4, min_samples_split=4, min_samples_leaf=2, n_jobs=1)
    first = build_structural_random_forest(params, random_state=3)
    fit_structural_model(first, X, y)
    proba = predict_proba_aligned(first, X.iloc[:20])
    assert proba.shape == (20, 4)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all() and (proba <= 1).all()
    second = build_structural_random_forest(params, random_state=3)
    fit_structural_model(second, X, y)
    assert np.array_equal(proba, predict_proba_aligned(second, X.iloc[:20]))


def test_fit_rejects_missing_class():
    X, y = _synthetic_training_data()
    y[0:100] = STRUCTURAL_CLASSES[0]
    y[100:] = STRUCTURAL_CLASSES[1]
    model = build_structural_random_forest(RandomForestParams(n_estimators=3, n_jobs=1))
    with pytest.raises(ValueError):
        fit_structural_model(model, X, y)


def test_rule_baseline_mapping():
    codes = np.array([np.nan, 0.0, 2.0, 1.0, -1.0, -2.0])
    prediction, available = rule_baseline(codes)
    assert list(prediction) == ["", "", "HH_TO_HL", "HL_TO_HH", "LH_TO_LL", "LL_TO_LH"]
    assert list(available) == [False, False, True, True, True, True]


def test_baseline_report_handles_rule_abstention():
    y = np.array(
        [STRUCTURAL_CLASSES[0], STRUCTURAL_CLASSES[1], STRUCTURAL_CLASSES[2]],
        dtype=object,
    )
    proba = np.full((3, 4), 0.25)
    # The middle candle has no confirmed pivot class, so the rule abstains.
    rule = np.array([STRUCTURAL_CLASSES[0], "", STRUCTURAL_CLASSES[3]], dtype=object)
    available = np.array([True, False, True])
    counts = {name: 10 for name in STRUCTURAL_CLASSES}
    report = baseline_report(
        y, proba, rule, baseline_available=available, train_class_counts=counts
    )
    assert report["rows"] == 3
    assert report["rule_available_rows"] == 2
    assert report["rule_coverage"] == pytest.approx(2 / 3)
    assert report["common_support"]["rows"] == 2


def test_multiclass_metrics_and_event_report_shapes():
    X, y = _synthetic_training_data(120)
    params = RandomForestParams(n_estimators=10, max_depth=4, min_samples_split=4, min_samples_leaf=2, n_jobs=1)
    model = build_structural_random_forest(params, random_state=1)
    fit_structural_model(model, X, y)
    proba = predict_proba_aligned(model, X)
    metrics = multiclass_metrics(y, proba, bins=5)
    assert metrics["confusion_matrix"]["rows_true_cols_predicted"].__len__() == 4
    assert metrics["log_loss"] >= 0
    assert metrics["multiclass_brier"] >= 0
    legs = np.repeat(np.arange(40), 3)
    outcome = np.array(["COMPLETED", "INVALIDATED", "UNRESOLVED"] * 40)
    origin = np.array(["HL", "HH", "LH"] * 40)
    y_event = np.repeat(np.array(STRUCTURAL_CLASSES), 30)
    proba_event = predict_proba_aligned(model, X[:120])
    report = event_level_report(y_event, proba_event, legs, outcome, origin)
    assert report["summary"]["legs"] == 40
    assert "by_outcome" in report


def test_structural_model_round_trip(tmp_path):
    X, y = _synthetic_training_data(200)
    params = RandomForestParams(n_estimators=5, max_depth=3, n_jobs=1)
    model = build_structural_random_forest(params, random_state=2)
    fit_structural_model(model, X, y)
    path = save_structural_model(tmp_path / "model.joblib", model, list(X.columns))
    loaded = StructuralLegModel.load(path)
    assert list(loaded.feature_names) == list(X.columns)
    frame = loaded.predict_proba(X.iloc[:5])
    assert frame.shape == (5, 5)
    assert list(frame.columns) == ["predicted_class", *STRUCTURAL_CLASSES]
