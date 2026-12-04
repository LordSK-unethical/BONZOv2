"""Tests for the BONZO binary Random Forest training system.

The suite never touches the real XAUUSD dataset and never performs an expensive
training run.  Every test builds small synthetic frames so correctness and
causality can be checked quickly.

Run from the repository root:

    .\\.venv\\Scripts\\python.exe -m pytest BONZO/tests/test_training.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bonzo.training.config import (  # noqa: E402
    DataPaths,
    FeatureConfig,
    LabelConfig,
    LogisticRegressionParams,
    ModelConfig,
    RandomForestParams,
    SplitConfig,
    TrainingConfig,
)
from bonzo.training.data import (  # noqa: E402
    dataset_statistics,
    load_training_frame,
    validate_ohlcv_frame,
)
from bonzo.training.evaluation import (  # noqa: E402
    binary_metrics,
    calibration_table,
    chronological_windows,
    majority_metrics,
    session_labels,
    volatility_regimes,
    volatility_thresholds,
)
from bonzo.training.features import (  # noqa: E402
    BUY,
    LABELS,
    SELL,
    build_features,
    feature_schema,
    feature_schema_dict,
)
from bonzo.training.labels import (  # noqa: E402
    EXCLUSION_REASONS,
    STATUS_AMBIGUOUS,
    STATUS_BUY,
    STATUS_GAP,
    STATUS_MISSING_ATR,
    STATUS_SELL,
    STATUS_TRUNCATED,
    STATUS_UNRESOLVED,
    build_labels,
)
from bonzo.training.models import (  # noqa: E402
    BonzoDirectionModel,
    MajorityBaseline,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
    fit_model,
    load_model,
    predict_binary,
    random_forest_importance,
    save_model,
)
from bonzo.training.pipeline import run_training  # noqa: E402
from bonzo.training.splits import (  # noqa: E402
    PURGED,
    TEST,
    TRAIN,
    UNLABELED,
    VALIDATION,
    assign_chronological_splits,
    split_frames,
)

TIMESTAMP_START = pd.Timestamp("2024-01-01T00:00:00Z")


def make_timestamps(n: int, *, step_minutes: float = 5.0) -> pd.Series:
    values = TIMESTAMP_START + pd.to_timedelta(
        np.arange(n) * step_minutes, unit="m"
    )
    return pd.Series(values, dtype="datetime64[ms, UTC]")


def make_frame(
    close: np.ndarray,
    *,
    atr: np.ndarray | float = 1.0,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
    open_: np.ndarray | None = None,
    timestamps: pd.Series | None = None,
    pivot_events: dict[int, tuple[str, str, str]] | None = None,
) -> pd.DataFrame:
    """Build a complete training frame with causal structural defaults."""

    close = np.asarray(close, dtype=np.float64)
    n = close.size
    open_array = np.r_[close[0], close[:-1]] if open_ is None else np.asarray(open_)
    high_array = close + 0.2 if high is None else np.asarray(high, dtype=np.float64)
    low_array = close - 0.2 if low is None else np.asarray(low, dtype=np.float64)
    atr_array = np.full(n, float(atr)) if np.isscalar(atr) else np.asarray(atr, dtype=np.float64)

    frame = pd.DataFrame(
        {
            "timestamp": (
                timestamps.reset_index(drop=True)
                if timestamps is not None
                else make_timestamps(n)
            ),
            "open": open_array,
            "high": high_array,
            "low": low_array,
            "close": close,
            "volume": np.linspace(1.0, 2.0, n),
            "atr_14": atr_array,
            "struct_published": False,
            "struct_pivot_type": "",
            "struct_classification": "",
            "struct_swing_price": np.nan,
            "struct_trend": "TRANSITIONAL",
            "struct_trend_transition": False,
            "struct_confirmed_count": 0,
            "struct_raw_pivot_count": 0,
            "struct_dual_pivot": False,
            "struct_gap_before": False,
            "atr_trend": "TRANSITIONAL",
            "atr_swing_type": "",
            "atr_swing_class": "",
            "atr_swing_price": np.nan,
            "atr_confirmed_swing_count": 0,
            "atr_swing_extreme_index": -1,
        }
    )
    for position, (pivot_type, classification, trend) in (pivot_events or {}).items():
        frame.loc[position, "struct_published"] = True
        frame.loc[position, "struct_pivot_type"] = pivot_type
        frame.loc[position, "struct_classification"] = classification
        frame.loc[position, "struct_swing_price"] = (
            close[position] + 0.5 if pivot_type == "HIGH" else close[position] - 0.5
        )
        frame.loc[position, "struct_trend"] = trend
        frame.loc[position, "struct_trend_transition"] = True
        frame.loc[position, "struct_confirmed_count"] = position + 1
        frame.loc[position, "struct_raw_pivot_count"] = 1
    return frame


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_config_roundtrip_and_validation(tmp_path: Path) -> None:
    config = TrainingConfig(
        experiment_name="unit",
        labels=LabelConfig(horizon=12, upper_multiplier=1.5, lower_multiplier=0.5),
        features=FeatureConfig(rolling_windows=(6, 12)),
        split=SplitConfig(train_fraction=0.7, validation_fraction=0.15, test_fraction=0.15),
        model=ModelConfig(
            random_state=3,
            random_forest=RandomForestParams(n_estimators=5, max_depth=3),
            logistic_regression=LogisticRegressionParams(max_iter=100),
        ),
    )
    path = config.save(tmp_path / "config.json")
    loaded = TrainingConfig.load(path)
    assert loaded.to_dict() == config.to_dict()
    assert loaded.labels.horizon == 12
    assert loaded.model.random_state == 3

    with pytest.raises(ValueError):
        LabelConfig(horizon=0)
    with pytest.raises(ValueError):
        SplitConfig(train_fraction=0.5, validation_fraction=0.3, test_fraction=0.3)
    with pytest.raises(ValueError):
        TrainingConfig.from_dict({"unknown": 1})
    with pytest.raises(ValueError):
        FeatureConfig(rolling_windows=(4, 4))
    with pytest.raises(ValueError):
        RandomForestParams(bootstrap=False, max_samples=0.5)
    with pytest.raises(ValueError):
        RandomForestParams(max_features="auto")


# ---------------------------------------------------------------------------
# Feature engineering and causality
# ---------------------------------------------------------------------------


def test_feature_schema_is_unique_and_documented() -> None:
    definitions = feature_schema()
    names = [item.name for item in definitions]
    assert len(names) == len(set(names))
    assert all(item.group for item in definitions)
    assert all(item.description for item in definitions)
    schema = feature_schema_dict()
    assert [row["name"] for row in schema] == names
    assert "struct_last_high" in names
    assert "atr_regime_288" in names
    assert "session_london" in names
    assert "close_zscore_6" in names
    assert "close_zscore_72" in names


def test_features_ignore_future_ohlcv() -> None:
    rng = np.random.default_rng(11)
    close = 100 + np.cumsum(rng.normal(0, 0.2, 160))
    frame = make_frame(close)
    baseline = build_features(frame)

    changed = frame.copy()
    cut = 100
    changed.loc[cut:, "high"] += 25.0
    changed.loc[cut:, "low"] -= 25.0
    changed.loc[cut:, "close"] += 13.0
    changed.loc[cut:, "volume"] *= 7.0
    perturbed = build_features(changed)

    pd.testing.assert_frame_equal(baseline.iloc[:cut], perturbed.iloc[:cut])


def test_pivot_is_invisible_before_confirmation() -> None:
    rng = np.random.default_rng(5)
    close = 100 + np.cumsum(rng.normal(0, 0.2, 120))
    base = make_frame(close)

    confirmed = make_frame(
        close,
        pivot_events={80: ("HIGH", "HH", "BULLISH")},
    )
    before = build_features(base).iloc[:80]
    after = build_features(confirmed).iloc[:80]
    pd.testing.assert_frame_equal(before, after)

    # On the confirmation candle the event must become visible.
    features = build_features(confirmed)
    assert features.loc[80, "struct_is_event"] == 1.0
    assert features.loc[80, "struct_last_high"] == close[80] + 0.5
    assert features.loc[79, "struct_last_high"] != close[80] + 0.5


def test_feature_builder_rejects_missing_columns() -> None:
    frame = make_frame(np.full(40, 100.0))
    with pytest.raises(ValueError, match="missing required column"):
        build_features(frame.drop(columns=["struct_published"]))


def test_feature_builder_matches_schema() -> None:
    frame = make_frame(np.full(80, 100.0))
    features = build_features(frame)
    assert list(features.columns) == [item.name for item in feature_schema()]
    assert len(features) == len(frame)


# ---------------------------------------------------------------------------
# Triple-barrier labels
# ---------------------------------------------------------------------------


def test_labels_uptrend_is_buy_and_downtrend_is_sell() -> None:
    n = 80
    up_close = 100 + 0.5 * np.arange(n)
    up = make_frame(up_close, high=up_close + 0.3, low=up_close - 0.3)
    up_result = build_labels(up, LabelConfig(horizon=5))
    assert up_result.statistics["class_counts"][BUY] > 0
    assert up_result.statistics["class_counts"][SELL] == 0
    assert up_result.statistics["status_counts"][STATUS_BUY] > 0

    down_close = 100 - 0.5 * np.arange(n)
    down = make_frame(down_close, high=down_close + 0.3, low=down_close - 0.3)
    down_result = build_labels(down, LabelConfig(horizon=5))
    assert down_result.statistics["class_counts"][SELL] > 0
    assert down_result.statistics["class_counts"][BUY] == 0
    assert down_result.statistics["status_counts"][STATUS_SELL] > 0


def test_labels_unresolved_are_excluded() -> None:
    frame = make_frame(
        np.full(60, 100.0),
        atr=5.0,
        high=np.full(60, 100.1),
        low=np.full(60, 99.9),
    )
    result = build_labels(frame, LabelConfig(horizon=6))
    assert result.statistics["status_counts"][STATUS_UNRESOLVED] > 0
    assert result.statistics["class_counts"] == {SELL: 0, BUY: 0}
    assert result.labels["label"].dropna().empty


def test_labels_same_candle_ambiguity_is_excluded() -> None:
    n = 40
    close = np.full(n, 100.0)
    frame = make_frame(
        close,
        atr=1.0,
        high=np.full(n, 102.0),
        low=np.full(n, 98.0),
    )
    result = build_labels(frame, LabelConfig(horizon=3))
    assert result.statistics["status_counts"][STATUS_AMBIGUOUS] > 0
    ambiguous = result.labels["label_status"] == STATUS_AMBIGUOUS
    assert result.labels.loc[ambiguous, "label"].isna().all()
    # Even though both barriers are inside the candle, no class is invented.
    assert set(result.labels["label"].dropna().unique()) <= {BUY, SELL}


def test_labels_gap_in_horizon_is_excluded() -> None:
    n = 90
    rng = np.random.default_rng(4)
    close = 100 + np.cumsum(rng.normal(0, 0.05, n))
    frame = make_frame(close, atr=5.0, high=close + 0.1, low=close - 0.1)
    timestamps = make_timestamps(n).copy()
    timestamps.iloc[50:] += pd.Timedelta(minutes=30)
    frame["timestamp"] = timestamps.to_numpy()

    result = build_labels(frame, LabelConfig(horizon=10))
    assert result.statistics["status_counts"][STATUS_GAP] > 0
    status = result.labels["label_status"]
    assert status.iloc[45] == STATUS_GAP
    assert pd.isna(result.labels.loc[45, "label"])


def test_labels_missing_atr_and_truncated_tail() -> None:
    n = 50
    atr = np.ones(n)
    atr[10] = np.nan
    frame = make_frame(np.full(n, 100.0), atr=atr, high=np.full(n, 100.1), low=np.full(n, 99.9))
    result = build_labels(frame, LabelConfig(horizon=5))
    assert result.labels.loc[10, "label_status"] == STATUS_MISSING_ATR
    assert result.labels.loc[10, "label"] is np.nan or pd.isna(result.labels.loc[10, "label"])
    assert (
        result.labels["label_status"].iloc[-5:] == STATUS_TRUNCATED
    ).all()


def test_label_target_has_exactly_two_values_and_accounting() -> None:
    n = 120
    close = np.r_[
        100 + 0.5 * np.arange(60),
        130 - 0.5 * np.arange(60),
    ]
    frame = make_frame(close, high=close + 0.3, low=close - 0.3)
    result = build_labels(frame, LabelConfig(horizon=5))
    target_values = set(result.labels["label"].dropna().unique())
    assert target_values == {BUY, SELL}
    stats = result.statistics
    assert stats["resolved"] + stats["excluded"] == stats["rows"]
    assert sum(stats["status_counts"].values()) == stats["rows"]
    assert stats["class_counts"][BUY] + stats["class_counts"][SELL] == stats["resolved"]
    for reason in EXCLUSION_REASONS:
        assert reason in stats["status_counts"]


def test_label_rejects_missing_columns() -> None:
    frame = make_frame(np.full(30, 100.0))
    with pytest.raises(ValueError, match="missing required column"):
        build_labels(frame.drop(columns=["atr_14"]))


# ---------------------------------------------------------------------------
# Chronological splits, purging and embargo
# ---------------------------------------------------------------------------


def _labelled_work(rows: int = 300, horizon: int = 10) -> pd.DataFrame:
    work = pd.DataFrame(
        {
            "label": [BUY if index % 2 == 0 else SELL for index in range(rows)],
            "label_end_index": np.arange(rows) + horizon,
        }
    )
    return work


def test_chronological_split_ordering_and_purging() -> None:
    frame = _labelled_work(300, horizon=10)
    result = assign_chronological_splits(
        frame, SplitConfig(embargo_bars=4), label_horizon=10
    )
    split = result.split.to_numpy()
    train = np.flatnonzero(split == TRAIN)
    validation = np.flatnonzero(split == VALIDATION)
    test = np.flatnonzero(split == TEST)
    purged = np.flatnonzero(split == PURGED)

    assert train.size and validation.size and test.size and purged.size
    assert train.max() < validation.min()
    assert validation.max() < test.min()
    assert np.array_equal(
        np.sort(np.r_[train, validation, test, purged]), np.arange(300)
    )
    boundaries = result.boundaries
    assert boundaries["purge_bars"] == 10 + 4
    assert boundaries["embargo_bars"] == 4

    ends = frame["label_end_index"].to_numpy()
    assert ends[train].max() < validation.min()
    assert ends[validation].max() < test.min()
    assert (split == UNLABELED).sum() == 0


def test_split_keeps_unlabeled_rows_out() -> None:
    frame = _labelled_work(120, horizon=5)
    frame.loc[:9, "label"] = None
    result = assign_chronological_splits(
        frame, SplitConfig(embargo_bars=2), label_horizon=5
    )
    split = result.split.to_numpy()
    assert (split[:10] == UNLABELED).all()
    assert set(np.unique(split)) <= {TRAIN, VALIDATION, TEST, PURGED, UNLABELED}
    frames = split_frames(frame, result)
    assert set(frames) == {TRAIN, VALIDATION, TEST}
    assert all(frame["label"].notna().all() for frame in frames.values())


def test_split_rejects_too_few_samples() -> None:
    frame = _labelled_work(2, horizon=5)
    with pytest.raises(ValueError, match="at least three"):
        assign_chronological_splits(frame, SplitConfig(), label_horizon=5)


def test_split_rejects_missing_label_column() -> None:
    with pytest.raises(ValueError, match="label"):
        assign_chronological_splits(pd.DataFrame({"x": [1, 2, 3]}), SplitConfig(), label_horizon=2)


# ---------------------------------------------------------------------------
# Preprocessing leakage and models
# ---------------------------------------------------------------------------


def _model_data(rows: int = 400, seed: int = 2) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "f0": rng.normal(size=rows),
            "f1": rng.normal(size=rows),
            "f2": rng.normal(size=rows),
        }
    )
    signal = X["f0"] + X["f1"] + 0.2 * rng.normal(size=rows)
    y = pd.Series(np.where(signal > 0, BUY, SELL))
    return X, y


def test_preprocessing_statistics_fit_on_train_only() -> None:
    X_train = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, np.nan], "b": [10.0, 20.0, 30.0, 40.0]}
    )
    X_test = pd.DataFrame({"a": [np.nan], "b": [np.nan]})
    y_train = pd.Series([BUY, SELL, BUY, SELL])

    pipeline = build_random_forest_pipeline(
        RandomForestParams(
            n_estimators=5,
            max_depth=2,
            min_samples_leaf=1,
            min_samples_split=2,
            max_samples=None,
            n_jobs=1,
        )
    )
    fit_model(pipeline, X_train, y_train)
    statistics = pipeline.named_steps["imputer"].statistics_
    assert statistics[0] == pytest.approx(2.0)
    assert statistics[1] == pytest.approx(25.0)

    imputed = pipeline.named_steps["imputer"].transform(X_test)
    assert imputed[0, 0] == pytest.approx(2.0)
    assert imputed[0, 1] == pytest.approx(25.0)
    # The imputer must not use test values for its statistics.
    assert statistics[0] != pytest.approx(np.nanmedian([1.0, 2.0, 3.0, 1000.0]))


def test_random_forest_probabilities_are_binary_and_normalised() -> None:
    X, y = _model_data()
    pipeline = build_random_forest_pipeline(
        RandomForestParams(
            n_estimators=25,
            max_depth=6,
            min_samples_leaf=5,
            min_samples_split=10,
            max_samples=None,
            n_jobs=1,
        ),
        random_state=7,
    )
    fit_model(pipeline, X, y)
    predictions = predict_binary(pipeline, X)
    assert list(predictions.columns) == [
        "buy_probability",
        "sell_probability",
        "prediction",
    ]
    total = predictions["buy_probability"] + predictions["sell_probability"]
    np.testing.assert_allclose(total, 1.0, atol=1e-12)
    assert set(predictions["prediction"].unique()) <= {BUY, SELL}
    accuracy = float((predictions["prediction"] == y).mean())
    assert accuracy > 0.7

    importance = random_forest_importance(pipeline, list(X.columns))
    assert importance["importance"].sum() == pytest.approx(1.0)
    assert set(importance["feature"]) == set(X.columns)


def test_training_rejects_single_class_target() -> None:
    X, _ = _model_data(rows=20)
    pipeline = build_random_forest_pipeline(
        RandomForestParams(n_estimators=3, max_depth=2, n_jobs=1)
    )
    with pytest.raises(ValueError, match="exactly BUY and SELL"):
        fit_model(pipeline, X, pd.Series([BUY] * len(X)))


def test_logistic_regression_baseline_trains() -> None:
    X, y = _model_data()
    pipeline = build_logistic_regression_pipeline(
        ModelConfig(logistic_regression=LogisticRegressionParams(max_iter=500))
    )
    fit_model(pipeline, X, y)
    predictions = predict_binary(pipeline, X)
    assert {"buy_probability", "sell_probability", "prediction"} <= set(predictions)
    accuracy = float((predictions["prediction"] == y).mean())
    assert accuracy > 0.7


def test_model_serialization_and_prediction_consistency(tmp_path: Path) -> None:
    X, y = _model_data()
    pipeline = build_random_forest_pipeline(
        RandomForestParams(
            n_estimators=10,
            max_depth=3,
            min_samples_leaf=3,
            min_samples_split=6,
            max_samples=None,
            n_jobs=1,
        ),
        random_state=5,
    )
    fit_model(pipeline, X, y)
    expected = predict_binary(pipeline, X)
    path = save_model(
        tmp_path / "model.joblib",
        pipeline,
        list(X.columns),
        metadata={"experiment": "unit"},
    )
    model = load_model(path)
    assert isinstance(model, BonzoDirectionModel)
    actual = model.predict_proba(X)
    assert list(actual.columns) == [
        "predicted_class",
        "buy_probability",
        "sell_probability",
    ]
    np.testing.assert_allclose(actual["buy_probability"], expected["buy_probability"])
    np.testing.assert_array_equal(
        actual["predicted_class"].to_numpy(), expected["prediction"].to_numpy()
    )
    assert model.metadata["experiment"] == "unit"

    with pytest.raises(ValueError, match="missing feature"):
        model.predict_proba(X.drop(columns=["f0"]))
    with pytest.raises(ValueError, match="unexpected feature"):
        model.predict_proba(X.assign(extra=1.0))
    with pytest.raises(ValueError, match="expected 3 features"):
        model.predict_proba(np.zeros((1, 2)))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def test_binary_metrics_reject_neutral_class() -> None:
    y = np.array([BUY, SELL, "NEUTRAL"])
    with pytest.raises(ValueError, match="non-binary"):
        binary_metrics(y, np.array([0.6, 0.4, 0.5]))


def test_binary_metrics_calibration_and_windows() -> None:
    rng = np.random.default_rng(3)
    y = rng.choice([BUY, SELL], size=200, p=[0.4, 0.6])
    probability = np.clip(0.4 + 0.2 * (y == BUY) + rng.normal(0, 0.1, 200), 0, 1)
    metrics = binary_metrics(y, probability, bins=5)
    for key in (
        "accuracy",
        "macro_f1",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "brier_score",
    ):
        assert key in metrics
    assert metrics["confusion_matrix"]["labels"] == [SELL, BUY]
    assert len(metrics["calibration"]["bins"]) == 5
    assert 0.0 <= metrics["calibration"]["expected_calibration_error"] <= 1.0
    assert set(metrics["per_class"]) == {BUY, SELL}

    table = calibration_table(y, probability, bins=4)
    assert len(table["bins"]) == 4
    windows = chronological_windows(y, probability, windows=4, bins=4)
    assert set(windows["windows"]) == {"window_1", "window_2", "window_3", "window_4"}

    prior = majority_metrics(y, {BUY: 100, SELL: 300}, bins=4)
    assert prior["rows"] == 200


def test_volatility_and_session_grouping() -> None:
    atr = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    cutoffs = volatility_thresholds(atr, (1 / 3, 2 / 3))
    regimes = volatility_regimes(atr, cutoffs)
    assert regimes[-1] == "unknown"
    assert set(regimes[:-1]) <= {"low_volatility", "medium_volatility", "high_volatility"}

    timestamps = pd.to_datetime(
        ["2024-01-01T02:00Z", "2024-01-01T09:00Z", "2024-01-01T14:00Z", "2024-01-01T18:00Z", "2024-01-01T23:00Z"],
        utc=True,
    )
    assert list(session_labels(timestamps)) == [
        "asia",
        "london",
        "london_new_york_overlap",
        "new_york",
        "off_hours",
    ]


# ---------------------------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------------------------


def test_ohlcv_validation_rejects_duplicates_and_invalid_rows() -> None:
    frame = make_frame(np.full(10, 100.0))
    validation = validate_ohlcv_frame(frame[["timestamp", "open", "high", "low", "close", "volume"]])
    assert validation.passed
    assert validation.gaps == 0

    duplicate = frame.iloc[[0, 0, 1, 2, 3, 4, 5, 6, 7, 8]].copy()
    with pytest.raises(ValueError, match="duplicate"):
        validate_ohlcv_frame(duplicate[["timestamp", "open", "high", "low", "close", "volume"]])

    invalid = frame.copy()
    invalid.loc[0, "high"] = invalid.loc[0, "low"] - 1.0
    with pytest.raises(ValueError, match="invalid OHLCV"):
        validate_ohlcv_frame(invalid[["timestamp", "open", "high", "low", "close", "volume"]])


# ---------------------------------------------------------------------------
# End-to-end synthetic pipeline
# ---------------------------------------------------------------------------


def _synthetic_regime_frame(rows: int = 900, seed: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = np.zeros(rows)
    for start in range(0, rows, 150):
        direction = 1.0 if (start // 150) % 2 == 0 else -1.0
        drift[start : start + 150] = direction * 0.08
    returns = drift + rng.normal(0, 0.35, rows)
    close = 2000.0 + np.cumsum(returns)
    open_ = np.r_[close[0], close[:-1]]
    span = rng.uniform(0.15, 1.2, rows)
    high = np.maximum(open_, close) + span
    low = np.minimum(open_, close) - span

    events: dict[int, tuple[str, str, str]] = {}
    for position in range(12, rows - 12, 18):
        bullish = (position // 150) % 2 == 0
        if position % 36 == 12:
            events[position] = ("HIGH", "HH" if bullish else "LH", "BULLISH" if bullish else "BEARISH")
        else:
            events[position] = ("LOW", "HL" if bullish else "LL", "BULLISH" if bullish else "BEARISH")
    return make_frame(
        close,
        atr=1.0,
        high=high,
        low=low,
        open_=open_,
        pivot_events=events,
    )


def _write_inputs(root: Path, frame: pd.DataFrame) -> DataPaths:
    root.mkdir(parents=True, exist_ok=True)
    source = frame[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    source_path = root / "source.parquet"
    source.to_parquet(source_path, index=False)

    atr = pd.DataFrame(
        {
            "timestamp": frame["timestamp"].reset_index(drop=True),
            "atr_14": frame["atr_14"].to_numpy(),
            "trend": frame["atr_trend"].to_numpy(),
            "swing_type": "",
            "swing_class": "",
            "swing_price": np.nan,
            "swing_extreme_time": pd.Series(
                pd.NaT, index=frame.index, dtype="datetime64[ms, UTC]"
            ),
            "swing_confirm_time": pd.Series(
                pd.NaT, index=frame.index, dtype="datetime64[ms, UTC]"
            ),
            "swing_extreme_index": -1,
            "confirmed_swing_count": 0,
        }
    )
    for position in range(20, len(frame) - 5, 25):
        atr.loc[position, "swing_type"] = "HIGH" if position % 50 == 20 else "LOW"
        atr.loc[position, "swing_class"] = "HH" if position % 50 == 20 else "HL"
        atr.loc[position, "swing_price"] = (
            frame.loc[position, "close"] + 0.4
            if position % 50 == 20
            else frame.loc[position, "close"] - 0.4
        )
        atr.loc[position, "swing_extreme_time"] = frame.loc[position, "timestamp"]
        atr.loc[position, "swing_confirm_time"] = frame.loc[position, "timestamp"]
        atr.loc[position, "swing_extreme_index"] = position
        atr.loc[position, "confirmed_swing_count"] = position
    atr_path = root / "atr.parquet"
    atr.to_parquet(atr_path, index=False)

    pivot_columns = [
        "timestamp",
        "pivot_type",
        "classification",
        "swing_price",
        "swing_extreme_time",
        "swing_confirm_time",
        "swing_extreme_index",
        "confirm_index",
        "structural_sequence",
        "trend",
        "trend_transition",
        "structural_published",
        "confirmed_structural_count",
        "raw_pivot_count",
        "raw_pivot_high",
        "raw_pivot_low",
        "dual_pivot",
        "invalid_ohlc",
        "timestamp_gap_before",
        "timestamp_gap_after",
        "gap_after_minutes",
    ]
    pivot = pd.DataFrame(
        {
            "timestamp": frame["timestamp"].to_numpy(),
            "pivot_type": frame["struct_pivot_type"].to_numpy(),
            "classification": frame["struct_classification"].to_numpy(),
            "swing_price": frame["struct_swing_price"].to_numpy(),
            "swing_extreme_time": frame["timestamp"].to_numpy(),
            "swing_confirm_time": frame["timestamp"].to_numpy(),
            "swing_extreme_index": -1,
            "confirm_index": -1,
            "structural_sequence": 0,
            "trend": frame["struct_trend"].to_numpy(),
            "trend_transition": frame["struct_trend_transition"].to_numpy(),
            "structural_published": frame["struct_published"].to_numpy(),
            "confirmed_structural_count": frame["struct_confirmed_count"].to_numpy(),
            "raw_pivot_count": frame["struct_raw_pivot_count"].to_numpy(),
            "raw_pivot_high": frame["struct_pivot_type"].eq("HIGH").to_numpy(),
            "raw_pivot_low": frame["struct_pivot_type"].eq("LOW").to_numpy(),
            "dual_pivot": frame["struct_dual_pivot"].to_numpy(),
            "invalid_ohlc": False,
            "timestamp_gap_before": frame["struct_gap_before"].to_numpy(),
            "timestamp_gap_after": False,
            "gap_after_minutes": 0.0,
        }
    )
    assert list(pivot.columns) == pivot_columns
    pivot_path = root / "pivot.parquet"
    pivot.to_parquet(pivot_path, index=False)

    return DataPaths(
        source=source_path,
        atr=atr_path,
        pivot=pivot_path,
        output_dir=root / "experiment",
    )


def test_end_to_end_synthetic_training(tmp_path: Path) -> None:
    frame = _synthetic_regime_frame()
    paths = _write_inputs(tmp_path, frame)

    loaded = load_training_frame(paths)
    assert len(loaded) == len(frame)
    stats = dataset_statistics(loaded)
    assert stats["rows"] == len(frame)
    assert stats["passed"] is True

    config = TrainingConfig(
        experiment_name="synthetic_pipeline",
        random_state=11,
        labels=LabelConfig(horizon=8),
        features=FeatureConfig(
            rolling_windows=(6, 12),
            volatility_windows=(6, 12),
            range_windows=(6, 12),
            momentum_windows=(6, 12),
            structure_windows=(12,),
        ),
        split=SplitConfig(embargo_bars=4),
        model=ModelConfig(
            random_state=11,
            calibration_bins=5,
            permutation_sample_size=0,
            random_forest=RandomForestParams(
                n_estimators=8,
                max_depth=5,
                min_samples_split=20,
                min_samples_leaf=10,
                max_samples=None,
                class_weight="balanced",
                n_jobs=1,
            ),
            logistic_regression=LogisticRegressionParams(max_iter=200),
        ),
    )

    result = run_training(paths, config)

    experiment = result.experiment_dir
    expected = [
        "training_config.json",
        "reproducibility.json",
        "dataset_statistics.json",
        "label_distribution.json",
        "exclusion_statistics.json",
        "feature_schema.json",
        "split_statistics.json",
        "feature_importance.csv",
        "permutation_importance.csv",
        "logistic_coefficients.csv",
        "model_metadata.json",
        "run_summary.json",
        "report.md",
        "training_log.txt",
        "metrics/comparison_table.json",
        "metrics/validation_random_forest.json",
        "metrics/test_random_forest.json",
        "metrics/validation_logistic_regression.json",
        "metrics/test_logistic_regression.json",
        "metrics/validation_majority_baseline.json",
        "calibration/calibration_report.json",
        "models/random_forest.joblib",
        "models/logistic_regression.joblib",
    ]
    for name in expected:
        assert (experiment / name).is_file(), f"missing artifact: {name}"

    labels = json.loads((experiment / "label_distribution.json").read_text(encoding="utf-8"))
    assert set(labels["target_values"]) == {BUY, SELL}
    assert labels["class_counts"][BUY] > 0
    assert labels["class_counts"][SELL] > 0

    splits = json.loads((experiment / "split_statistics.json").read_text(encoding="utf-8"))
    for name in (TRAIN, VALIDATION, TEST):
        assert splits["counts"][name] > 0
    assert splits["counts"][TRAIN] + splits["counts"][VALIDATION] + splits["counts"][TEST] + splits["counts"][PURGED] == splits["eligible"]

    comparison = json.loads((experiment / "metrics" / "comparison_table.json").read_text(encoding="utf-8"))
    model_names = {row["model"] for row in comparison}
    assert {"random_forest", "logistic_regression", "majority_baseline"} <= model_names
    for row in comparison:
        assert row["rows"] > 0

    schema = json.loads((experiment / "feature_schema.json").read_text(encoding="utf-8"))
    feature_names = [row["name"] for row in schema["features"]]
    model = load_model(experiment / "models" / "random_forest.joblib")
    assert list(model.feature_names) == feature_names

    features = build_features(loaded, config.features)
    sample = features.iloc[[0, 100, 500]]
    predictions = model.predict_proba(sample)
    assert set(predictions["predicted_class"]) <= {BUY, SELL}
    np.testing.assert_allclose(
        predictions["buy_probability"] + predictions["sell_probability"], 1.0
    )

    # A second run into the same directory must fail loudly, never overwrite.
    with pytest.raises(FileExistsError):
        run_training(paths, config)
