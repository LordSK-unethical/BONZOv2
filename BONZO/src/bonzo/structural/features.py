"""Causal feature engineering for structural-leg prediction.

The feature set is deliberately rebuilt instead of copied from the legacy
74-feature binary configuration because:

* every legacy ``struct_*`` feature derives from the retroactively published
  per-candle structural series (a confirmed look-ahead defect);
* several legacy features are absolute price levels or absolute ranges, which
  are strongly non-stationary across the 20+ year XAUUSD history;
* the new objective needs leg-relative features (leg age, progress toward the
  expected destination, retracement, same-type run context) that the legacy
  configuration does not contain.

Scale-free price, volatility and session features are retained.  The ATR
structural series is retained where it is causal and scale-free (trend,
bars-since-swing and ATR-normalised distances); absolute ATR swing levels and
the cumulative confirmed-swing count are omitted for the same stationarity
reason.  Every feature is computed from OHLCV/ATR at or before the candle, or
from pivots whose confirmation bar is at or before the candle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from bonzo.training.config import FeatureConfig
from bonzo.training.features import (
    _bars_since,
    _numeric,
    _pct_change,
    _rolling,
    _safe_div,
    _streaks,
    _string_array,
    _trend_encode,
    _last_value,
)

from .labels import build_causal_state

#: Causal structural columns that are allowed into the model.  Absolute price
#: levels and cumulative counters are intentionally excluded; distances and
#: normalised progress carry the same structural information without the
#: non-stationarity of raw levels.
CAUSAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "causal_last_pivot_type_code",
    "causal_last_pivot_class_code",
    "causal_last_high_class_code",
    "causal_last_low_class_code",
    "causal_prev_pivot_type_code",
    "causal_prev_pivot_class_code",
    "causal_expected_code",
    "causal_structure_available",
    "causal_same_type_as_prev",
    "causal_run_length",
    "causal_run_is_high",
    "causal_run_extreme_vs_prev_atr",
    "causal_leg_age",
    "causal_leg_age_vs_past_interval",
    "causal_bars_since_last_high",
    "causal_bars_since_last_low",
    "causal_leg_direction",
    "causal_progress_atr",
    "causal_progress_fraction",
    "causal_excursion_up_atr",
    "causal_excursion_down_atr",
    "causal_dist_high_atr",
    "causal_dist_low_atr",
)

_SESSION_DEFINITIONS = (
    ("session_asia", 0, 7),
    ("session_london", 7, 12),
    ("session_overlap", 12, 16),
    ("session_new_york", 16, 21),
    ("session_off_hours", 21, 24),
)


@dataclass(frozen=True)
class StructuralFeatureDefinition:
    name: str
    family: str
    description: str
    causal_basis: str


def _definition(name: str, family: str, description: str, basis: str) -> StructuralFeatureDefinition:
    return StructuralFeatureDefinition(name, family, description, basis)


def market_feature_schema(config: FeatureConfig | None = None) -> tuple[StructuralFeatureDefinition, ...]:
    """Return the price / volatility / session / ATR-structure feature list."""

    cfg = config or FeatureConfig()
    items: list[StructuralFeatureDefinition] = []

    def add(name: str, family: str, description: str, basis: str) -> None:
        items.append(_definition(name, family, description, basis))

    add("return_1", "price", "Close-to-close simple return over one candle.", "Past and current OHLC only.")
    add("log_return_1", "price", "Close-to-close log return over one candle.", "Past and current OHLC only.")
    add("body_ratio", "price", "Candle body divided by candle range.", "Current candle OHLC.")
    add("range_ratio", "price", "Candle range divided by close.", "Current candle OHLC.")
    add("close_location", "price", "(Close - low) / range.", "Current candle OHLC.")
    add("direction", "price", "Sign of the candle body.", "Current candle OHLC.")
    for window in cfg.volatility_windows:
        add(
            f"rolling_volatility_{window}",
            "price",
            f"Population standard deviation of one-candle log returns over {window} candles.",
            "Rolling window ending at the current candle.",
        )
    for window in cfg.momentum_windows:
        add(
            f"momentum_{window}",
            "price",
            f"Simple return over {window} candles.",
            "Rolling window ending at the current candle.",
        )
    for window in cfg.rolling_windows:
        add(
            f"close_zscore_{window}",
            "price",
            f"Close minus its {window}-candle mean, divided by its {window}-candle standard deviation.",
            "Rolling window ending at the current candle.",
        )
    if cfg.include_streaks:
        add("up_streak", "price", "Consecutive bullish candles ending here.", "Past and current candles.")
        add("down_streak", "price", "Consecutive bearish candles ending here.", "Past and current candles.")
        add("signed_streak", "price", "Up streak minus down streak.", "Past and current candles.")
        add("trend_persistence_24", "price", "Mean candle direction over 24 candles.", "Rolling window ending here.")
    add("volume_ratio_24", "price", "Volume divided by its trailing 24-candle mean.", "Rolling window ending here.")

    add("atr_ratio", "atr", "ATR divided by close.", "ATR at or before the current candle.")
    add("atr_range", "atr", "Candle range divided by ATR.", "Current candle and ATR.")
    add("atr_body", "atr", "Absolute body divided by ATR.", "Current candle and ATR.")
    add("atr_upper_wick", "atr", "Upper wick divided by ATR.", "Current candle and ATR.")
    add("atr_lower_wick", "atr", "Lower wick divided by ATR.", "Current candle and ATR.")
    add("atr_change_12", "atr", "ATR percentage change over 12 candles.", "Trailing ATR window.")
    add("atr_change_48", "atr", "ATR percentage change over 48 candles.", "Trailing ATR window.")
    add("atr_regime_288", "atr", "ATR divided by its trailing 288-candle mean, minus one.", "Trailing ATR window.")
    add("range_expansion_12", "atr", "Range divided by its 12-candle mean.", "Trailing range window.")
    add("range_expansion_48", "atr", "Range divided by its 48-candle mean.", "Trailing range window.")

    if cfg.include_atr_structure:
        add("atr_structure_trend", "atr_structure", "Latest published ATR structural trend encoded BULLISH=1, BEARISH=-1, TRANSITIONAL=0.", "ATR swing artefact published on its confirmation bar.")
        add("atr_bars_since_swing", "atr_structure", "Completed candles since the latest ATR swing confirmation.", "ATR swing confirmation bar.")
        add("atr_structure_dist_high_atr", "atr_structure", "(Latest ATR swing high - close) / ATR.", "ATR swing high published on its confirmation bar.")
        add("atr_structure_dist_low_atr", "atr_structure", "(Close - latest ATR swing low) / ATR.", "ATR swing low published on its confirmation bar.")

    if cfg.include_session:
        add("hour_sin", "session", "Sine encoding of UTC hour.", "Current timestamp.")
        add("hour_cos", "session", "Cosine encoding of UTC hour.", "Current timestamp.")
        add("minute_of_day_sin", "session", "Sine encoding of UTC minute of day.", "Current timestamp.")
        add("minute_of_day_cos", "session", "Cosine encoding of UTC minute of day.", "Current timestamp.")
        add("day_of_week_sin", "session", "Sine encoding of UTC weekday.", "Current timestamp.")
        add("day_of_week_cos", "session", "Cosine encoding of UTC weekday.", "Current timestamp.")
        for name, start, end in _SESSION_DEFINITIONS:
            add(name, "session", f"1 when the UTC hour is in [{start:02d}:00, {end:02d}:00).", "Current timestamp.")

    add(
        "gap_before_flag",
        "quality",
        "1 when the previous source candle is separated by a timestamp gap.",
        "Current and previous timestamps only.",
    )

    seen: set[str] = set()
    for item in items:
        if item.name in seen:
            raise RuntimeError(f"duplicate feature name: {item.name}")
        seen.add(item.name)
    return tuple(items)


def causal_feature_schema() -> tuple[StructuralFeatureDefinition, ...]:
    """Return the confirmation-timestamped structural feature list."""

    descriptions = {
        "causal_last_pivot_type_code": ("structure", "Latest confirmed pivot type: HIGH=+1, LOW=-1."),
        "causal_last_pivot_class_code": ("structure", "Latest confirmed pivot class: HH=2, HL=1, LH=-1, LL=-2, EQ=0."),
        "causal_last_high_class_code": ("structure", "Latest confirmed high class encoded HH=2, LH=-1, EQH=0."),
        "causal_last_low_class_code": ("structure", "Latest confirmed low class encoded HL=1, LL=-2, EQL=0."),
        "causal_prev_pivot_type_code": ("structure", "Pivot type before the latest confirmed pivot."),
        "causal_prev_pivot_class_code": ("structure", "Class of the pivot before the latest confirmed pivot."),
        "causal_expected_code": ("structure", "Expected destination class implied by the latest confirmed pivot."),
        "causal_structure_available": ("structure", "1 after the first non-dual pivot has confirmed."),
        "causal_same_type_as_prev": ("structure", "1 when the last two confirmed pivots have the same type."),
        "causal_run_length": ("structure", "Length of the current same-type confirmation run."),
        "causal_run_is_high": ("structure", "1 when the current confirmation run is a high run."),
        "causal_run_extreme_vs_prev_atr": ("structure", "How much more extreme the current run is than the previous same-type pivot, in ATR."),
        "causal_leg_age": ("structure", "Completed candles since the latest confirmed pivot."),
        "causal_leg_age_vs_past_interval": ("structure", "Leg age divided by the median past interval between pivot confirmations."),
        "causal_bars_since_last_high": ("structure", "Completed candles since the latest confirmed high."),
        "causal_bars_since_last_low": ("structure", "Completed candles since the latest confirmed low."),
        "causal_leg_direction": ("structure", "Expected leg direction: +1 after a low (expect high), -1 after a high (expect low)."),
        "causal_progress_atr": ("structure", "Price displacement since the leg origin in the expected direction, in ATR."),
        "causal_progress_fraction": ("structure", "Expected-direction excursion divided by total excursion since the origin."),
        "causal_excursion_up_atr": ("structure", "Maximum favourable upward excursion since the origin, in ATR."),
        "causal_excursion_down_atr": ("structure", "Maximum adverse downward excursion since the origin, in ATR."),
        "causal_dist_high_atr": ("structure", "(Latest confirmed high - close) / ATR."),
        "causal_dist_low_atr": ("structure", "(Close - latest confirmed low) / ATR."),
    }
    return tuple(
        _definition(
            name,
            descriptions[name][0],
            descriptions[name][1],
            "Recorded on the confirmation bar of a raw non-dual pivot and forward-filled; never published retroactively.",
        )
        for name in CAUSAL_FEATURE_COLUMNS
    )


def _build_market_features(
    frame: pd.DataFrame, config: FeatureConfig
) -> pd.DataFrame:
    required = {
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        config.atr_column,
    }
    if config.include_atr_structure:
        required.update(
            {
                "atr_trend",
                "atr_swing_type",
                "atr_swing_price",
            }
        )
    missing = sorted(name for name in required if name not in frame.columns)
    if missing:
        raise ValueError(
            "market feature frame is missing required column(s): "
            + ", ".join(missing)
        )

    out: dict[str, np.ndarray] = {}

    def add(name: str, values: Any) -> None:
        array = np.asarray(values, dtype=np.float64)
        out[name] = np.where(np.isfinite(array), array, np.nan)

    open_ = _numeric(frame["open"])
    high = _numeric(frame["high"])
    low = _numeric(frame["low"])
    close = _numeric(frame["close"])
    volume = _numeric(frame["volume"])
    atr = _numeric(frame[config.atr_column])
    close_series = pd.Series(close, index=frame.index)
    range_ = high - low
    body = close - open_
    upper_wick = high - np.maximum(open_, close)
    lower_wick = np.minimum(open_, close) - low
    direction = np.sign(body)

    add("return_1", _pct_change(close_series, 1).to_numpy())
    log_return = pd.Series(
        np.log(np.clip(close, 1e-12, None) / np.clip(close_series.shift(1), 1e-12, None)),
        index=frame.index,
    )
    add("log_return_1", log_return.to_numpy())
    add("body_ratio", _safe_div(body, range_))
    add("range_ratio", _safe_div(range_, close))
    add("close_location", _safe_div(close - low, range_))
    add("direction", direction)

    for window in config.volatility_windows:
        add(f"rolling_volatility_{window}", _rolling(log_return, window, "std").to_numpy())
    for window in config.momentum_windows:
        add(f"momentum_{window}", _pct_change(close_series, window).to_numpy())
    for window in config.rolling_windows:
        window_mean = _rolling(close_series, window, "mean").to_numpy()
        window_std = _rolling(close_series, window, "std").to_numpy()
        add(f"close_zscore_{window}", _safe_div(close - window_mean, window_std))
    if config.include_streaks:
        up, down = _streaks(direction)
        add("up_streak", up)
        add("down_streak", down)
        add("signed_streak", up.astype(np.float64) - down.astype(np.float64))
        add(
            "trend_persistence_24",
            _rolling(pd.Series(direction, index=frame.index), 24, "mean").to_numpy(),
        )
    add(
        "volume_ratio_24",
        _safe_div(volume, _rolling(pd.Series(volume, index=frame.index), 24, "mean").to_numpy()),
    )

    add("atr_ratio", _safe_div(atr, close))
    add("atr_range", _safe_div(range_, atr))
    add("atr_body", _safe_div(np.abs(body), atr))
    add("atr_upper_wick", _safe_div(upper_wick, atr))
    add("atr_lower_wick", _safe_div(lower_wick, atr))
    atr_series = pd.Series(atr, index=frame.index)
    add("atr_change_12", _pct_change(atr_series, 12).to_numpy())
    add("atr_change_48", _pct_change(atr_series, 48).to_numpy())
    add("atr_regime_288", _safe_div(atr, _rolling(atr_series, 288, "mean").to_numpy()) - 1.0)
    range_series = pd.Series(range_, index=frame.index)
    add("range_expansion_12", _safe_div(range_, _rolling(range_series, 12, "mean").to_numpy()))
    add("range_expansion_48", _safe_div(range_, _rolling(range_series, 48, "mean").to_numpy()))

    if config.include_atr_structure:
        published = _string_array(frame["atr_swing_type"]) != ""
        swing_type = _string_array(frame["atr_swing_type"])
        swing_price = _numeric(frame["atr_swing_price"])
        high_event = published & (swing_type == "HIGH")
        low_event = published & (swing_type == "LOW")
        last_high = _last_value(high_event, swing_price)
        last_low = _last_value(low_event, swing_price)
        add("atr_structure_trend", _trend_encode(_string_array(frame["atr_trend"])))
        add("atr_bars_since_swing", _bars_since(published))
        add("atr_structure_dist_high_atr", _safe_div(last_high - close, atr))
        add("atr_structure_dist_low_atr", _safe_div(close - last_low, atr))

    if config.include_session:
        timestamps = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
        hour = timestamps.hour.to_numpy(dtype=np.float64)
        minute_of_day = (
            timestamps.hour.to_numpy(dtype=np.float64) * 60.0
            + timestamps.minute.to_numpy(dtype=np.float64)
        )
        weekday = timestamps.day_of_week.to_numpy(dtype=np.float64)
        add("hour_sin", np.sin(2 * np.pi * hour / 24.0))
        add("hour_cos", np.cos(2 * np.pi * hour / 24.0))
        add("minute_of_day_sin", np.sin(2 * np.pi * minute_of_day / 1440.0))
        add("minute_of_day_cos", np.cos(2 * np.pi * minute_of_day / 1440.0))
        add("day_of_week_sin", np.sin(2 * np.pi * weekday / 7.0))
        add("day_of_week_cos", np.cos(2 * np.pi * weekday / 7.0))
        for name, start, end in _SESSION_DEFINITIONS:
            add(name, ((hour >= start) & (hour < end)).astype(np.float64))

    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    step_ms = 5 * 60_000
    deltas = timestamps.to_numpy(dtype="datetime64[ms]").astype(np.int64)
    gap_before = np.zeros(len(frame), dtype=bool)
    if len(frame) > 1:
        gap_before[1:] = np.diff(deltas) != step_ms
    add("gap_before_flag", gap_before)

    expected = [item.name for item in market_feature_schema(config)]
    if list(out) != expected:
        raise RuntimeError(
            "market feature builder/schema mismatch; "
            f"missing={[n for n in expected if n not in out]}, "
            f"extra={[n for n in out if n not in expected]}"
        )
    return pd.DataFrame(out, index=frame.index)


def build_structural_features(
    frame: pd.DataFrame,
    raw_pivots: pd.DataFrame,
    config: FeatureConfig | None = None,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Return ``(features, manifest)`` for the structural-leg model.

    The returned matrix contains only causal, scale-free or normalised inputs.
    Label, audit and leg metadata columns are never included.
    """

    cfg = config or FeatureConfig()
    market = _build_market_features(frame, cfg)
    causal = build_causal_state(frame, raw_pivots).features
    missing = [name for name in CAUSAL_FEATURE_COLUMNS if name not in causal.columns]
    if missing:
        raise RuntimeError(
            "causal state is missing feature(s): " + ", ".join(missing)
        )

    features = market.copy()
    for name in CAUSAL_FEATURE_COLUMNS:
        features[name] = causal[name].to_numpy()

    # Momentum aligned with the expected leg direction.  This is the only
    # interaction feature and it is derived exclusively from causal inputs.
    leg_direction = causal["causal_leg_direction"].to_numpy(dtype=np.float64)
    for window in cfg.momentum_windows:
        name = f"causal_momentum_alignment_{window}"
        features[name] = leg_direction * market[f"momentum_{window}"].to_numpy()

    manifest = [
        {
            "name": item.name,
            "family": item.family,
            "description": item.description,
            "causal_basis": item.causal_basis,
        }
        for item in market_feature_schema(cfg)
    ]
    manifest.extend(
        {
            "name": item.name,
            "family": item.family,
            "description": item.description,
            "causal_basis": item.causal_basis,
        }
        for item in causal_feature_schema()
    )
    for window in cfg.momentum_windows:
        manifest.append(
            {
                "name": f"causal_momentum_alignment_{window}",
                "family": "structure",
                "description": f"Expected leg direction times momentum_{window}.",
                "causal_basis": "Product of two causal inputs; no future information.",
            }
        )

    expected = [item["name"] for item in manifest]
    if list(features.columns) != expected:
        raise RuntimeError(
            "structural feature builder/schema mismatch; "
            f"missing={[n for n in expected if n not in features.columns]}, "
            f"extra={[n for n in features.columns if n not in expected]}"
        )
    forbidden = [
        name
        for name in features.columns
        if name.startswith("struct_")
        or name in {"label", "leg_id", "leg_outcome", "leg_actual_destination"}
    ]
    if forbidden:
        raise RuntimeError(
            "structural feature matrix contains forbidden column(s): "
            + ", ".join(forbidden)
        )
    if not np.isfinite(features.to_numpy(dtype=np.float64)).any():
        raise RuntimeError("structural feature matrix is entirely non-finite")
    return features, manifest
