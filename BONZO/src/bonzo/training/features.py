"""Causal feature engineering for the BONZO binary training system.

Every feature is computed from information available at the close of the candle
being described.  The builder never shifts future values backwards, never uses
a pivot before its confirmation timestamp, and never reads the target label.

Feature groups are deliberately modular:

* price action and candle geometry;
* ATR / volatility;
* confirmed pivot market structure (primary structure source);
* the existing ATR structural series (secondary structural context);
* session and time-of-day;
* data-quality flags that are known at prediction time.

Future extensions can add a new group without touching the label or split code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import FeatureConfig

BUY = "BUY"
SELL = "SELL"
LABELS = (SELL, BUY)

HIGH_CLASS_MAP = {"HH": 2.0, "LH": -2.0, "EQH": 0.0}
LOW_CLASS_MAP = {"HL": 2.0, "LL": -2.0, "EQL": 0.0}
TREND_MAP = {
    "BULLISH": 1.0,
    "BEARISH": -1.0,
    "TRANSITIONAL": 0.0,
    "UNDETERMINED": np.nan,
}

_PIVOT_SESSIONS = (
    ("session_asia", 0, 7),
    ("session_london", 7, 12),
    ("session_overlap", 12, 16),
    ("session_new_york", 16, 21),
    ("session_off_hours", 21, 24),
)


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    group: str
    description: str


def _safe_div(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    out = np.full(numerator.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0)
    np.divide(numerator, denominator, out=out, where=mask)
    return out


def _rolling(series: pd.Series, window: int, how: str) -> pd.Series:
    roll = series.rolling(window=int(window), min_periods=int(window))
    if how == "mean":
        return roll.mean()
    if how == "std":
        return roll.std(ddof=0)
    if how == "sum":
        return roll.sum()
    if how == "median":
        return roll.median()
    raise ValueError(f"unsupported rolling operation: {how}")


def _pct_change(series: pd.Series, periods: int) -> pd.Series:
    return series / series.shift(int(periods)) - 1.0


def _streaks(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return trailing up/down streak lengths ending at each candle."""

    n = direction.size
    up = np.zeros(n, dtype=np.int32)
    down = np.zeros(n, dtype=np.int32)
    for i in range(n):
        value = direction[i]
        if value > 0:
            up[i] = (up[i - 1] if i else 0) + 1
        elif value < 0:
            down[i] = (down[i - 1] if i else 0) + 1
    return up, down


def _bars_since(event: np.ndarray) -> np.ndarray:
    index = np.arange(event.size, dtype=np.float64)
    last = pd.Series(np.where(event, index, np.nan)).ffill().to_numpy()
    return index - last


def _last_value(event: np.ndarray, values: np.ndarray) -> np.ndarray:
    return (
        pd.Series(np.where(event, values, np.nan))
        .ffill()
        .to_numpy(dtype=np.float64)
    )


def _last_label(
    event: np.ndarray, labels: np.ndarray, mapping: Mapping[str, float]
) -> np.ndarray:
    encoded = np.full(labels.size, np.nan, dtype=np.float64)
    mask = event & (labels != "")
    for key, value in mapping.items():
        encoded[mask & (labels == key)] = value
    return pd.Series(encoded).ffill().to_numpy(dtype=np.float64)


def _string_array(series: pd.Series) -> np.ndarray:
    return series.astype(object).where(series.notna(), "").astype(str).to_numpy()


def _numeric(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


def _trend_encode(values: np.ndarray) -> np.ndarray:
    encoded = np.full(values.size, np.nan, dtype=np.float64)
    for key, value in TREND_MAP.items():
        encoded[values == key] = value
    return encoded


def feature_schema(config: FeatureConfig | None = None) -> tuple[FeatureDefinition, ...]:
    """Return the exact ordered feature list and human-readable definitions."""

    cfg = config or FeatureConfig()
    items: list[FeatureDefinition] = []

    def add(name: str, group: str, description: str) -> None:
        items.append(FeatureDefinition(name, group, description))

    add("return_1", "price", "Close-to-close simple return over one candle.")
    add("log_return_1", "price", "Close-to-close log return over one candle.")
    add("body", "price", "Close minus open in price units.")
    add("body_abs", "price", "Absolute candle body in price units.")
    add("body_ratio", "price", "Body divided by candle range.")
    add("upper_wick", "price", "High minus max(open, close).")
    add("lower_wick", "price", "Min(open, close) minus low.")
    add("range", "price", "High minus low.")
    add("range_ratio", "price", "Candle range divided by close.")
    add("close_location", "price", "(Close - low) / range, in [0, 1].")
    add("direction", "price", "Sign of the candle body: -1, 0 or +1.")
    for window in cfg.volatility_windows:
        add(
            f"rolling_volatility_{window}",
            "price",
            f"Population standard deviation of one-candle log returns over {window} candles.",
        )
    for window in cfg.range_windows:
        add(
            f"rolling_range_mean_{window}",
            "price",
            f"Mean candle range over {window} candles.",
        )
    for window in cfg.momentum_windows:
        add(
            f"momentum_{window}",
            "price",
            f"Simple return over {window} candles.",
        )
    for window in cfg.rolling_windows:
        add(
            f"close_zscore_{window}",
            "price",
            f"Close minus its {window}-candle mean, divided by its {window}-candle standard deviation.",
        )
    if cfg.include_streaks:
        add("up_streak", "price", "Consecutive bullish candles ending at this candle.")
        add(
            "down_streak",
            "price",
            "Consecutive bearish candles ending at this candle.",
        )
        add(
            "signed_streak",
            "price",
            "Up streak minus down streak at this candle.",
        )
        add(
            "trend_persistence_24",
            "price",
            "Mean candle direction over 24 candles.",
        )
    add(
        "volume_ratio_24",
        "price",
        "Volume divided by the trailing 24-candle mean volume.",
    )

    add("atr", "atr", f"ATR value from the configured column ({cfg.atr_column}).")
    add("atr_ratio", "atr", "ATR divided by close.")
    add("atr_range", "atr", "Candle range divided by ATR.")
    add("atr_body", "atr", "Absolute body divided by ATR.")
    add("atr_upper_wick", "atr", "Upper wick divided by ATR.")
    add("atr_lower_wick", "atr", "Lower wick divided by ATR.")
    add("atr_change_12", "atr", "ATR percentage change over 12 candles.")
    add("atr_change_48", "atr", "ATR percentage change over 48 candles.")
    add(
        "atr_regime_288",
        "atr",
        "ATR divided by its trailing 288-candle mean, minus one.",
    )
    add("range_expansion_12", "atr", "Range divided by its 12-candle mean.")
    add("range_expansion_48", "atr", "Range divided by its 48-candle mean.")

    add(
        "struct_trend",
        "structure",
        "Latest confirmed pivot structural trend encoded BULLISH=1, BEARISH=-1, TRANSITIONAL=0.",
    )
    add(
        "struct_last_high",
        "structure",
        "Latest confirmed accepted pivot high price, forward-filled from confirmation.",
    )
    add(
        "struct_last_low",
        "structure",
        "Latest confirmed accepted pivot low price, forward-filled from confirmation.",
    )
    add(
        "struct_dist_high_atr",
        "structure",
        "(Latest confirmed pivot high - close) / ATR.",
    )
    add(
        "struct_dist_low_atr",
        "structure",
        "(Close - latest confirmed pivot low) / ATR.",
    )
    add(
        "struct_high_class",
        "structure",
        "Latest confirmed high class encoded HH=2, LH=-2, EQH=0.",
    )
    add(
        "struct_low_class",
        "structure",
        "Latest confirmed low class encoded HL=2, LL=-2, EQL=0.",
    )
    add(
        "struct_bars_since_high",
        "structure",
        "Completed candles since the latest confirmed pivot high.",
    )
    add(
        "struct_bars_since_low",
        "structure",
        "Completed candles since the latest confirmed pivot low.",
    )
    add(
        "struct_bars_since_any",
        "structure",
        "Completed candles since the latest confirmed structural pivot.",
    )
    add(
        "struct_confirmed_count",
        "structure",
        "Published count of accepted structural pivots.",
    )
    add(
        "struct_is_event",
        "structure",
        "1 when a structural pivot is published on this candle, otherwise 0.",
    )
    add(
        "struct_trend_transition",
        "structure",
        "1 when the structural trend changed on this confirmation candle.",
    )
    add(
        "struct_dual_pivot",
        "structure",
        "1 when this candle confirmed a dual high/low pivot.",
    )
    for window in cfg.structure_windows:
        add(
            f"struct_raw_count_{window}",
            "structure",
            f"Sum of raw pivot confirmations over {window} candles.",
        )
        add(
            f"struct_trend_persistence_{window}",
            "structure",
            f"Mean encoded structural trend over {window} candles.",
        )

    if cfg.include_atr_structure:
        add(
            "atr_structure_trend",
            "atr_structure",
            "Latest ATR structural trend encoded BULLISH=1, BEARISH=-1, TRANSITIONAL=0.",
        )
        add(
            "atr_structure_confirmed_count",
            "atr_structure",
            "Published ATR confirmed-swing count.",
        )
        add(
            "atr_bars_since_swing",
            "atr_structure",
            "Completed candles since the latest ATR swing confirmation.",
        )
        add(
            "atr_structure_last_high",
            "atr_structure",
            "Latest ATR swing high price from its confirmation bar.",
        )
        add(
            "atr_structure_last_low",
            "atr_structure",
            "Latest ATR swing low price from its confirmation bar.",
        )
        add(
            "atr_structure_dist_high_atr",
            "atr_structure",
            "(Latest ATR swing high - close) / ATR.",
        )
        add(
            "atr_structure_dist_low_atr",
            "atr_structure",
            "(Close - latest ATR swing low) / ATR.",
        )

    if cfg.include_session:
        add("hour_sin", "session", "Sine encoding of UTC hour.")
        add("hour_cos", "session", "Cosine encoding of UTC hour.")
        add("minute_of_day_sin", "session", "Sine encoding of UTC minute of day.")
        add("minute_of_day_cos", "session", "Cosine encoding of UTC minute of day.")
        add("day_of_week_sin", "session", "Sine encoding of UTC weekday.")
        add("day_of_week_cos", "session", "Cosine encoding of UTC weekday.")
        for name, start, end in _PIVOT_SESSIONS:
            add(
                name,
                "session",
                f"1 when the UTC hour is in [{start:02d}:00, {end:02d}:00).",
            )

    add(
        "gap_before_flag",
        "quality",
        "1 when the previous source candle is separated by a timestamp gap.",
    )

    seen: set[str] = set()
    for item in items:
        if item.name in seen:
            raise RuntimeError(f"duplicate feature name: {item.name}")
        seen.add(item.name)
    return tuple(items)


def build_features(
    frame: pd.DataFrame, config: FeatureConfig | None = None
) -> pd.DataFrame:
    """Build the causal feature matrix for every row of ``frame``.

    The returned frame has exactly the columns in :func:`feature_schema` and the
    same index as the input.  Rows before a rolling window is complete contain
    ``NaN``; the model pipeline fits a train-only imputer.
    """

    cfg = config or FeatureConfig()
    required = {
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        cfg.atr_column,
        "struct_published",
        "struct_pivot_type",
        "struct_classification",
        "struct_swing_price",
        "struct_trend",
        "struct_trend_transition",
        "struct_confirmed_count",
        "struct_raw_pivot_count",
        "struct_dual_pivot",
        "struct_gap_before",
    }
    if cfg.include_atr_structure:
        required.update(
            {
                "atr_trend",
                "atr_swing_type",
                "atr_swing_price",
                "atr_confirmed_swing_count",
                "atr_swing_extreme_index",
            }
        )
    missing = sorted(name for name in required if name not in frame.columns)
    if missing:
        raise ValueError(
            "feature frame is missing required column(s): " + ", ".join(missing)
        )
    if frame.empty:
        return pd.DataFrame(
            {item.name: pd.Series(dtype="float64") for item in feature_schema(cfg)}
        )

    out: dict[str, np.ndarray] = {}

    def add(name: str, values: Any) -> None:
        values = np.asarray(values, dtype=np.float64)
        values = np.where(np.isfinite(values), values, np.nan)
        out[name] = values

    open_ = _numeric(frame["open"])
    high = _numeric(frame["high"])
    low = _numeric(frame["low"])
    close = _numeric(frame["close"])
    volume = _numeric(frame["volume"])
    atr = _numeric(frame[cfg.atr_column])

    close_series = pd.Series(close, index=frame.index)
    range_ = high - low
    body = close - open_
    upper_wick = high - np.maximum(open_, close)
    lower_wick = np.minimum(open_, close) - low
    direction = np.sign(body)

    add("return_1", _pct_change(close_series, 1).to_numpy())
    add(
        "log_return_1",
        np.log(np.clip(close, 1e-12, None) / np.clip(close_series.shift(1), 1e-12, None)),
    )
    add("body", body)
    add("body_abs", np.abs(body))
    add("body_ratio", _safe_div(body, range_))
    add("upper_wick", upper_wick)
    add("lower_wick", lower_wick)
    add("range", range_)
    add("range_ratio", _safe_div(range_, close))
    add("close_location", _safe_div(close - low, range_))
    add("direction", direction)

    log_return = pd.Series(
        np.log(np.clip(close, 1e-12, None) / np.clip(close_series.shift(1), 1e-12, None)),
        index=frame.index,
    )
    for window in cfg.volatility_windows:
        add(
            f"rolling_volatility_{window}",
            _rolling(log_return, window, "std").to_numpy(),
        )
    range_series = pd.Series(range_, index=frame.index)
    for window in cfg.range_windows:
        add(
            f"rolling_range_mean_{window}",
            _rolling(range_series, window, "mean").to_numpy(),
        )
    for window in cfg.momentum_windows:
        add(
            f"momentum_{window}",
            _pct_change(close_series, window).to_numpy(),
        )
    for window in cfg.rolling_windows:
        window_mean = _rolling(close_series, window, "mean").to_numpy()
        window_std = _rolling(close_series, window, "std").to_numpy()
        add(
            f"close_zscore_{window}",
            _safe_div(close - window_mean, window_std),
        )

    if cfg.include_streaks:
        up, down = _streaks(direction)
        add("up_streak", up)
        add("down_streak", down)
        add("signed_streak", up.astype(np.float64) - down.astype(np.float64))
        add(
            "trend_persistence_24",
            _rolling(pd.Series(direction, index=frame.index), 24, "mean").to_numpy(),
        )

    volume_series = pd.Series(volume, index=frame.index)
    add(
        "volume_ratio_24",
        _safe_div(volume, _rolling(volume_series, 24, "mean").to_numpy()),
    )

    add("atr", atr)
    add("atr_ratio", _safe_div(atr, close))
    add("atr_range", _safe_div(range_, atr))
    add("atr_body", _safe_div(np.abs(body), atr))
    add("atr_upper_wick", _safe_div(upper_wick, atr))
    add("atr_lower_wick", _safe_div(lower_wick, atr))
    atr_series = pd.Series(atr, index=frame.index)
    add("atr_change_12", _pct_change(atr_series, 12).to_numpy())
    add("atr_change_48", _pct_change(atr_series, 48).to_numpy())
    add(
        "atr_regime_288",
        _safe_div(atr, _rolling(atr_series, 288, "mean").to_numpy()) - 1.0,
    )
    add(
        "range_expansion_12",
        _safe_div(range_, _rolling(range_series, 12, "mean").to_numpy()),
    )
    add(
        "range_expansion_48",
        _safe_div(range_, _rolling(range_series, 48, "mean").to_numpy()),
    )

    published = frame["struct_published"].astype(bool).to_numpy()
    pivot_type = _string_array(frame["struct_pivot_type"])
    pivot_class = _string_array(frame["struct_classification"])
    pivot_price = _numeric(frame["struct_swing_price"])
    struct_trend = _string_array(frame["struct_trend"])
    high_event = published & (pivot_type == "HIGH")
    low_event = published & (pivot_type == "LOW")

    last_high = _last_value(high_event, pivot_price)
    last_low = _last_value(low_event, pivot_price)
    add("struct_trend", _trend_encode(struct_trend))
    add("struct_last_high", last_high)
    add("struct_last_low", last_low)
    add("struct_dist_high_atr", _safe_div(last_high - close, atr))
    add("struct_dist_low_atr", _safe_div(close - last_low, atr))
    add("struct_high_class", _last_label(high_event, pivot_class, HIGH_CLASS_MAP))
    add("struct_low_class", _last_label(low_event, pivot_class, LOW_CLASS_MAP))
    add("struct_bars_since_high", _bars_since(high_event))
    add("struct_bars_since_low", _bars_since(low_event))
    add("struct_bars_since_any", _bars_since(published))
    add("struct_confirmed_count", _numeric(frame["struct_confirmed_count"]))
    add("struct_is_event", published.astype(np.float64))
    add(
        "struct_trend_transition",
        frame["struct_trend_transition"].astype(bool).to_numpy(dtype=np.float64),
    )
    add(
        "struct_dual_pivot",
        frame["struct_dual_pivot"].astype(bool).to_numpy(dtype=np.float64),
    )
    raw_count = _numeric(frame["struct_raw_pivot_count"])
    encoded_trend = _trend_encode(struct_trend)
    for window in cfg.structure_windows:
        add(
            f"struct_raw_count_{window}",
            _rolling(pd.Series(raw_count, index=frame.index), window, "sum").to_numpy(),
        )
        add(
            f"struct_trend_persistence_{window}",
            _rolling(pd.Series(encoded_trend, index=frame.index), window, "mean").to_numpy(),
        )

    if cfg.include_atr_structure:
        atr_published = _string_array(frame["atr_swing_type"]) != ""
        atr_type = _string_array(frame["atr_swing_type"])
        atr_price = _numeric(frame["atr_swing_price"])
        atr_swing_high = atr_published & (atr_type == "HIGH")
        atr_swing_low = atr_published & (atr_type == "LOW")
        atr_last_high = _last_value(atr_swing_high, atr_price)
        atr_last_low = _last_value(atr_swing_low, atr_price)
        add("atr_structure_trend", _trend_encode(_string_array(frame["atr_trend"])))
        add(
            "atr_structure_confirmed_count",
            _numeric(frame["atr_confirmed_swing_count"]),
        )
        add("atr_bars_since_swing", _bars_since(atr_published))
        add("atr_structure_last_high", atr_last_high)
        add("atr_structure_last_low", atr_last_low)
        add("atr_structure_dist_high_atr", _safe_div(atr_last_high - close, atr))
        add("atr_structure_dist_low_atr", _safe_div(close - atr_last_low, atr))

    if cfg.include_session:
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
        for name, start, end in _PIVOT_SESSIONS:
            add(name, ((hour >= start) & (hour < end)).astype(np.float64))

    add(
        "gap_before_flag",
        frame["struct_gap_before"].astype(bool).to_numpy(dtype=np.float64),
    )

    expected = [item.name for item in feature_schema(cfg)]
    if list(out) != expected:
        missing_names = [name for name in expected if name not in out]
        extra_names = [name for name in out if name not in expected]
        raise RuntimeError(
            "feature builder/schema mismatch; "
            f"missing={missing_names}, extra={extra_names}"
        )
    return pd.DataFrame(out, index=frame.index)


def feature_schema_dict(config: FeatureConfig | None = None) -> list[dict[str, str]]:
    return [
        {"name": item.name, "group": item.group, "description": item.description}
        for item in feature_schema(config)
    ]
