"""Vectorised batch detection and a causal incremental detector.

A pivot is emitted only when candle ``i + right`` has arrived.  The incremental
detector keeps exactly the window needed for the next candidate, so it can run
forever without retaining the full history.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .config import PivotConfig

PIVOT_HIGH = "HIGH"
PIVOT_LOW = "LOW"
PIVOT_TYPES = (PIVOT_HIGH, PIVOT_LOW)

REQUIRED_COLUMNS = ("timestamp", "open", "high", "low", "close")
RAW_CORE_COLUMNS = (
    "raw_id",
    "pivot_type",
    "pivot_index",
    "pivot_time",
    "pivot_price",
    "pivot_open",
    "pivot_high",
    "pivot_low",
    "pivot_close",
    "pivot_volume",
    "confirm_index",
    "confirm_time",
    "confirm_close",
    "confirmation_delay_bars",
    "confirmation_delay_minutes",
    "dual_pivot",
    "strict_conditions_satisfied",
    "window_all_valid",
)
RAW_STRUCTURAL_COLUMNS = (
    "accepted",
    "structural_sequence",
    "classification",
    "trend",
    "trend_transition",
    "drop_reason",
)
RAW_COLUMNS = RAW_CORE_COLUMNS + RAW_STRUCTURAL_COLUMNS


def to_utc(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    """Parse a timestamp, interpreting a missing timezone as UTC."""

    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("timestamp is missing")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _as_timestamp_array(frame: pd.DataFrame) -> pd.DatetimeIndex:
    ts = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
    if ts.has_duplicates:
        raise ValueError("candles contain duplicate timestamps")
    if not ts.is_monotonic_increasing:
        raise ValueError("candles are not in chronological order")
    return ts


def valid_ohlc_mask(frame: pd.DataFrame) -> np.ndarray:
    """Return True for rows with a structurally valid OHLC candle.

    A pivot window is only evaluated when every candle in it is valid.  This is
    how missing or malformed rows are handled explicitly instead of being
    silently treated as prices.
    """

    o = frame["open"].to_numpy(dtype=np.float64)
    h = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    c = frame["close"].to_numpy(dtype=np.float64)
    finite = np.isfinite(o) & np.isfinite(h) & np.isfinite(low) & np.isfinite(c)
    with np.errstate(invalid="ignore"):
        coherent = (
            finite
            & (h >= low)
            & (h >= o)
            & (h >= c)
            & (low <= o)
            & (low <= c)
        )
    return coherent


def _empty_raw_frame() -> pd.DataFrame:
    data: dict[str, pd.Series] = {}
    for name in RAW_CORE_COLUMNS:
        if name in {"pivot_index", "confirm_index", "confirmation_delay_bars", "raw_id"}:
            data[name] = pd.Series(dtype="int64")
        elif name in {"pivot_price", "pivot_open", "pivot_high", "pivot_low", "pivot_close", "pivot_volume", "confirm_close", "confirmation_delay_minutes"}:
            data[name] = pd.Series(dtype="float64")
        elif name in {"pivot_time", "confirm_time"}:
            data[name] = pd.Series(dtype="datetime64[ms, UTC]")
        elif name in {"dual_pivot", "strict_conditions_satisfied", "window_all_valid"}:
            data[name] = pd.Series(dtype="bool")
        else:
            data[name] = pd.Series(dtype="object")
    return pd.DataFrame(data)[list(RAW_CORE_COLUMNS)]


def detect_raw_pivots(
    frame: pd.DataFrame,
    config: PivotConfig | None = None,
) -> pd.DataFrame:
    """Detect every strict 2L/2R pivot in a full candle frame.

    The returned rows include pivots that will later be excluded from the
    alternating structural sequence (dual candles and less-extreme consecutive
    same-type candidates).  Nothing is discarded at this stage.
    """

    cfg = config or PivotConfig()
    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"candle frame is missing columns: {missing}")

    candles = frame.reset_index(drop=True)
    n = len(candles)
    left, right = int(cfg.left), int(cfg.right)
    if n < left + right + 1:
        return _empty_raw_frame()

    ts = _as_timestamp_array(candles)
    h = candles["high"].to_numpy(dtype=np.float64)
    low = candles["low"].to_numpy(dtype=np.float64)
    o = candles["open"].to_numpy(dtype=np.float64)
    c = candles["close"].to_numpy(dtype=np.float64)
    volume = (
        candles["volume"].to_numpy(dtype=np.float64)
        if "volume" in candles.columns
        else np.zeros(n, dtype=np.float64)
    )
    valid = valid_ohlc_mask(candles)

    candidate_index = np.arange(left, n - right, dtype=np.int64)
    if candidate_index.size == 0:
        return _empty_raw_frame()

    high_ok = np.ones(candidate_index.size, dtype=bool)
    low_ok = np.ones(candidate_index.size, dtype=bool)
    for k in range(1, left + 1):
        high_ok &= h[candidate_index] > h[candidate_index - k]
        low_ok &= low[candidate_index] < low[candidate_index - k]
    for k in range(1, right + 1):
        high_ok &= h[candidate_index] > h[candidate_index + k]
        low_ok &= low[candidate_index] < low[candidate_index + k]

    invalid_prefix = np.concatenate(
        ([0], np.cumsum(~valid, dtype=np.int64))
    )
    window_invalid = (
        invalid_prefix[candidate_index + right + 1]
        - invalid_prefix[candidate_index - left]
    )
    window_valid = window_invalid == 0
    high_ok &= window_valid
    low_ok &= window_valid

    high_index = candidate_index[high_ok]
    low_index = candidate_index[low_ok]
    dual_index = candidate_index[high_ok & low_ok]
    dual_set = set(int(value) for value in dual_index)

    def make_records(indices: np.ndarray, pivot_type: str) -> pd.DataFrame:
        if indices.size == 0:
            return _empty_raw_frame()
        confirm = indices + right
        pivot_time = ts[indices]
        confirm_time = ts[confirm]
        delay_minutes = (
            (confirm_time - pivot_time).total_seconds() / 60.0
        )
        return pd.DataFrame(
            {
                "pivot_type": pivot_type,
                "pivot_index": indices.astype(np.int64),
                "pivot_time": pivot_time,
                "pivot_price": (
                    h[indices] if pivot_type == PIVOT_HIGH else low[indices]
                ),
                "pivot_open": o[indices],
                "pivot_high": h[indices],
                "pivot_low": low[indices],
                "pivot_close": c[indices],
                "pivot_volume": volume[indices],
                "confirm_index": confirm.astype(np.int64),
                "confirm_time": confirm_time,
                "confirm_close": c[confirm],
                "confirmation_delay_bars": np.full(
                    indices.size, right, dtype=np.int64
                ),
                "confirmation_delay_minutes": delay_minutes.astype(np.float64),
                "dual_pivot": np.fromiter(
                    (int(value) in dual_set for value in indices),
                    dtype=bool,
                    count=indices.size,
                ),
                "strict_conditions_satisfied": np.ones(indices.size, dtype=bool),
                "window_all_valid": np.ones(indices.size, dtype=bool),
            }
        )

    high_frame = make_records(high_index, PIVOT_HIGH)
    low_frame = make_records(low_index, PIVOT_LOW)
    combined = pd.concat([high_frame, low_frame], ignore_index=True)
    if combined.empty:
        return _empty_raw_frame()

    combined["_type_rank"] = combined["pivot_type"].map(
        {PIVOT_HIGH: 0, PIVOT_LOW: 1}
    )
    combined = combined.sort_values(
        ["confirm_index", "pivot_index", "_type_rank"], kind="stable"
    ).reset_index(drop=True)
    combined["raw_id"] = np.arange(len(combined), dtype=np.int64)
    return combined[list(RAW_CORE_COLUMNS)]


@dataclass(frozen=True)
class _Bar:
    index: int
    timestamp: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    valid: bool


class PivotStreamDetector:
    """Causal incremental detector for completed M5 candles.

    Feed bars in chronological order with :meth:`add_bar` (or a frame with
    :meth:`add_frame`).  A pivot is returned only once its right-side
    confirmation candles have arrived.  Re-sending the exact last bar is
    ignored; sending a different value for an already-seen timestamp raises an
    error rather than silently repainting history.
    """

    def __init__(self, config: PivotConfig | None = None) -> None:
        self.config = config or PivotConfig()
        self._bars: deque[_Bar] = deque(maxlen=self.config.window_bars)
        self._next_index = 0
        self._emitted = 0
        self._last: _Bar | None = None

    @property
    def bars_seen(self) -> int:
        return self._next_index

    @property
    def emitted(self) -> int:
        return self._emitted

    def add_bar(
        self,
        timestamp: str | datetime | pd.Timestamp,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float = 0.0,
    ) -> list[dict[str, object]]:
        ts = to_utc(timestamp)
        values = tuple(float(value) for value in (open, high, low, close, volume))
        if self._last is not None:
            if ts == self._last.timestamp:
                previous = (
                    self._last.open,
                    self._last.high,
                    self._last.low,
                    self._last.close,
                    self._last.volume,
                )
                if values == previous:
                    return []
                raise ValueError(
                    f"conflicting duplicate candle at {ts.isoformat()}; "
                    "a completed bar cannot be revised by the streaming detector"
                )
            if ts < self._last.timestamp:
                raise ValueError(
                    f"out-of-order candle {ts.isoformat()} after "
                    f"{self._last.timestamp.isoformat()}"
                )

        o, h, low_value, c, v = values
        finite = all(np.isfinite(value) for value in (o, h, low_value, c))
        valid = bool(
            finite
            and h >= low_value
            and h >= o
            and h >= c
            and low_value <= o
            and low_value <= c
        )
        bar = _Bar(self._next_index, ts, o, h, low_value, c, v, valid)
        self._bars.append(bar)
        self._next_index += 1
        self._last = bar

        right = self.config.right
        if len(self._bars) < self.config.window_bars:
            return []

        window = list(self._bars)
        candidate = window[self.config.left]
        if not all(item.valid for item in window):
            return []

        high_ok = all(
            candidate.high > window[self.config.left - k].high
            for k in range(1, self.config.left + 1)
        ) and all(
            candidate.high > window[self.config.left + k].high
            for k in range(1, right + 1)
        )
        low_ok = all(
            candidate.low < window[self.config.left - k].low
            for k in range(1, self.config.left + 1)
        ) and all(
            candidate.low < window[self.config.left + k].low
            for k in range(1, right + 1)
        )
        if not (high_ok or low_ok):
            return []

        confirm = window[self.config.left + right]
        delay_minutes = (confirm.timestamp - candidate.timestamp).total_seconds() / 60.0
        records: list[dict[str, object]] = []
        for pivot_type, enabled, price in (
            (PIVOT_HIGH, high_ok, candidate.high),
            (PIVOT_LOW, low_ok, candidate.low),
        ):
            if not enabled:
                continue
            records.append(
                {
                    "raw_id": self._emitted,
                    "pivot_type": pivot_type,
                    "pivot_index": int(candidate.index),
                    "pivot_time": candidate.timestamp,
                    "pivot_price": float(price),
                    "pivot_open": candidate.open,
                    "pivot_high": candidate.high,
                    "pivot_low": candidate.low,
                    "pivot_close": candidate.close,
                    "pivot_volume": candidate.volume,
                    "confirm_index": int(confirm.index),
                    "confirm_time": confirm.timestamp,
                    "confirm_close": confirm.close,
                    "confirmation_delay_bars": int(right),
                    "confirmation_delay_minutes": float(delay_minutes),
                    "dual_pivot": bool(high_ok and low_ok),
                    "strict_conditions_satisfied": True,
                    "window_all_valid": True,
                }
            )
            self._emitted += 1
        return records

    def add_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Feed every row of a frame and return the pivots emitted by this call."""

        missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
        if missing:
            raise ValueError(f"candle frame is missing columns: {missing}")
        records: list[dict[str, object]] = []
        has_volume = "volume" in frame.columns
        for row in frame.itertuples(index=False):
            volume = float(row.volume) if has_volume else 0.0
            records.extend(
                self.add_bar(
                    row.timestamp,
                    row.open,
                    row.high,
                    row.low,
                    row.close,
                    volume,
                )
            )
        if not records:
            return _empty_raw_frame()
        return pd.DataFrame(records)[list(RAW_CORE_COLUMNS)]


def frames_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    """Deterministic comparison used by batch/incremental parity tests."""

    columns = [
        name
        for name in RAW_CORE_COLUMNS
        if name in left.columns and name in right.columns
    ]
    if len(left) != len(right) or not columns:
        return False
    try:
        pd.testing.assert_frame_equal(
            left[columns].reset_index(drop=True),
            right[columns].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError:
        return False
    return True


def iter_raw_pivots(frame: pd.DataFrame, config: PivotConfig | None = None) -> Iterable[dict[str, object]]:
    """Yield batch pivots as plain dictionaries (convenience for tests/tools)."""

    raw = detect_raw_pivots(frame, config)
    yield from raw.to_dict("records")
