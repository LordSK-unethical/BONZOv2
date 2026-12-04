"""ATR-based swing detection for BONZO.

Algorithm (deterministic, causal, no repainting)
------------------------------------------------
* A leg is either UP (tracking the highest high) or DOWN (tracking the lowest
  low).  A fresh series starts in an UP leg.
* A swing high is *confirmed* on the first bar whose close falls at least
  ``multiplier * ATR`` below the running high of the UP leg.  The structural
  point is the bar of that running high (``extreme_ts``); the confirmation bar
  is later or equal (``confirm_ts``).
* A swing low is confirmed symmetrically.
* Every confirmation flips the leg and seeds the new leg with the reversal
  bar's low/high.
* At most one confirmation can occur per bar.
* No ATR value is available during warm-up, so no swing can be confirmed before
  index ``period-1``.  Gaps are preserved: bars are never inserted or filled.

The three engines implement this same state machine:

``numpy``  vectorised true range, hand-written array loop
``pandas`` pandas Series ATR + ``itertuples`` row loop
``numba``  one compiled pass (ATR + state machine)

All engines publish the trend on the *confirmation* bar, never on the extreme
bar, so the output has no look-ahead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .atr import ATRState, atr_stream, atr_wilder, atr_wilder_pandas
from .structure_classifier import (
    CLASS_NONE,
    LEG_DOWN,
    LEG_UP,
    SWING_HIGH,
    SWING_LOW,
    SWING_NONE,
    classify_high,
    classify_high_nb,
    classify_low,
    classify_low_nb,
)
from .trend_detection import (
    TREND_UNDETERMINED,
    trend_from_classes,
    trend_from_classes_nb,
    trend_name,
)

try:  # numba is optional
    from numba import njit
except Exception:  # pragma: no cover
    njit = None


# --------------------------------------------------------------------------- #
# state and result containers
# --------------------------------------------------------------------------- #
@dataclass
class SwingState:
    """State that must survive a chunk boundary."""

    direction: int = LEG_UP
    ext_price: float = float("nan")
    ext_ts: int = 0
    ext_index: int = 0
    leg_start_ts: int = 0
    last_high_price: float = float("nan")
    last_high_ts: int = 0
    last_low_price: float = float("nan")
    last_low_ts: int = 0
    last_confirm_price: float = float("nan")
    last_confirm_ts: int = 0
    high_class: int = CLASS_NONE
    low_class: int = CLASS_NONE
    trend: int = TREND_UNDETERMINED
    confirmed: int = 0


@dataclass
class SwingResult:
    """Per-bar structural series plus the final state."""

    atr: np.ndarray
    leg_dir: np.ndarray
    leg_extreme_price: np.ndarray
    leg_extreme_ts: np.ndarray
    leg_start_ts: np.ndarray
    next_trigger: np.ndarray
    swing_type: np.ndarray
    swing_class: np.ndarray
    swing_price: np.ndarray
    swing_extreme_ts: np.ndarray
    swing_extreme_index: np.ndarray
    swing_confirm_ts: np.ndarray
    trend: np.ndarray
    transition: np.ndarray
    confirmed_count: np.ndarray
    state: SwingState = field(repr=False)
    engine: str = ""
    period: int = 14
    multiplier: float = 1.5

    def __post_init__(self) -> None:
        n = self.atr.size
        for name in (
            "leg_dir",
            "leg_extreme_price",
            "leg_extreme_ts",
            "leg_start_ts",
            "next_trigger",
            "swing_type",
            "swing_class",
            "swing_price",
            "swing_extreme_ts",
            "swing_extreme_index",
            "swing_confirm_ts",
            "trend",
            "transition",
            "confirmed_count",
        ):
            if getattr(self, name).size != n:
                raise ValueError(f"{name} length {getattr(self, name).size} != {n}")

    @property
    def n(self) -> int:
        return int(self.atr.size)

    def summary(self) -> dict:
        from .structure_classifier import structure_summary

        out = structure_summary(self)
        out.update(
            {
                "engine": self.engine,
                "period": self.period,
                "multiplier": self.multiplier,
                "swings": int(np.count_nonzero(self.swing_type)),
            }
        )
        return out


def _empty_result(n: int, state: SwingState, engine: str, period: int, mult: float, atr=None):
    return SwingResult(
        atr=np.full(n, np.nan) if atr is None else atr,
        leg_dir=np.zeros(n, np.int8),
        leg_extreme_price=np.full(n, np.nan),
        leg_extreme_ts=np.zeros(n, np.int64),
        leg_start_ts=np.zeros(n, np.int64),
        next_trigger=np.full(n, np.nan),
        swing_type=np.zeros(n, np.int8),
        swing_class=np.zeros(n, np.int8),
        swing_price=np.full(n, np.nan),
        swing_extreme_ts=np.zeros(n, np.int64),
        swing_extreme_index=np.zeros(n, np.int64),
        swing_confirm_ts=np.zeros(n, np.int64),
        trend=np.zeros(n, np.int8),
        transition=np.zeros(n, np.int8),
        confirmed_count=np.zeros(n, np.int32),
        state=state,
        engine=engine,
        period=period,
        multiplier=mult,
    )


def prepare_arrays(frame):
    """Extract contiguous arrays from a DataFrame.

    Returns ``(high, low, close, ts_ms)``.  Timestamps are kept in milliseconds,
    matching the source precision of the dataset.
    """
    h = np.ascontiguousarray(frame["high"].to_numpy(dtype=np.float64))
    l = np.ascontiguousarray(frame["low"].to_numpy(dtype=np.float64))
    c = np.ascontiguousarray(frame["close"].to_numpy(dtype=np.float64))
    if "timestamp" in frame.columns:
        col = frame["timestamp"]
        # pandas' tz-aware astype warns and rounds; use the underlying epoch
        # integers and normalise the unit to milliseconds.
        arr = getattr(col, "array", None)
        if arr is not None and hasattr(arr, "asi8"):
            # copy: asi8 can be a view into the frame's own buffer and the
            # unit normalisation below must never mutate the caller's data
            ts = np.array(arr.asi8, dtype=np.int64, copy=True)
            unit = getattr(arr.dtype, "unit", "ns")
            if unit == "ns":
                ts //= 1_000_000
            elif unit == "us":
                ts //= 1_000
            elif unit == "s":
                ts *= 1_000
        else:  # pragma: no cover - plain numpy datetime64 column
            ts = np.asarray(col).astype("datetime64[ms]").astype(np.int64)
    elif "ts_ms" in frame.columns:
        ts = np.ascontiguousarray(frame["ts_ms"].to_numpy(dtype=np.int64))
    else:
        raise ValueError("frame needs a 'timestamp' or 'ts_ms' column")
    return h, l, c, np.ascontiguousarray(ts)


# --------------------------------------------------------------------------- #
# canonical NumPy engine
# --------------------------------------------------------------------------- #
def _kernel_numpy(
    h, l, c, ts, atr, mult: float, state: SwingState, period: int = 14, base: int = 0
):
    n = h.size
    out = _empty_result(n, state, "numpy", period, mult, atr=atr)

    direction = int(state.direction)
    ext = float(state.ext_price)
    ext_ts = int(state.ext_ts)
    ext_index = int(state.ext_index)
    leg_start_ts = int(state.leg_start_ts)
    last_high = float(state.last_high_price)
    last_low = float(state.last_low_price)
    high_class = int(state.high_class)
    low_class = int(state.low_class)
    trend = int(state.trend)
    confirmed = int(state.confirmed)
    last_high_ts = int(state.last_high_ts)
    last_low_ts = int(state.last_low_ts)
    last_confirm_price = float(state.last_confirm_price)
    last_confirm_ts = int(state.last_confirm_ts)

    for i in range(n):
        a = atr[i]

        if ext != ext:  # NaN: first bar of the whole series
            ext = h[i] if direction == LEG_UP else l[i]
            ext_ts = ts[i]
            ext_index = base + i
            leg_start_ts = ts[i]

        if direction == LEG_UP:
            if h[i] > ext:
                ext = h[i]
                ext_ts = ts[i]
                ext_index = base + i
            if a == a:
                trigger = ext - mult * a
                if c[i] <= trigger:
                    out.swing_type[i] = SWING_HIGH
                    out.swing_price[i] = ext
                    out.swing_extreme_ts[i] = ext_ts
                    out.swing_extreme_index[i] = ext_index
                    out.swing_confirm_ts[i] = ts[i]
                    cls = classify_high(ext, last_high)
                    out.swing_class[i] = cls
                    last_high = ext
                    last_high_ts = ext_ts
                    if cls != CLASS_NONE:
                        high_class = cls
                    new_trend = trend_from_classes(high_class, low_class)
                    if new_trend != trend and trend != TREND_UNDETERMINED:
                        out.transition[i] = 1
                    trend = new_trend
                    confirmed += 1
                    last_confirm_price = ext
                    last_confirm_ts = ext_ts
                    direction = LEG_DOWN
                    ext = l[i]
                    ext_ts = ts[i]
                    ext_index = base + i
                    leg_start_ts = last_confirm_ts
        else:
            if l[i] < ext:
                ext = l[i]
                ext_ts = ts[i]
                ext_index = base + i
            if a == a:
                trigger = ext + mult * a
                if c[i] >= trigger:
                    out.swing_type[i] = SWING_LOW
                    out.swing_price[i] = ext
                    out.swing_extreme_ts[i] = ext_ts
                    out.swing_extreme_index[i] = ext_index
                    out.swing_confirm_ts[i] = ts[i]
                    cls = classify_low(ext, last_low)
                    out.swing_class[i] = cls
                    last_low = ext
                    last_low_ts = ext_ts
                    if cls != CLASS_NONE:
                        low_class = cls
                    new_trend = trend_from_classes(high_class, low_class)
                    if new_trend != trend and trend != TREND_UNDETERMINED:
                        out.transition[i] = 1
                    trend = new_trend
                    confirmed += 1
                    last_confirm_price = ext
                    last_confirm_ts = ext_ts
                    direction = LEG_UP
                    ext = h[i]
                    ext_ts = ts[i]
                    ext_index = base + i
                    leg_start_ts = last_confirm_ts

        out.leg_dir[i] = direction
        out.leg_extreme_price[i] = ext
        out.leg_extreme_ts[i] = ext_ts
        out.leg_start_ts[i] = leg_start_ts
        out.trend[i] = trend
        out.confirmed_count[i] = confirmed
        if a == a:
            out.next_trigger[i] = (
                ext - mult * a if direction == LEG_UP else ext + mult * a
            )

    state.direction = direction
    state.ext_price = ext
    state.ext_ts = ext_ts
    state.ext_index = ext_index
    state.leg_start_ts = leg_start_ts
    state.last_high_price = last_high
    state.last_high_ts = last_high_ts
    state.last_low_price = last_low
    state.last_low_ts = last_low_ts
    state.last_confirm_price = last_confirm_price
    state.last_confirm_ts = last_confirm_ts
    state.high_class = high_class
    state.low_class = low_class
    state.trend = trend
    state.confirmed = confirmed
    return out


def detect_swings_numpy(high, low, close, ts_ms, period: int = 14, multiplier: float = 1.5):
    """Batch NumPy engine: vectorised ATR + pure-Python state loop."""
    if multiplier <= 0:
        raise ValueError("multiplier must be > 0")
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    c = np.ascontiguousarray(close, dtype=np.float64)
    ts = np.ascontiguousarray(ts_ms, dtype=np.int64)
    atr = atr_wilder(h, l, c, period)
    result = _kernel_numpy(h, l, c, ts, atr, multiplier, SwingState(), period)
    result.engine = "numpy"
    result.period = period
    return result


# --------------------------------------------------------------------------- #
# pandas engine
# --------------------------------------------------------------------------- #
def detect_swings_pandas(frame, period: int = 14, multiplier: float = 1.5):
    """Pandas engine: pandas ATR + ``itertuples`` state loop.

    This deliberately exercises row-wise pandas access so the benchmark shows
    the real cost of that style rather than hiding it behind NumPy.
    """
    import pandas as pd

    if multiplier <= 0:
        raise ValueError("multiplier must be > 0")
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    h, l, c, ts = prepare_arrays(frame)
    atr = atr_wilder_pandas(h, l, c, period)
    n = h.size
    base = 0
    st = SwingState()
    out = _empty_result(n, st, "pandas", period, multiplier, atr=atr)

    direction = st.direction
    ext = st.ext_price
    ext_ts = st.ext_ts
    ext_index = st.ext_index
    leg_start_ts = st.leg_start_ts
    last_high = st.last_high_price
    last_low = st.last_low_price
    high_class = st.high_class
    low_class = st.low_class
    trend = st.trend
    confirmed = st.confirmed

    rows = frame.loc[:, ["high", "low", "close"]].itertuples(index=False, name=None)
    for i, (hi, lo, cl) in enumerate(rows):
        a = atr[i]
        if ext != ext:
            ext = hi if direction == LEG_UP else lo
            ext_ts = ts[i]
            ext_index = base + i
            leg_start_ts = ts[i]

        if direction == LEG_UP:
            if hi > ext:
                ext = hi
                ext_ts = ts[i]
                ext_index = base + i
            if a == a and cl <= ext - multiplier * a:
                out.swing_type[i] = SWING_HIGH
                out.swing_price[i] = ext
                out.swing_extreme_ts[i] = ext_ts
                out.swing_extreme_index[i] = ext_index
                out.swing_confirm_ts[i] = ts[i]
                cls = classify_high(ext, last_high)
                out.swing_class[i] = cls
                last_high = ext
                if cls != CLASS_NONE:
                    high_class = cls
                new_trend = trend_from_classes(high_class, low_class)
                if new_trend != trend and trend != TREND_UNDETERMINED:
                    out.transition[i] = 1
                trend = new_trend
                confirmed += 1
                direction = LEG_DOWN
                ext = lo
                ext_ts = ts[i]
                ext_index = base + i
                leg_start_ts = out.swing_extreme_ts[i]
        else:
            if lo < ext:
                ext = lo
                ext_ts = ts[i]
                ext_index = base + i
            if a == a and cl >= ext + multiplier * a:
                out.swing_type[i] = SWING_LOW
                out.swing_price[i] = ext
                out.swing_extreme_ts[i] = ext_ts
                out.swing_extreme_index[i] = ext_index
                out.swing_confirm_ts[i] = ts[i]
                cls = classify_low(ext, last_low)
                out.swing_class[i] = cls
                last_low = ext
                if cls != CLASS_NONE:
                    low_class = cls
                new_trend = trend_from_classes(high_class, low_class)
                if new_trend != trend and trend != TREND_UNDETERMINED:
                    out.transition[i] = 1
                trend = new_trend
                confirmed += 1
                direction = LEG_UP
                ext = hi
                ext_ts = ts[i]
                ext_index = base + i
                leg_start_ts = out.swing_extreme_ts[i]

        out.leg_dir[i] = direction
        out.leg_extreme_price[i] = ext
        out.leg_extreme_ts[i] = ext_ts
        out.leg_start_ts[i] = leg_start_ts
        out.trend[i] = trend
        out.confirmed_count[i] = confirmed
        if a == a:
            out.next_trigger[i] = (
                ext - multiplier * a if direction == LEG_UP else ext + multiplier * a
            )

    st.direction = direction
    st.ext_price = ext
    st.ext_ts = ext_ts
    st.ext_index = ext_index
    st.leg_start_ts = leg_start_ts
    st.last_high_price = last_high
    st.last_low_price = last_low
    st.high_class = high_class
    st.low_class = low_class
    st.trend = trend
    st.confirmed = confirmed
    return out


# --------------------------------------------------------------------------- #
# numba engine
# --------------------------------------------------------------------------- #
if njit is not None:

    @njit(cache=True, nogil=True)
    def _atr_stream_kernel(h, l, c, period, last_close, value, tr_sum, n_seen, started):
        n = h.size
        atr = np.full(n, np.nan)
        alpha = 1.0 / period
        lc = last_close
        v = value
        ts_ = tr_sum
        ns = n_seen
        seen = started
        for i in range(n):
            if (not seen) and i == 0:
                tr = h[i] - l[i]
            else:
                prev = lc if i == 0 else c[i - 1]
                a = h[i] - l[i]
                b = abs(h[i] - prev)
                d = abs(l[i] - prev)
                tr = max(a, max(b, d))
            if ns < period:
                ts_ += tr
                ns += 1
                if ns == period:
                    v = ts_ / period
                    atr[i] = v
            else:
                v = v * (1.0 - alpha) + tr * alpha
                atr[i] = v
        if n > 0:
            lc = c[n - 1]
            seen = True
        return atr, lc, v, ts_, ns, seen

    @njit(cache=True, nogil=True)
    def _swing_kernel(
        h,
        l,
        c,
        ts,
        period,
        multiplier,
        base,
        sf,
        si,
    ):
        """One pass: ATR state + swing state. State is read/written in place."""
        n = h.size
        atr = np.full(n, np.nan)
        leg_dir = np.zeros(n, np.int8)
        leg_ext_p = np.full(n, np.nan)
        leg_ext_ts = np.zeros(n, np.int64)
        leg_start_ts = np.zeros(n, np.int64)
        next_trigger = np.full(n, np.nan)
        swing_type = np.zeros(n, np.int8)
        swing_class = np.zeros(n, np.int8)
        swing_price = np.full(n, np.nan)
        swing_ext_ts = np.zeros(n, np.int64)
        swing_ext_idx = np.zeros(n, np.int64)
        swing_conf_ts = np.zeros(n, np.int64)
        trend_out = np.zeros(n, np.int8)
        transition = np.zeros(n, np.int8)
        conf_count = np.zeros(n, np.int32)

        # swing state
        direction = si[0]
        ext = sf[0]
        ext_ts = si[1]
        ext_idx = si[3]
        last_high = sf[1]
        last_low = sf[2]
        leg_start = si[2]
        high_class = si[4]
        low_class = si[5]
        trend = si[6]
        confirmed = si[7]
        # ATR state
        v = sf[4]
        tr_sum = sf[5]
        lc = sf[6]
        ns = si[8]
        seen = si[9] == 1

        alpha = 1.0 / period
        for i in range(n):
            # ---- ATR ------------------------------------------------------
            if (not seen) and i == 0:
                tr = h[i] - l[i]
            else:
                prev = lc if i == 0 else c[i - 1]
                a0 = h[i] - l[i]
                b0 = abs(h[i] - prev)
                d0 = abs(l[i] - prev)
                tr = max(a0, max(b0, d0))
            if ns < period:
                tr_sum += tr
                ns += 1
                if ns == period:
                    v = tr_sum / period
                    atr[i] = v
            else:
                v = v * (1.0 - alpha) + tr * alpha
                atr[i] = v
            a = atr[i]

            # ---- leg extreme ---------------------------------------------
            if ext != ext:
                ext = h[i] if direction == 1 else l[i]
                ext_ts = ts[i]
                ext_idx = base + i
                leg_start = ts[i]
            if direction == 1:
                if h[i] > ext:
                    ext = h[i]
                    ext_ts = ts[i]
                    ext_idx = base + i
                if a == a and c[i] <= ext - multiplier * a:
                    swing_type[i] = 1
                    swing_price[i] = ext
                    swing_ext_ts[i] = ext_ts
                    swing_ext_idx[i] = ext_idx
                    swing_conf_ts[i] = ts[i]
                    cls = classify_high_nb(ext, last_high)
                    swing_class[i] = cls
                    last_high = ext
                    if cls != 0:
                        high_class = cls
                    new_trend = trend_from_classes_nb(high_class, low_class)
                    if new_trend != trend and trend != 0:
                        transition[i] = 1
                    trend = new_trend
                    confirmed += 1
                    direction = -1
                    ext = l[i]
                    ext_ts = ts[i]
                    ext_idx = base + i
                    leg_start = swing_ext_ts[i]
            else:
                if l[i] < ext:
                    ext = l[i]
                    ext_ts = ts[i]
                    ext_idx = base + i
                if a == a and c[i] >= ext + multiplier * a:
                    swing_type[i] = -1
                    swing_price[i] = ext
                    swing_ext_ts[i] = ext_ts
                    swing_ext_idx[i] = ext_idx
                    swing_conf_ts[i] = ts[i]
                    cls = classify_low_nb(ext, last_low)
                    swing_class[i] = cls
                    last_low = ext
                    if cls != 0:
                        low_class = cls
                    new_trend = trend_from_classes_nb(high_class, low_class)
                    if new_trend != trend and trend != 0:
                        transition[i] = 1
                    trend = new_trend
                    confirmed += 1
                    direction = 1
                    ext = h[i]
                    ext_ts = ts[i]
                    ext_idx = base + i
                    leg_start = swing_ext_ts[i]

            leg_dir[i] = direction
            leg_ext_p[i] = ext
            leg_ext_ts[i] = ext_ts
            leg_start_ts[i] = leg_start
            trend_out[i] = trend
            conf_count[i] = confirmed
            if a == a:
                next_trigger[i] = (
                    ext - multiplier * a if direction == 1 else ext + multiplier * a
                )

        # write state back
        si[0] = direction
        si[1] = ext_ts
        si[2] = leg_start
        si[3] = ext_idx
        si[4] = high_class
        si[5] = low_class
        si[6] = trend
        si[7] = confirmed
        si[8] = ns
        si[9] = 1 if (seen or n > 0) else 0
        sf[0] = ext
        sf[1] = last_high
        sf[2] = last_low
        sf[4] = v
        sf[5] = tr_sum
        sf[6] = c[n - 1] if n > 0 else lc

        return (
            atr,
            leg_dir,
            leg_ext_p,
            leg_ext_ts,
            leg_start_ts,
            next_trigger,
            swing_type,
            swing_class,
            swing_price,
            swing_ext_ts,
            swing_ext_idx,
            swing_conf_ts,
            trend_out,
            transition,
            conf_count,
        )

    def _numba_state(state: SwingState):
        sf = np.zeros(7, dtype=np.float64)
        si = np.zeros(10, dtype=np.int64)
        sf[0] = state.ext_price
        sf[1] = state.last_high_price
        sf[2] = state.last_low_price
        sf[4] = float("nan")
        si[0] = state.direction
        si[1] = state.ext_ts
        si[2] = state.leg_start_ts
        si[3] = state.ext_index
        si[4] = state.high_class
        si[5] = state.low_class
        si[6] = state.trend
        si[7] = state.confirmed
        return sf, si

    def _state_from_numba(sf, si, period: int) -> SwingState:
        return SwingState(
            direction=int(si[0]),
            ext_price=float(sf[0]),
            ext_ts=int(si[1]),
            ext_index=int(si[3]),
            leg_start_ts=int(si[2]),
            last_high_price=float(sf[1]),
            last_low_price=float(sf[2]),
            high_class=int(si[4]),
            low_class=int(si[5]),
            trend=int(si[6]),
            confirmed=int(si[7]),
        )

    def _result_from_numba(arrays, sf, si, state, period, multiplier) -> SwingResult:
        (
            atr,
            leg_dir,
            leg_ext_p,
            leg_ext_ts,
            leg_start_ts,
            next_trigger,
            swing_type,
            swing_class,
            swing_price,
            swing_ext_ts,
            swing_ext_idx,
            swing_conf_ts,
            trend_out,
            transition,
            conf_count,
        ) = arrays
        return SwingResult(
            atr=atr,
            leg_dir=leg_dir,
            leg_extreme_price=leg_ext_p,
            leg_extreme_ts=leg_ext_ts,
            leg_start_ts=leg_start_ts,
            next_trigger=next_trigger,
            swing_type=swing_type,
            swing_class=swing_class,
            swing_price=swing_price,
            swing_extreme_ts=swing_ext_ts,
            swing_extreme_index=swing_ext_idx,
            swing_confirm_ts=swing_conf_ts,
            trend=trend_out,
            transition=transition,
            confirmed_count=conf_count,
            state=_state_from_numba(sf, si, period),
            engine="numba",
            period=period,
            multiplier=multiplier,
        )

    def detect_swings_numba(
        high, low, close, ts_ms, period: int = 14, multiplier: float = 1.5
    ):
        """Batch Numba engine: ATR and structure in a single compiled pass."""
        if multiplier <= 0:
            raise ValueError("multiplier must be > 0")
        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low, dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)
        ts = np.ascontiguousarray(ts_ms, dtype=np.int64)
        sf, si = _numba_state(SwingState())
        arrays = _swing_kernel(h, l, c, ts, int(period), float(multiplier), 0, sf, si)
        return _result_from_numba(arrays, sf, si, SwingState(), period, multiplier)

    def atr_stream_numba(high, low, close, period: int = 14, atr_state: ATRState | None = None):
        """Numba streaming ATR used by the chunked NumPy/mixed pipelines."""
        st = ATRState(period) if atr_state is None else atr_state
        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low, dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)
        atr, lc, v, tr_sum, ns, seen = _atr_stream_kernel(
            h, l, c, int(period), float(st.last_close), float(st.value),
            float(st.tr_sum), int(st.n_seen), bool(st.started),
        )
        st.last_close = float(lc)
        st.value = float(v)
        st.tr_sum = float(tr_sum)
        st.n_seen = int(ns)
        st.started = bool(seen)
        return atr, st

    def detect_swings_numba_precomputed(
        high, low, close, ts_ms, atr, multiplier: float = 1.5, period: int = 14
    ):
        """Numba swing pass on an externally computed ATR (isolates ATR cost)."""
        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low, dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)
        ts = np.ascontiguousarray(ts_ms, dtype=np.int64)
        a = np.ascontiguousarray(atr, dtype=np.float64)
        sf, si = _numba_state(SwingState())
        # Reuse the combined kernel but discard its ATR by passing a flag is not
        # possible without a second kernel; the dedicated kernel below is used.
        arrays = _swing_kernel_precomputed(h, l, c, ts, a, float(multiplier), 0, sf, si)
        return _result_from_numba(arrays, sf, si, SwingState(), period, multiplier)

    @njit(cache=True, nogil=True)
    def _swing_kernel_precomputed(h, l, c, ts, atr, multiplier, base, sf, si):
        n = h.size
        leg_dir = np.zeros(n, np.int8)
        leg_ext_p = np.full(n, np.nan)
        leg_ext_ts = np.zeros(n, np.int64)
        leg_start_ts = np.zeros(n, np.int64)
        next_trigger = np.full(n, np.nan)
        swing_type = np.zeros(n, np.int8)
        swing_class = np.zeros(n, np.int8)
        swing_price = np.full(n, np.nan)
        swing_ext_ts = np.zeros(n, np.int64)
        swing_ext_idx = np.zeros(n, np.int64)
        swing_conf_ts = np.zeros(n, np.int64)
        trend_out = np.zeros(n, np.int8)
        transition = np.zeros(n, np.int8)
        conf_count = np.zeros(n, np.int32)

        direction = si[0]
        ext = sf[0]
        ext_ts = si[1]
        ext_idx = si[3]
        last_high = sf[1]
        last_low = sf[2]
        leg_start = si[2]
        high_class = si[4]
        low_class = si[5]
        trend = si[6]
        confirmed = si[7]

        for i in range(n):
            a = atr[i]
            if ext != ext:
                ext = h[i] if direction == 1 else l[i]
                ext_ts = ts[i]
                ext_idx = base + i
                leg_start = ts[i]
            if direction == 1:
                if h[i] > ext:
                    ext = h[i]
                    ext_ts = ts[i]
                    ext_idx = base + i
                if a == a and c[i] <= ext - multiplier * a:
                    swing_type[i] = 1
                    swing_price[i] = ext
                    swing_ext_ts[i] = ext_ts
                    swing_ext_idx[i] = ext_idx
                    swing_conf_ts[i] = ts[i]
                    cls = classify_high_nb(ext, last_high)
                    swing_class[i] = cls
                    last_high = ext
                    if cls != 0:
                        high_class = cls
                    new_trend = trend_from_classes_nb(high_class, low_class)
                    if new_trend != trend and trend != 0:
                        transition[i] = 1
                    trend = new_trend
                    confirmed += 1
                    direction = -1
                    ext = l[i]
                    ext_ts = ts[i]
                    ext_idx = base + i
                    leg_start = swing_ext_ts[i]
            else:
                if l[i] < ext:
                    ext = l[i]
                    ext_ts = ts[i]
                    ext_idx = base + i
                if a == a and c[i] >= ext + multiplier * a:
                    swing_type[i] = -1
                    swing_price[i] = ext
                    swing_ext_ts[i] = ext_ts
                    swing_ext_idx[i] = ext_idx
                    swing_conf_ts[i] = ts[i]
                    cls = classify_low_nb(ext, last_low)
                    swing_class[i] = cls
                    last_low = ext
                    if cls != 0:
                        low_class = cls
                    new_trend = trend_from_classes_nb(high_class, low_class)
                    if new_trend != trend and trend != 0:
                        transition[i] = 1
                    trend = new_trend
                    confirmed += 1
                    direction = 1
                    ext = h[i]
                    ext_ts = ts[i]
                    ext_idx = base + i
                    leg_start = swing_ext_ts[i]

            leg_dir[i] = direction
            leg_ext_p[i] = ext
            leg_ext_ts[i] = ext_ts
            leg_start_ts[i] = leg_start
            trend_out[i] = trend
            conf_count[i] = confirmed
            if a == a:
                next_trigger[i] = (
                    ext - multiplier * a if direction == 1 else ext + multiplier * a
                )

        si[0] = direction
        si[1] = ext_ts
        si[2] = leg_start
        si[3] = ext_idx
        si[4] = high_class
        si[5] = low_class
        si[6] = trend
        si[7] = confirmed
        sf[0] = ext
        sf[1] = last_high
        sf[2] = last_low
        return (
            atr,
            leg_dir,
            leg_ext_p,
            leg_ext_ts,
            leg_start_ts,
            next_trigger,
            swing_type,
            swing_class,
            swing_price,
            swing_ext_ts,
            swing_ext_idx,
            swing_conf_ts,
            trend_out,
            transition,
            conf_count,
        )

else:  # pragma: no cover - numba is installed in the benchmark environment
    detect_swings_numba = None
    detect_swings_numba_precomputed = None
    atr_stream_numba = None


# --------------------------------------------------------------------------- #
# chunked runner
# --------------------------------------------------------------------------- #
_RESULT_ARRAYS = (
    "atr",
    "leg_dir",
    "leg_extreme_price",
    "leg_extreme_ts",
    "leg_start_ts",
    "next_trigger",
    "swing_type",
    "swing_class",
    "swing_price",
    "swing_extreme_ts",
    "swing_extreme_index",
    "swing_confirm_ts",
    "trend",
    "transition",
    "confirmed_count",
)


def run_chunked(
    high,
    low,
    close,
    ts_ms,
    chunk_size: int,
    period: int = 14,
    multiplier: float = 1.5,
    engine: str = "numba",
) -> SwingResult:
    """Process in chunks while carrying ATR and swing state exactly.

    The result is bit-identical to the corresponding batch engine; this is what
    makes bounded-memory processing of the full history safe.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    c = np.ascontiguousarray(close, dtype=np.float64)
    ts = np.ascontiguousarray(ts_ms, dtype=np.int64)
    n = h.size
    out = _empty_result(n, SwingState(), f"{engine}_chunked", period, multiplier)

    swing_state = SwingState()
    atr_state = ATRState(period)

    if engine == "numba":
        if detect_swings_numba is None:
            raise RuntimeError("numba is not installed")
        sf, si = _numba_state(swing_state)
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            arrays = _swing_kernel(
                h[start:stop], l[start:stop], c[start:stop], ts[start:stop],
                int(period), float(multiplier), start, sf, si,
            )
            chunk = _result_from_numba(arrays, sf, si, swing_state, period, multiplier)
            _copy_into(out, chunk, start, stop)
        swing_state = _state_from_numba(sf, si, period)
    elif engine == "numpy":
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            atr, atr_state = atr_stream(
                h[start:stop], l[start:stop], c[start:stop], period, atr_state
            )
            chunk = _kernel_numpy(
                h[start:stop], l[start:stop], c[start:stop], ts[start:stop],
                atr, multiplier, swing_state, period, start,
            )
            _copy_into(out, chunk, start, stop)
    else:
        raise ValueError("engine must be 'numpy' or 'numba'")

    out.state = swing_state
    return out


def _copy_into(dst: SwingResult, src: SwingResult, start: int, stop: int) -> None:
    for name in _RESULT_ARRAYS:
        getattr(dst, name)[start:stop] = getattr(src, name)


# --------------------------------------------------------------------------- #
# helpers for reporting
# --------------------------------------------------------------------------- #
def swings_frame(result: SwingResult):
    from .structure_classifier import extract_swings

    return extract_swings(result)


def describe(result: SwingResult) -> dict:
    """Compact, JSON-friendly result description for reports/tests."""
    import numpy as np

    idx = np.flatnonzero(result.swing_type != SWING_NONE)
    return {
        "engine": result.engine,
        "bars": result.n,
        "atr_valid_from": int(np.flatnonzero(~np.isnan(result.atr))[0])
        if np.any(~np.isnan(result.atr))
        else None,
        "confirmed_swings": int(idx.size),
        "first_confirm_index": int(idx[0]) if idx.size else None,
        "last_confirm_index": int(idx[-1]) if idx.size else None,
        "first_confirm_ts": int(result.swing_confirm_ts[idx[0]]) if idx.size else None,
        "last_confirm_ts": int(result.swing_confirm_ts[idx[-1]]) if idx.size else None,
        "transitions": int(np.count_nonzero(result.transition)),
        "final_trend": trend_name(int(result.trend[-1])) if result.n else None,
        "final_leg": int(result.leg_dir[-1]) if result.n else None,
        "confirmed": int(result.confirmed_count[-1]) if result.n else 0,
    }


def compare_results(a: SwingResult, b: SwingResult) -> dict:
    """Compare two runs; structural fields must match exactly."""
    import numpy as np

    structural = (
        "leg_dir",
        "leg_extreme_price",
        "leg_extreme_ts",
        "leg_start_ts",
        "swing_type",
        "swing_class",
        "swing_price",
        "swing_extreme_index",
        "swing_extreme_ts",
        "swing_confirm_ts",
        "trend",
        "transition",
        "confirmed_count",
    )
    out = {"structural_mismatches": {}, "atr_max_abs_diff": None}
    for name in structural:
        av = getattr(a, name)
        bv = getattr(b, name)
        if av.size != bv.size:
            out["structural_mismatches"][name] = -1
            continue
        if np.issubdtype(av.dtype, np.floating):
            equal = (av == bv) | (np.isnan(av) & np.isnan(bv))
            diff = int(np.count_nonzero(~equal))
        else:
            diff = int(np.count_nonzero(av != bv))
        if diff:
            out["structural_mismatches"][name] = diff
    if a.atr.size == b.atr.size:
        both = ~np.isnan(a.atr) & ~np.isnan(b.atr)
        out["atr_max_abs_diff"] = (
            float(np.max(np.abs(a.atr[both] - b.atr[both]))) if np.any(both) else 0.0
        )
        out["atr_nan_mismatches"] = int(np.count_nonzero(np.isnan(a.atr) != np.isnan(b.atr)))
    return out
