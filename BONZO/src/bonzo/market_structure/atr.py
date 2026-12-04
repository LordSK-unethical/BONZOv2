"""Wilder ATR for BONZO market structure.

One convention is shared by every engine so results are comparable:

* ``tr[0] = high[0] - low[0]``
* ``tr[i] = max(high[i]-low[i], |high[i]-close[i-1]|, |low[i]-close[i-1]|)``
* the first ATR is the arithmetic mean of the first ``period`` true ranges and
  is stored at index ``period-1``;
* afterwards ``atr[i] = (atr[i-1]*(period-1) + tr[i]) / period``.

The seed uses a sequential sum so the batch and streaming implementations are
bit-identical.  ATR is ``NaN`` before index ``period-1`` (warm-up); nothing is
forward filled.
"""

from __future__ import annotations

import numpy as np

try:  # numba is optional for pure-Python use
    from numba import njit
except Exception:  # pragma: no cover - only when numba is unavailable
    njit = None


def true_range(high, low, close) -> np.ndarray:
    """Vectorised true range with the convention documented above."""
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    c = np.ascontiguousarray(close, dtype=np.float64)
    if h.size != l.size or h.size != c.size:
        raise ValueError("high/low/close must have equal length")
    n = h.size
    tr = np.empty(n, dtype=np.float64)
    if n == 0:
        return tr
    tr[0] = h[0] - l[0]
    if n > 1:
        prev_c = c[:-1]
        tr[1:] = np.maximum.reduce(
            [h[1:] - l[1:], np.abs(h[1:] - prev_c), np.abs(l[1:] - prev_c)]
        )
    return tr


def atr_wilder(high, low, close, period: int = 14) -> np.ndarray:
    """Reference ATR: sequential seed, then Wilder's recursion."""
    if period < 1:
        raise ValueError("period must be >= 1")
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    c = np.ascontiguousarray(close, dtype=np.float64)
    n = h.size
    atr = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return atr
    tr = true_range(h, l, c)
    seed = 0.0
    for i in range(period):
        seed += tr[i]
    seed /= period
    atr[period - 1] = seed
    alpha = 1.0 / period
    for i in range(period, n):
        seed = seed * (1.0 - alpha) + tr[i] * alpha
        atr[i] = seed
    return atr


def atr_wilder_pandas(high, low, close, period: int = 14) -> np.ndarray:
    """ATR built from pandas Series and ``ewm(adjust=False)``.

    The recursion is mathematically identical to :func:`atr_wilder`; the seed is
    written at ``period-1`` and earlier positions stay ``NaN``.
    """
    import pandas as pd

    if period < 1:
        raise ValueError("period must be >= 1")
    h = pd.Series(np.asarray(high, dtype=np.float64))
    l = pd.Series(np.asarray(low, dtype=np.float64))
    c = pd.Series(np.asarray(close, dtype=np.float64))
    n = len(h)
    atr = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return atr

    prev_c = c.shift(1)
    tr = pd.concat(
        [(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1
    ).max(axis=1)
    tr.iloc[0] = h.iloc[0] - l.iloc[0]

    seeded = tr.copy()
    seeded.iloc[: period - 1] = np.nan
    seeded.iloc[period - 1] = tr.iloc[:period].to_numpy().sum() / period
    series = seeded.ewm(alpha=1.0 / period, adjust=False, ignore_na=False).mean()
    atr[:] = series.to_numpy(dtype=np.float64)
    atr[: period - 1] = np.nan
    return atr


if njit is not None:

    @njit(cache=True, nogil=True)
    def _atr_kernel(h, l, c, period):
        n = h.size
        atr = np.full(n, np.nan)
        if n < period:
            return atr
        tr = np.empty(n)
        tr[0] = h[0] - l[0]
        for i in range(1, n):
            a = h[i] - l[i]
            b = abs(h[i] - c[i - 1])
            d = abs(l[i] - c[i - 1])
            tr[i] = max(a, max(b, d))
        seed = 0.0
        for i in range(period):
            seed += tr[i]
        seed /= period
        atr[period - 1] = seed
        alpha = 1.0 / period
        for i in range(period, n):
            seed = seed * (1.0 - alpha) + tr[i] * alpha
            atr[i] = seed
        return atr

    def atr_wilder_numba(high, low, close, period: int = 14) -> np.ndarray:
        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low, dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)
        return _atr_kernel(h, l, c, int(period))


class ATRState:
    """Carry ATR across chunk boundaries without resetting the warm-up."""

    __slots__ = ("period", "last_close", "value", "tr_sum", "n_seen", "started")

    def __init__(self, period: int = 14) -> None:
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = int(period)
        self.last_close = float("nan")
        self.value = float("nan")
        self.tr_sum = 0.0
        self.n_seen = 0
        self.started = False

    def copy(self) -> "ATRState":
        other = ATRState(self.period)
        other.last_close = self.last_close
        other.value = self.value
        other.tr_sum = self.tr_sum
        other.n_seen = self.n_seen
        other.started = self.started
        return other


def atr_stream(high, low, close, period: int = 14, state: ATRState | None = None):
    """Streaming Wilder ATR. Returns ``(atr_chunk, state)``.

    The arithmetic order matches :func:`atr_wilder` exactly, so concatenating
    chunk results is bit-identical to one batch call.
    """
    st = ATRState(period) if state is None else state
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    c = np.ascontiguousarray(close, dtype=np.float64)
    n = h.size
    atr = np.full(n, np.nan, dtype=np.float64)
    alpha = 1.0 / st.period

    for i in range(n):
        if (not st.started) and i == 0:
            tr = h[i] - l[i]
        else:
            prev = c[i - 1] if i > 0 else st.last_close
            tr = max(h[i] - l[i], abs(h[i] - prev), abs(l[i] - prev))

        if st.n_seen < st.period:
            st.tr_sum += tr
            st.n_seen += 1
            if st.n_seen == st.period:
                st.value = st.tr_sum / st.period
                atr[i] = st.value
        else:
            st.value = st.value * (1.0 - alpha) + tr * alpha
            atr[i] = st.value

    st.last_close = c[-1] if n else st.last_close
    st.started = True
    return atr, st
