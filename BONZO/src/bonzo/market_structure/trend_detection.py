"""Structural trend classification and transition bookkeeping.

Trend is derived only from *confirmed* swings and is updated on the bar where a
swing is confirmed, never on the bar of the price extreme.  This prevents
look-ahead bias in the structural series.

Definitions
-----------
BULLISH       last confirmed high is HH and last confirmed low is HL
BEARISH       last confirmed high is LH and last confirmed low is LL
TRANSITIONAL  both sides exist but disagree (HH+LL, LH+HL) or an extreme is equal
UNDETERMINED  fewer than one confirmed high/low comparison is available
"""

from __future__ import annotations

import numpy as np

from .structure_classifier import (
    CLASS_HH,
    CLASS_HL,
    CLASS_LH,
    CLASS_LL,
)

try:  # numba is optional
    from numba import njit
except Exception:  # pragma: no cover
    njit = None

TREND_UNDETERMINED = 0
TREND_BULLISH = 1
TREND_BEARISH = -1
TREND_TRANSITIONAL = 2

TREND_NAMES = {
    TREND_UNDETERMINED: "UNDETERMINED",
    TREND_BULLISH: "BULLISH",
    TREND_BEARISH: "BEARISH",
    TREND_TRANSITIONAL: "TRANSITIONAL",
}


def trend_from_classes(high_class: int, low_class: int) -> int:
    """Map the latest high/low labels to a structural trend."""
    if high_class == 0 or low_class == 0:
        return TREND_UNDETERMINED
    if high_class == CLASS_HH and low_class == CLASS_HL:
        return TREND_BULLISH
    if high_class == CLASS_LH and low_class == CLASS_LL:
        return TREND_BEARISH
    return TREND_TRANSITIONAL


trend_from_classes_nb = (
    njit(inline="always")(trend_from_classes) if njit is not None else trend_from_classes
)


def trend_name(code: int) -> str:
    return TREND_NAMES.get(int(code), f"UNKNOWN({code})")


def trend_changes(trend) -> np.ndarray:
    """Indices where the published trend label changes (excluding index 0)."""
    t = np.asarray(trend)
    if t.size < 2:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(t[1:] != t[:-1]) + 1


def trend_runs(trend, ts_ms=None) -> list[dict]:
    """Compress a per-bar trend series into contiguous runs."""
    t = np.asarray(trend, dtype=np.int8)
    if t.size == 0:
        return []
    change = np.empty(t.size, dtype=bool)
    change[0] = True
    change[1:] = t[1:] != t[:-1]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], t.size]
    runs = []
    for start, end in zip(starts, ends):
        row = {
            "start_index": int(start),
            "end_index": int(end - 1),
            "bars": int(end - start),
            "trend": trend_name(t[start]),
        }
        if ts_ms is not None:
            row["start_ts_ms"] = int(np.asarray(ts_ms)[start])
            row["end_ts_ms"] = int(np.asarray(ts_ms)[end - 1])
        runs.append(row)
    return runs


def trend_statistics(trend) -> dict:
    t = np.asarray(trend, dtype=np.int8)
    total = int(t.size)
    counts = {
        trend_name(code): int(np.count_nonzero(t == code))
        for code in (TREND_UNDETERMINED, TREND_BULLISH, TREND_BEARISH, TREND_TRANSITIONAL)
    }
    return {
        "bars": total,
        "counts": counts,
        "fractions": {k: (v / total if total else 0.0) for k, v in counts.items()},
        "changes": int(trend_changes(t).size),
    }
