"""Swing labels (HH/HL/LH/LL) and structural summaries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

try:  # numba is optional
    from numba import njit
except Exception:  # pragma: no cover
    njit = None

if TYPE_CHECKING:  # avoid an import cycle at runtime
    from .swing_detection import SwingResult

# swing kinds
SWING_NONE = 0
SWING_HIGH = 1
SWING_LOW = -1

# leg direction
LEG_NONE = 0
LEG_UP = 1
LEG_DOWN = -1

# labels
CLASS_NONE = 0
CLASS_HH = 1
CLASS_HL = 2
CLASS_LH = 3
CLASS_LL = 4
CLASS_EQH = 5
CLASS_EQL = 6

CLASS_NAMES = {
    CLASS_NONE: "",
    CLASS_HH: "HH",
    CLASS_HL: "HL",
    CLASS_LH: "LH",
    CLASS_LL: "LL",
    CLASS_EQH: "EQH",
    CLASS_EQL: "EQL",
}

SWING_NAMES = {SWING_NONE: "", SWING_HIGH: "HIGH", SWING_LOW: "LOW"}


def classify_high(price: float, prev_price: float) -> int:
    """Label a confirmed swing high against the previous confirmed high."""
    if np.isnan(prev_price):
        return CLASS_NONE
    if price > prev_price:
        return CLASS_HH
    if price < prev_price:
        return CLASS_LH
    return CLASS_EQH


def classify_low(price: float, prev_price: float) -> int:
    """Label a confirmed swing low against the previous confirmed low."""
    if np.isnan(prev_price):
        return CLASS_NONE
    if price > prev_price:
        return CLASS_HL
    if price < prev_price:
        return CLASS_LL
    return CLASS_EQL


classify_high_nb = (
    njit(inline="always")(classify_high) if njit is not None else classify_high
)
classify_low_nb = (
    njit(inline="always")(classify_low) if njit is not None else classify_low
)


def class_name(code: int) -> str:
    return CLASS_NAMES.get(int(code), "")


def extract_swings(result: "SwingResult"):
    """Return one row per confirmed structural point (no unconfirmed tail)."""
    import pandas as pd

    from .trend_detection import trend_name

    idx = np.flatnonzero(result.swing_type != SWING_NONE)
    if idx.size == 0:
        return pd.DataFrame(
            columns=[
                "confirm_index",
                "confirm_ts_ms",
                "extreme_ts_ms",
                "swing",
                "price",
                "classification",
                "trend",
                "transition",
                "confirmed_count",
                "bars_extreme_to_confirm",
            ]
        )
    swing = result.swing_type[idx]
    frame = pd.DataFrame(
        {
            "confirm_index": idx.astype(np.int64),
            "confirm_ts_ms": result.swing_confirm_ts[idx].astype(np.int64),
            "extreme_ts_ms": result.swing_extreme_ts[idx].astype(np.int64),
            "swing": [SWING_NAMES[int(v)] for v in swing],
            "price": result.swing_price[idx].astype(np.float64),
            "classification": [class_name(v) for v in result.swing_class[idx]],
            "trend": [trend_name(v) for v in result.trend[idx]],
            "transition": result.transition[idx].astype(bool),
            "confirmed_count": result.confirmed_count[idx].astype(np.int32),
        }
    )
    extreme_index = result.swing_extreme_index[idx]
    frame["extreme_index"] = extreme_index.astype(np.int64)
    frame["bars_extreme_to_confirm"] = (
        frame["confirm_index"] - frame["extreme_index"]
    ).astype(np.int64)
    return frame


def structure_summary(result: "SwingResult") -> dict:
    """Aggregate counts used by tests, reports and the dataset card."""
    from .trend_detection import trend_statistics

    swings = extract_swings(result)
    counts = swings["classification"].value_counts().to_dict() if len(swings) else {}
    highs = int(np.count_nonzero(result.swing_type == SWING_HIGH))
    lows = int(np.count_nonzero(result.swing_type == SWING_LOW))
    confirm_idx = np.flatnonzero(result.swing_type != SWING_NONE)
    spacings = np.diff(confirm_idx) if confirm_idx.size > 1 else np.empty(0)
    return {
        "bars": int(result.leg_dir.size),
        "confirmed_swings": int(highs + lows),
        "swing_highs": highs,
        "swing_lows": lows,
        "hh": int(counts.get("HH", 0)),
        "hl": int(counts.get("HL", 0)),
        "lh": int(counts.get("LH", 0)),
        "ll": int(counts.get("LL", 0)),
        "eqh": int(counts.get("EQH", 0)),
        "eql": int(counts.get("EQL", 0)),
        "first_confirm_index": int(confirm_idx[0]) if confirm_idx.size else None,
        "last_confirm_index": int(confirm_idx[-1]) if confirm_idx.size else None,
        "median_bars_between_swings": (
            float(np.median(spacings)) if spacings.size else None
        ),
        "max_bars_between_swings": int(spacings.max()) if spacings.size else None,
        "transitions": int(np.count_nonzero(result.transition)),
        "trend": trend_statistics(result.trend),
    }
