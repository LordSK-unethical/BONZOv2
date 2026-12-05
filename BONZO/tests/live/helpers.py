"""Shared builders for the Level 1 structure / strategy / execution tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bonzo.live.inference import Prediction
from bonzo.live.structure import (
    DIRECTION_BUY,
    DIRECTION_SELL,
    PIVOT_HIGH,
    PIVOT_LOW,
    StructuralPoint,
    StructureEvent,
    StructureState,
)
from bonzo.live.strategy import SignalInterpretation

STEP = 300
DEFAULT_EPOCH = 1_700_000_000


def ts(index: int, epoch: int = DEFAULT_EPOCH) -> pd.Timestamp:
    return pd.Timestamp(int(epoch + index * STEP), unit="s", tz="UTC")


def zigzag_frame(extrema, spacing: int = 3, epoch: int = DEFAULT_EPOCH) -> pd.DataFrame:
    """Build an OHLC frame whose 2L/2R pivots sit exactly on ``extrema``.

    ``extrema`` is an alternating list of prices (high, low, high, ...).  A
    synthetic anchor is added before the first and after the last extrema so the
    first and last listed extrema are strict local extremes.
    """

    values = [float(value) for value in extrema]
    if len(values) < 2:
        raise ValueError("need at least two extrema")
    anchor_start = values[0] - 1.0 if values[1] < values[0] else values[0] + 1.0
    anchor_end = values[-1] - 1.0 if values[-2] > values[-1] else values[-1] + 1.0

    xs = [0]
    ys = [anchor_start]
    for k, value in enumerate(values):
        xs.append(spacing * (k + 1))
        ys.append(value)
    xs.append(xs[-1] + spacing)
    ys.append(anchor_end)

    n = xs[-1] + 3
    idx = np.arange(n, dtype=float)
    base = np.interp(idx, np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))

    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(epoch + idx * STEP, unit="s", utc=True),
            "open": base,
            "high": base + 1.0,
            "low": base - 1.0,
            "close": base,
            "volume": np.ones(n, dtype=float),
        }
    )


def close_frame(closes, epoch: int = DEFAULT_EPOCH) -> pd.DataFrame:
    """Build a frame with an explicit close series and neutral OHLC."""

    closes = np.asarray(closes, dtype=float)
    n = closes.size
    idx = np.arange(n)
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(epoch + idx * STEP, unit="s", utc=True),
            "open": closes,
            "high": closes + 0.5,
            "low": closes - 0.5,
            "close": closes,
            "volume": np.ones(n, dtype=float),
        }
    )


def raw_pivots(rows, epoch: int = DEFAULT_EPOCH) -> pd.DataFrame:
    """Build a minimal raw-pivot frame accepted by :class:`StructureAnalyzer`."""

    records = []
    for i, row in enumerate(rows):
        pivot_index = int(row["pivot_index"])
        confirm_index = int(row.get("confirm_index", pivot_index + 2))
        records.append(
            {
                "raw_id": int(row.get("raw_id", i)),
                "pivot_type": row["pivot_type"],
                "pivot_index": pivot_index,
                "pivot_time": ts(pivot_index, epoch),
                "pivot_price": float(row["pivot_price"]),
                "confirm_index": confirm_index,
                "confirm_time": ts(confirm_index, epoch),
                "dual_pivot": bool(row.get("dual_pivot", False)),
            }
        )
    return pd.DataFrame(records)


def point(
    kind: str,
    price: float,
    confirm_index: int,
    *,
    pivot_type: str | None = None,
    raw_id: int = 0,
    epoch: int = DEFAULT_EPOCH,
) -> StructuralPoint:
    if pivot_type is None:
        pivot_type = PIVOT_HIGH if kind in ("HH", "LH", "EQH") else PIVOT_LOW
    return StructuralPoint(
        kind=kind,
        pivot_type=pivot_type,
        price=float(price),
        pivot_index=max(confirm_index - 2, 0),
        confirm_index=int(confirm_index),
        pivot_time=ts(max(confirm_index - 2, 0), epoch),
        confirm_time=ts(confirm_index, epoch),
        raw_id=int(raw_id),
    )


def event(
    event_type: str,
    direction: str,
    broken_level: float,
    detect_index: int,
    *,
    level_id: int = 0,
    epoch: int = DEFAULT_EPOCH,
) -> StructureEvent:
    return StructureEvent(
        event_type=event_type,
        direction=direction,
        broken_level=float(broken_level),
        level_id=int(level_id),
        detect_index=int(detect_index),
        detect_time=ts(detect_index, epoch),
    )


def state(
    points=(),
    *,
    new_points=(),
    events=(),
    leg_direction: str = DIRECTION_BUY,
    trend: str = "UNDETERMINED",
    last_high: StructuralPoint | None = None,
    last_low: StructuralPoint | None = None,
    last_point: StructuralPoint | None = None,
) -> StructureState:
    return StructureState(
        leg_direction=leg_direction,
        trend=trend,
        points=tuple(points),
        new_points=tuple(new_points),
        events=tuple(events),
        latest_event=tuple(events)[-1] if events else None,
        last_high=last_high,
        last_low=last_low,
        last_point=last_point,
    )


def prediction(predicted_class: str, confidence: float = 0.9, epoch: int = DEFAULT_EPOCH) -> Prediction:
    remaining = (1.0 - confidence) / 3.0
    probabilities = {name: remaining for name in ("HL_TO_HH", "HH_TO_HL", "LH_TO_LL", "LL_TO_LH")}
    probabilities[predicted_class] = confidence
    return Prediction(
        timestamp=ts(0, epoch),
        predicted_class=predicted_class,
        probabilities=probabilities,
        confidence=confidence,
    )


def interpretation(
    direction: str,
    *,
    eligible: bool = True,
    reject_reason: str | None = None,
    rf_class: str | None = None,
) -> SignalInterpretation:
    if rf_class is None:
        rf_class = "HL_TO_HH" if direction == DIRECTION_BUY else "HH_TO_HL"
    return SignalInterpretation(
        direction=direction,
        rf_class=rf_class,
        rf_direction=direction,
        confidence=0.9,
        leg_direction=direction,
        event=None,
        event_direction="NONE",
        conflict=False,
        counter_trend=False,
        setup_kind=None,
        setup_confirm_index=None,
        aoi=None,
        aoi_contains_price=False,
        price=2000.0,
        price_reference="completed_close",
        eligible=eligible,
        reject_reason=reject_reason,
    )
