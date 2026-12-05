"""Causal structural intelligence: leg, confirmed points, BOS and CHoCH.

The engine replays a completed-candle window together with its 2L/2R raw
pivots.  A pivot at ``pivot_index`` is only *known* on its confirmation bar
(``confirm_index = pivot_index + right``, here ``+2``).  Nothing in this module
may use a pivot before that bar.

Definitions (approved, spec §5/§6):

* **Structural point** — a confirmed 2L/2R pivot labelled against the previous
  confirmed pivot of the same type: ``HH``/``LH``/``EQH`` for highs and
  ``HL``/``LL``/``EQL`` for lows.
* **Current leg** — the leg in progress *after* the most recent confirmed point:
  a confirmed HIGH begins a down leg (``SELL``), a confirmed LOW an up leg
  (``BUY``).
* **BOS** — a completed-candle close beyond the most recent confirmed level
  **with** the prevailing structure (continuation).
* **CHoCH** — the same break **against** the prevailing structure (reversal).

Events are emitted once per ``(direction, broken level id)`` so a single break
is not regenerated on every subsequent candle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from bonzo.market_structure.structure_classifier import (
    CLASS_EQH,
    CLASS_EQL,
    CLASS_HH,
    CLASS_HL,
    CLASS_LH,
    CLASS_LL,
    CLASS_NAMES,
)
from bonzo.market_structure.trend_detection import (
    TREND_BEARISH,
    TREND_NAMES,
    trend_from_classes,
)
from bonzo.pivot_structure.config import PivotConfig
from bonzo.pivot_structure.detector import PivotStreamDetector

PIVOT_HIGH = "HIGH"
PIVOT_LOW = "LOW"

EVENT_BOS = "BOS"
EVENT_CHOCH = "CHoCH"
DIRECTION_BUY = "BUY"
DIRECTION_SELL = "SELL"
DIRECTION_NONE = "NONE"

#: Structural point kinds used by the Fibonacci anchors.
BULLISH_SETUP_KINDS = ("HL", "LL")
BEARISH_SETUP_KINDS = ("HH", "LH")


@dataclass(frozen=True)
class StructuralPoint:
    """A confirmed structural point (HH/HL/LH/LL/EQH/EQL)."""

    kind: str
    pivot_type: str
    price: float
    pivot_index: int
    confirm_index: int
    pivot_time: pd.Timestamp
    confirm_time: pd.Timestamp
    raw_id: int


@dataclass(frozen=True)
class StructureEvent:
    """A detected BOS or CHoCH."""

    event_type: str
    direction: str
    broken_level: float
    level_id: int
    detect_index: int
    detect_time: pd.Timestamp
    confirmed: bool = True


@dataclass(frozen=True)
class StructureState:
    """Structural snapshot at the most recent completed candle."""

    leg_direction: str
    trend: str
    points: tuple[StructuralPoint, ...] = ()
    new_points: tuple[StructuralPoint, ...] = ()
    events: tuple[StructureEvent, ...] = ()
    latest_event: StructureEvent | None = None
    last_high: StructuralPoint | None = None
    last_low: StructuralPoint | None = None
    last_point: StructuralPoint | None = None

    def points_of_kind(self, kinds: Iterable[str]) -> list[StructuralPoint]:
        wanted = set(kinds)
        return [point for point in self.points if point.kind in wanted]


def compute_raw_pivots(frame: pd.DataFrame, config: PivotConfig | None = None) -> pd.DataFrame:
    """Return the window's 2L/2R raw pivots using the causal detector."""

    detector = PivotStreamDetector(config or PivotConfig(left=2, right=2))
    return detector.add_frame(frame)


def _classify_high(price: float, previous: float, tolerance: float) -> int:
    if not np.isfinite(previous):
        return 0
    if price > previous + tolerance:
        return CLASS_HH
    if price < previous - tolerance:
        return CLASS_LH
    return CLASS_EQH


def _classify_low(price: float, previous: float, tolerance: float) -> int:
    if not np.isfinite(previous):
        return 0
    if price > previous + tolerance:
        return CLASS_HL
    if price < previous - tolerance:
        return CLASS_LL
    return CLASS_EQL


class StructureAnalyzer:
    """Replays a window and produces the causal structural snapshot."""

    def __init__(self, pivot_config: PivotConfig | None = None, tolerance: float = 0.0) -> None:
        self._pivot_config = pivot_config or PivotConfig(left=2, right=2)
        self._tolerance = float(tolerance)

    def analyze(self, frame: pd.DataFrame, raw_pivots: pd.DataFrame) -> StructureState:
        n = len(frame)
        if n == 0:
            return StructureState(leg_direction=DIRECTION_NONE, trend=TREND_NAMES[0])

        close = frame["close"].to_numpy(dtype=np.float64)
        timestamps = pd.to_datetime(frame["timestamp"], utc=True)

        if raw_pivots is None or raw_pivots.empty:
            return StructureState(leg_direction=DIRECTION_NONE, trend=TREND_NAMES[0])

        work = raw_pivots.loc[~raw_pivots["dual_pivot"].astype(bool)].copy()
        work = work.sort_values(["confirm_index", "raw_id"], kind="stable")
        by_confirm: dict[int, list[tuple]] = {}
        for row in work.itertuples(index=False):
            by_confirm.setdefault(int(row.confirm_index), []).append(row)

        previous_high = np.nan
        previous_low = np.nan
        high_class = 0
        low_class = 0
        last_high: StructuralPoint | None = None
        last_low: StructuralPoint | None = None
        last_point: StructuralPoint | None = None
        points: list[StructuralPoint] = []
        new_points: list[StructuralPoint] = []
        events: list[StructureEvent] = []
        emitted: set[tuple[str, int]] = set()

        for i in range(n):
            for record in by_confirm.get(i, ()):  # pivots known at the close of i
                price = float(record.pivot_price)
                if record.pivot_type == PIVOT_HIGH:
                    code = _classify_high(price, previous_high, self._tolerance)
                    previous_high = price
                    high_class = code
                    point = StructuralPoint(
                        kind=CLASS_NAMES[code],
                        pivot_type=PIVOT_HIGH,
                        price=price,
                        pivot_index=int(record.pivot_index),
                        confirm_index=int(record.confirm_index),
                        pivot_time=pd.Timestamp(record.pivot_time),
                        confirm_time=pd.Timestamp(record.confirm_time),
                        raw_id=int(record.raw_id),
                    )
                    last_high = point
                else:
                    code = _classify_low(price, previous_low, self._tolerance)
                    previous_low = price
                    low_class = code
                    point = StructuralPoint(
                        kind=CLASS_NAMES[code],
                        pivot_type=PIVOT_LOW,
                        price=price,
                        pivot_index=int(record.pivot_index),
                        confirm_index=int(record.confirm_index),
                        pivot_time=pd.Timestamp(record.pivot_time),
                        confirm_time=pd.Timestamp(record.confirm_time),
                        raw_id=int(record.raw_id),
                    )
                    last_low = point
                points.append(point)
                last_point = point
                if i == n - 1:
                    new_points.append(point)

            trend_code = trend_from_classes(high_class, low_class)
            candle_close = float(close[i])

            if last_high is not None and candle_close > last_high.price:
                key = (DIRECTION_BUY, last_high.raw_id)
                if key not in emitted:
                    emitted.add(key)
                    event_type = EVENT_BOS if trend_code != TREND_BEARISH else EVENT_CHOCH
                    events.append(
                        StructureEvent(
                            event_type=event_type,
                            direction=DIRECTION_BUY,
                            broken_level=last_high.price,
                            level_id=last_high.raw_id,
                            detect_index=i,
                            detect_time=pd.Timestamp(timestamps.iloc[i]),
                        )
                    )
            if last_low is not None and candle_close < last_low.price:
                key = (DIRECTION_SELL, last_low.raw_id)
                if key not in emitted:
                    emitted.add(key)
                    event_type = EVENT_BOS if trend_code == TREND_BEARISH else EVENT_CHOCH
                    events.append(
                        StructureEvent(
                            event_type=event_type,
                            direction=DIRECTION_SELL,
                            broken_level=last_low.price,
                            level_id=last_low.raw_id,
                            detect_index=i,
                            detect_time=pd.Timestamp(timestamps.iloc[i]),
                        )
                    )

        trend_code = trend_from_classes(high_class, low_class)
        if last_point is None:
            leg_direction = DIRECTION_NONE
        elif last_point.pivot_type == PIVOT_LOW:
            leg_direction = DIRECTION_BUY  # a confirmed low starts an up leg
        else:
            leg_direction = DIRECTION_SELL

        return StructureState(
            leg_direction=leg_direction,
            trend=TREND_NAMES.get(trend_code, "UNDETERMINED"),
            points=tuple(points),
            new_points=tuple(new_points),
            events=tuple(events),
            latest_event=events[-1] if events else None,
            last_high=last_high,
            last_low=last_low,
            last_point=last_point,
        )
