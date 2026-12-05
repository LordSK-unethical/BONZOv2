"""Signal interpretation: RF class + structural events + Fibonacci eligibility.

This module is the **single isolated place** where the strategy rules live.  It
keeps three concepts strictly separate (spec §9):

``direction``
    The *directional interpretation*.  It is always ``BUY`` or ``SELL`` and is
    set **solely** by the Random Forest structural class (spec §7).  The RF model
    is primary; a structural event never flips the direction.
``eligible``
    *Setup eligibility*.  The direction is only tradeable when a new confirmed
    setup pivot has armed, the Fibonacci AOI validates the price location, and
    no rule rejects the cycle (counter-trend switch, signal conflict).
``authorized``
    *Execution authorization*.  Decided by :mod:`bonzo.live.execution` from the
    safeguards (trading switch, demo mode, spread, exposure).  This module never
    authorizes execution itself.

RF structural class -> direction (spec §7, verbatim)::

    HL_TO_HH -> BUY      HH_TO_HL -> SELL
    LH_TO_LL -> SELL     LL_TO_LH -> BUY

BOS/CHoCH -> direction (spec §7)::

    Bullish BOS/CHoCH -> BUY      Bearish BOS/CHoCH -> SELL

A rejected setup is never turned into the opposite trade.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from bonzo.structural.config import ORIGIN_BY_LABEL

from .fibonacci import FibonacciAOI, FibonacciAOIEngine
from .inference import Prediction
from .logging_utils import BonzoLogger
from .structure import (
    DIRECTION_BUY,
    DIRECTION_NONE,
    DIRECTION_SELL,
    StructureEvent,
    StructureState,
)

#: Random Forest structural class -> trade direction (spec §7). Never modified.
DIRECTION_BY_CLASS: Mapping[str, str] = {
    "HL_TO_HH": DIRECTION_BUY,
    "HH_TO_HL": DIRECTION_SELL,
    "LH_TO_LL": DIRECTION_SELL,
    "LL_TO_LH": DIRECTION_BUY,
}

#: Structural classes treated as counter-trend (spec §8): gated by
#: ``allow_counter_trend``.  BOS/CHoCH are never gated by this switch.
COUNTER_TREND_CLASSES = frozenset({"HH_TO_HL", "LL_TO_LH"})


@dataclass(frozen=True)
class SignalInterpretation:
    """Full, auditable result of one interpretation cycle."""

    direction: str                     # BUY / SELL  (directional interpretation)
    rf_class: str
    rf_direction: str
    confidence: float
    leg_direction: str
    event: StructureEvent | None
    event_direction: str
    conflict: bool
    counter_trend: bool
    setup_kind: str | None
    setup_confirm_index: int | None
    aoi: FibonacciAOI | None
    aoi_contains_price: bool
    price: float
    price_reference: str
    eligible: bool
    reject_reason: str | None

    def as_fields(self) -> dict[str, object]:
        """Flat, log-friendly representation of the cycle."""

        fields: dict[str, object] = {
            "direction": self.direction,
            "rf_class": self.rf_class,
            "rf_direction": self.rf_direction,
            "confidence": round(float(self.confidence), 4),
            "leg": self.leg_direction,
            "event_type": None if self.event is None else self.event.event_type,
            "event_direction": self.event_direction,
            "conflict": self.conflict,
            "counter_trend": self.counter_trend,
            "setup_kind": self.setup_kind,
            "aoi_contains_price": self.aoi_contains_price,
            "price": self.price,
            "price_reference": self.price_reference,
            "eligible": self.eligible,
            "reject_reason": self.reject_reason,
        }
        if self.aoi is not None:
            fields.update(
                {
                    "aoi_direction": self.aoi.direction,
                    "aoi_lower": self.aoi.lower_bound,
                    "aoi_upper": self.aoi.upper_bound,
                }
            )
        return fields


class SignalInterpreter:
    """Turn a prediction + structural state into a BUY/SELL interpretation."""

    def __init__(
        self,
        allow_counter_trend: bool,
        aoi_engine: FibonacciAOIEngine | None = None,
        logger: BonzoLogger | None = None,
    ) -> None:
        self._allow_counter_trend = bool(allow_counter_trend)
        self._aoi = aoi_engine or FibonacciAOIEngine(logger)
        self._logger = logger

    @property
    def allow_counter_trend(self) -> bool:
        return self._allow_counter_trend

    def interpret(
        self,
        prediction: Prediction,
        state: StructureState,
        *,
        evaluation_index: int,
        price: float,
        price_reference: str,
    ) -> SignalInterpretation:
        """Interpret one completed-candle cycle.

        ``evaluation_index`` is the index (within the analysed window) of the
        candle being evaluated.  Only BOS/CHoCH detected **on this candle** are
        considered "active"; stale events never block later cycles.
        """

        rf_class = prediction.predicted_class
        rf_direction = DIRECTION_BY_CLASS[rf_class]
        counter_trend = rf_class in COUNTER_TREND_CLASSES

        active_event = self._active_event(state, evaluation_index)
        event_direction = active_event.direction if active_event is not None else DIRECTION_NONE
        # RF is primary: an opposing event is a no-trade conflict, never a flip.
        conflict = event_direction not in (DIRECTION_NONE, rf_direction)

        setup_kind = ORIGIN_BY_LABEL.get(rf_class)
        setup_point = self._setup_point(state, setup_kind)
        setup_confirm_index = setup_point.confirm_index if setup_point is not None else None

        aoi = None
        aoi_contains = False
        if setup_confirm_index is not None:
            aoi = self._aoi.compute(state, rf_direction, setup_confirm_index)
            if aoi is not None:
                aoi_contains = aoi.contains(price)

        eligible = False
        reject_reason: str | None = None
        if counter_trend and not self._allow_counter_trend:
            reject_reason = "counter_trend_disabled"
        elif conflict:
            reject_reason = "signal_conflict"
        elif setup_point is None:
            reject_reason = "no_new_setup_pivot"
        elif aoi is None:
            reject_reason = "aoi_unavailable"
        elif not aoi_contains:
            reject_reason = "aoi_reject"
        else:
            eligible = True

        interpretation = SignalInterpretation(
            direction=rf_direction,
            rf_class=rf_class,
            rf_direction=rf_direction,
            confidence=prediction.confidence,
            leg_direction=state.leg_direction,
            event=active_event,
            event_direction=event_direction,
            conflict=conflict,
            counter_trend=counter_trend,
            setup_kind=setup_kind,
            setup_confirm_index=setup_confirm_index,
            aoi=aoi,
            aoi_contains_price=aoi_contains,
            price=float(price),
            price_reference=price_reference,
            eligible=eligible,
            reject_reason=reject_reason,
        )

        if self._logger is not None:
            self._logger.info(
                "signal_interpretation",
                "strategy interpretation",
                **interpretation.as_fields(),
            )
            if conflict:
                self._logger.warning(
                    "signal_conflict",
                    "active structural event opposes the Random Forest direction; "
                    "no trade (direction is never flipped)",
                    rf_class=rf_class,
                    rf_direction=rf_direction,
                    event_type=active_event.event_type if active_event else None,
                    event_direction=event_direction,
                )
            if counter_trend and not self._allow_counter_trend:
                self._logger.info(
                    "counter_trend_rejected",
                    "counter-trend signal rejected (allow_counter_trend disabled)",
                    rf_class=rf_class,
                    direction=rf_direction,
                )
        return interpretation

    # -- helpers ---------------------------------------------------------- #
    @staticmethod
    def _active_event(state: StructureState, evaluation_index: int) -> StructureEvent | None:
        for event in reversed(state.events):
            if event.detect_index == evaluation_index:
                return event
        return None

    @staticmethod
    def _setup_point(state: StructureState, setup_kind: str | None):
        if setup_kind is None:
            return None
        for point in reversed(state.new_points):
            if point.kind == setup_kind:
                return point
        return None
