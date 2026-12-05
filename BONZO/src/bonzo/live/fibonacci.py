"""Fibonacci retracement AOI validation.

The Area Of Interest (AOI) is a trade **eligibility filter**: a structural setup
must have price inside the retracement band before it can become an eligible
BUY/SELL.  Anchor definitions follow the user specification exactly and are
never changed here.

Bullish (BUY) — when evaluating a new bullish setup::

    L = previous confirmed HL price      (lower anchor)
    H = most recent confirmed HH price   (upper anchor)
    R = H - L
    fib_50  = H - 0.50  * R
    fib_618 = H - 0.618 * R
    AOI     = [fib_618, fib_50]

Bearish (SELL) — when evaluating a new bearish setup::

    H = previous confirmed LH price      (upper anchor)
    L = most recent confirmed LL price   (lower anchor)
    R = H - L
    fib_50  = L + 0.50  * R
    fib_618 = L + 0.618 * R
    AOI     = [fib_50, fib_618]

Only confirmed structural anchors are used; the engine returns ``None`` (never
fabricates an AOI) when a required anchor is unavailable or the range is
non-positive.
"""

from __future__ import annotations

from dataclasses import dataclass

from .logging_utils import BonzoLogger
from .structure import (
    DIRECTION_BUY,
    DIRECTION_SELL,
    StructuralPoint,
    StructureState,
)


@dataclass(frozen=True)
class FibonacciAOI:
    direction: str
    lower_anchor: StructuralPoint
    upper_anchor: StructuralPoint
    fib_50: float
    fib_618: float

    @property
    def lower_bound(self) -> float:
        return min(self.fib_50, self.fib_618)

    @property
    def upper_bound(self) -> float:
        return max(self.fib_50, self.fib_618)

    def contains(self, price: float) -> bool:
        return self.lower_bound <= float(price) <= self.upper_bound

    def as_dict(self) -> dict[str, float | str]:
        return {
            "direction": self.direction,
            "lower_anchor_kind": self.lower_anchor.kind,
            "lower_anchor_price": self.lower_anchor.price,
            "lower_anchor_time": str(self.lower_anchor.confirm_time),
            "upper_anchor_kind": self.upper_anchor.kind,
            "upper_anchor_price": self.upper_anchor.price,
            "upper_anchor_time": str(self.upper_anchor.confirm_time),
            "fib_50": self.fib_50,
            "fib_618": self.fib_618,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
        }


class FibonacciAOIEngine:
    """Compute the AOI for a setup given a causal structural state."""

    def __init__(self, logger: BonzoLogger | None = None) -> None:
        self._logger = logger

    def compute(self, state: StructureState, direction: str, setup_confirm_index: int) -> FibonacciAOI | None:
        if direction == DIRECTION_BUY:
            aoi = self._bullish(state, setup_confirm_index)
        elif direction == DIRECTION_SELL:
            aoi = self._bearish(state, setup_confirm_index)
        else:
            return None
        if aoi is None and self._logger is not None:
            self._logger.info(
                "fib_aoi_unavailable",
                "Fibonacci AOI could not be computed (missing/invalid anchors)",
                direction=direction,
                setup_confirm_index=int(setup_confirm_index),
            )
        elif aoi is not None and self._logger is not None:
            self._logger.info("fib_aoi", "Fibonacci AOI computed", **aoi.as_dict())
        return aoi

    # -- direction helpers ------------------------------------------------ #
    def _bullish(self, state: StructureState, setup_confirm_index: int) -> FibonacciAOI | None:
        upper = self._latest(state, ("HH",), setup_confirm_index, inclusive=True)
        lower = self._latest(state, ("HL",), setup_confirm_index, inclusive=False)
        if upper is None or lower is None:
            return None
        range_ = upper.price - lower.price
        if not range_ > 0:
            return None
        return FibonacciAOI(
            direction=DIRECTION_BUY,
            lower_anchor=lower,
            upper_anchor=upper,
            fib_50=upper.price - 0.50 * range_,
            fib_618=upper.price - 0.618 * range_,
        )

    def _bearish(self, state: StructureState, setup_confirm_index: int) -> FibonacciAOI | None:
        upper = self._latest(state, ("LH",), setup_confirm_index, inclusive=False)
        lower = self._latest(state, ("LL",), setup_confirm_index, inclusive=True)
        if upper is None or lower is None:
            return None
        range_ = upper.price - lower.price
        if not range_ > 0:
            return None
        return FibonacciAOI(
            direction=DIRECTION_SELL,
            lower_anchor=lower,
            upper_anchor=upper,
            fib_50=lower.price + 0.50 * range_,
            fib_618=lower.price + 0.618 * range_,
        )

    @staticmethod
    def _latest(
        state: StructureState,
        kinds: tuple[str, ...],
        setup_confirm_index: int,
        *,
        inclusive: bool,
    ) -> StructuralPoint | None:
        candidates = state.points_of_kind(kinds)
        if inclusive:
            candidates = [p for p in candidates if p.confirm_index <= setup_confirm_index]
        else:
            candidates = [p for p in candidates if p.confirm_index < setup_confirm_index]
        if not candidates:
            return None
        # points are stored in confirmation order; the last one is the most recent
        return candidates[-1]
