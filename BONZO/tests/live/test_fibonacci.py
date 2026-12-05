"""Fibonacci AOI tests: anchors, arithmetic, membership and causality."""

from __future__ import annotations

import pytest

from bonzo.live.fibonacci import FibonacciAOIEngine
from bonzo.live.structure import DIRECTION_BUY, DIRECTION_NONE, DIRECTION_SELL

from helpers import point, state


def _bullish_state(*, extra=()):
    points = (
        point("HH", 2000.0, 10, raw_id=1),
        point("HL", 1900.0, 14, raw_id=2),
        point("HH", 2100.0, 18, raw_id=3),
        point("HL", 1950.0, 20, raw_id=4),
    ) + tuple(extra)
    return state(points=points, new_points=(points[-1],), leg_direction=DIRECTION_BUY)


def _bearish_state(*, extra=()):
    points = (
        point("LH", 2100.0, 10, raw_id=1),
        point("LL", 1900.0, 14, raw_id=2),
        point("LL", 1800.0, 18, raw_id=3),
        point("LH", 2000.0, 20, raw_id=4),
    ) + tuple(extra)
    return state(points=points, new_points=(points[-1],), leg_direction=DIRECTION_SELL)


def test_bullish_aoi_uses_previous_hl_and_recent_hh():
    engine = FibonacciAOIEngine()
    aoi = engine.compute(_bullish_state(), DIRECTION_BUY, setup_confirm_index=20)
    assert aoi is not None
    assert aoi.lower_anchor.kind == "HL" and aoi.lower_anchor.price == 1900.0
    assert aoi.upper_anchor.kind == "HH" and aoi.upper_anchor.price == 2100.0
    # R = 200 -> fib_50 = 2000, fib_618 = 2100 - 0.618*200 = 1976.4
    assert aoi.fib_50 == pytest.approx(2000.0)
    assert aoi.fib_618 == pytest.approx(1976.4)
    assert aoi.lower_bound == pytest.approx(1976.4)
    assert aoi.upper_bound == pytest.approx(2000.0)


def test_bearish_aoi_uses_previous_lh_and_recent_ll():
    engine = FibonacciAOIEngine()
    aoi = engine.compute(_bearish_state(), DIRECTION_SELL, setup_confirm_index=20)
    assert aoi is not None
    assert aoi.upper_anchor.kind == "LH" and aoi.upper_anchor.price == 2100.0
    assert aoi.lower_anchor.kind == "LL" and aoi.lower_anchor.price == 1800.0
    # R = 300 -> fib_50 = 1950, fib_618 = 1800 + 0.618*300 = 1985.4
    assert aoi.fib_50 == pytest.approx(1950.0)
    assert aoi.fib_618 == pytest.approx(1985.4)
    assert aoi.lower_bound == pytest.approx(1950.0)
    assert aoi.upper_bound == pytest.approx(1985.4)


def test_aoi_boundaries_are_inclusive():
    engine = FibonacciAOIEngine()
    aoi = engine.compute(_bullish_state(), DIRECTION_BUY, 20)
    assert aoi.contains(1976.4)  # fib_618 boundary
    assert aoi.contains(2000.0)  # fib_50 boundary
    assert aoi.contains(1990.0)
    assert not aoi.contains(1976.3)
    assert not aoi.contains(2000.1)


def test_aoi_membership_for_bearish_direction():
    engine = FibonacciAOIEngine()
    aoi = engine.compute(_bearish_state(), DIRECTION_SELL, 20)
    assert aoi.contains(1950.0)
    assert aoi.contains(1985.4)
    assert aoi.contains(1970.0)
    assert not aoi.contains(1949.9)
    assert not aoi.contains(1985.5)


def test_missing_anchor_returns_none():
    engine = FibonacciAOIEngine()
    # bullish needs an HH; provide only HL anchors
    points = (point("HL", 1900.0, 14, raw_id=1), point("HL", 1950.0, 20, raw_id=2))
    st = state(points=points, new_points=(points[-1],))
    assert engine.compute(st, DIRECTION_BUY, 20) is None


def test_non_positive_range_returns_none():
    engine = FibonacciAOIEngine()
    points = (
        point("HH", 1900.0, 10, raw_id=1),  # HH below the HL -> non-positive range
        point("HL", 2000.0, 14, raw_id=2),
        point("HL", 1950.0, 20, raw_id=3),
    )
    st = state(points=points, new_points=(points[-1],))
    assert engine.compute(st, DIRECTION_BUY, 20) is None


def test_future_pivot_is_never_used_as_anchor():
    engine = FibonacciAOIEngine()
    future = point("HH", 2500.0, 25, raw_id=9)  # confirmed AFTER the setup
    aoi = engine.compute(_bullish_state(extra=(future,)), DIRECTION_BUY, 20)
    assert aoi is not None
    assert aoi.upper_anchor.price == 2100.0  # the confirm<=20 HH, not 2500
    assert aoi.upper_anchor.confirm_index == 18


def test_none_direction_returns_none():
    engine = FibonacciAOIEngine()
    assert engine.compute(_bullish_state(), DIRECTION_NONE, 20) is None


def test_as_dict_exposes_both_anchors_and_bounds():
    engine = FibonacciAOIEngine()
    aoi = engine.compute(_bullish_state(), DIRECTION_BUY, 20)
    payload = aoi.as_dict()
    assert payload["lower_anchor_price"] == 1900.0
    assert payload["upper_anchor_price"] == 2100.0
    assert payload["lower_bound"] == pytest.approx(1976.4)
    assert payload["upper_bound"] == pytest.approx(2000.0)
