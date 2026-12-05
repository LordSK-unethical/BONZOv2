"""Structural-intelligence tests: pivots, confirmation delay, leg, BOS, CHoCH."""

from __future__ import annotations

import pandas as pd
import pytest

from bonzo.live.structure import (
    DIRECTION_BUY,
    DIRECTION_SELL,
    EVENT_BOS,
    EVENT_CHOCH,
    PIVOT_HIGH,
    PIVOT_LOW,
    StructureAnalyzer,
)

from helpers import close_frame, raw_pivots

N = 25


def _rows():
    """Fourteen-bar alternating pivots -> "", "", HH, HL, LH, LL."""

    return [
        {"raw_id": 0, "pivot_type": PIVOT_HIGH, "pivot_index": 2, "pivot_price": 110.0},
        {"raw_id": 1, "pivot_type": PIVOT_LOW, "pivot_index": 5, "pivot_price": 100.0},
        {"raw_id": 2, "pivot_type": PIVOT_HIGH, "pivot_index": 8, "pivot_price": 120.0},
        {"raw_id": 3, "pivot_type": PIVOT_LOW, "pivot_index": 11, "pivot_price": 105.0},
        {"raw_id": 4, "pivot_type": PIVOT_HIGH, "pivot_index": 14, "pivot_price": 115.0},
        {"raw_id": 5, "pivot_type": PIVOT_LOW, "pivot_index": 17, "pivot_price": 95.0},
    ]


def _flat_frame(closes=None, n: int = N) -> pd.DataFrame:
    return close_frame([110.0] * n if closes is None else closes)


def _analyze(closes=None, n: int = N):
    analyzer = StructureAnalyzer()
    frame = _flat_frame(closes, n)
    return analyzer.analyze(frame, raw_pivots(_rows()))


def test_high_low_classification_sequence():
    state = _analyze()
    assert [p.kind for p in state.points] == ["", "", "HH", "HL", "LH", "LL"]
    assert state.last_high.kind == "LH"
    assert state.last_low.kind == "LL"
    assert state.trend == "BEARISH"


def test_current_leg_follows_the_latest_confirmed_point():
    state = _analyze()
    assert state.last_point.kind == "LL"
    assert state.leg_direction == DIRECTION_BUY  # a confirmed low starts an up leg


def test_pivot_is_unavailable_before_its_confirmation_bar():
    analyzer = StructureAnalyzer()
    rows = raw_pivots(_rows())

    before = analyzer.analyze(_flat_frame(n=10), rows)  # indices 0..9
    kinds_before = [p.raw_id for p in before.points]
    assert kinds_before == [0, 1]  # pivots confirming at 4 and 7 only
    assert all(p.confirm_index <= 9 for p in before.points)

    at_confirmation = analyzer.analyze(_flat_frame(n=11), rows)  # +index 10
    assert [p.raw_id for p in at_confirmation.points] == [0, 1, 2]


def test_new_points_only_contain_pivots_confirmed_on_the_last_bar():
    assert _analyze().new_points == ()  # no pivot confirms at index 24
    state = _analyze(n=20)  # raw_id 5 confirms at index 19 == last bar
    assert [p.raw_id for p in state.new_points] == [5]
    assert state.new_points[0].kind == "LL"


def test_bullish_bos_and_bearish_choch_detection():
    closes = [110.0] * N
    closes[14] = 130.0  # close breaks above the HH(120) -> BOS (trend bullish)
    closes[15] = 131.0  # same break again: must NOT create a second event
    closes[16] = 95.0  # close breaks below the HL(105) -> CHoCH (against trend)
    state = _analyze(closes)

    events = [(e.event_type, e.direction, e.broken_level, e.detect_index) for e in state.events]
    assert events == [
        (EVENT_BOS, DIRECTION_BUY, 120.0, 14),
        (EVENT_CHOCH, DIRECTION_SELL, 105.0, 16),
    ]


def test_no_duplicate_events_on_repeated_breaks():
    closes = [110.0] * N
    closes[14] = 130.0
    closes[15] = 131.0
    # index 16 confirms a *new* high (LH 115) but the close stays below it, so
    # the single break of HH(120) must not be regenerated.
    state = _analyze(closes)
    buy_events = [e for e in state.events if e.direction == DIRECTION_BUY]
    assert len(buy_events) == 1
    assert buy_events[0].level_id == 2


def test_event_carries_level_id_and_confirmation():
    closes = [110.0] * N
    closes[14] = 130.0
    state = _analyze(closes)
    bos = next(e for e in state.events if e.event_type == EVENT_BOS)
    assert bos.level_id == 2  # raw_id of the broken HH pivot
    assert bos.confirmed is True
    assert bos.detect_index == 14
    assert bos.detect_time == pd.Timestamp(bos.detect_time)


def test_prefix_invariance_of_structure():
    analyzer = StructureAnalyzer()
    rows = raw_pivots(_rows())
    full = analyzer.analyze(_flat_frame(), rows)

    k = 16
    prefix = analyzer.analyze(_flat_frame(n=k + 1), rows)
    expected_points = [(p.raw_id, p.kind) for p in full.points if p.confirm_index <= k]
    assert [(p.raw_id, p.kind) for p in prefix.points] == expected_points
    expected_events = [
        (e.event_type, e.direction, e.detect_index)
        for e in full.events
        if e.detect_index <= k
    ]
    assert [
        (e.event_type, e.direction, e.detect_index) for e in prefix.events
    ] == expected_events


def test_dual_pivot_rows_are_excluded():
    rows = _rows()
    rows[2]["dual_pivot"] = True
    analyzer = StructureAnalyzer()
    state = analyzer.analyze(_flat_frame(), raw_pivots(rows))
    assert all(p.raw_id != 2 for p in state.points)


def test_empty_pivots_returns_neutral_state():
    analyzer = StructureAnalyzer()
    empty = raw_pivots([])
    state = analyzer.analyze(_flat_frame(), empty)
    assert state.leg_direction == "NONE"
    assert state.points == ()
