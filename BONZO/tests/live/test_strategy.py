"""Strategy-interpretation tests: mapping, conflict, counter-trend, eligibility."""

from __future__ import annotations

import pytest

from bonzo.live.strategy import DIRECTION_BY_CLASS, SignalInterpreter
from bonzo.live.structure import (
    DIRECTION_BUY,
    DIRECTION_SELL,
    EVENT_BOS,
    EVENT_CHOCH,
)

from helpers import event, point, prediction, state

_INDEX = 20


def _buy_state(*, new_points=None, events=(), points=None):
    points = points or (
        point("HH", 2000.0, 10, raw_id=1),
        point("HL", 1900.0, 14, raw_id=2),
        point("HH", 2100.0, 18, raw_id=3),
        point("HL", 1950.0, 20, raw_id=4),
    )
    if new_points is None:
        new_points = (point("HL", 1950.0, 20, raw_id=4),)
    return state(points=points, new_points=new_points, events=events, leg_direction=DIRECTION_BUY)


def _sell_state(*, new_points=None, events=(), points=None):
    points = points or (
        point("LH", 2100.0, 10, raw_id=1),
        point("LL", 1900.0, 14, raw_id=2),
        point("LL", 1800.0, 18, raw_id=3),
        point("LH", 2000.0, 20, raw_id=4),
    )
    if new_points is None:
        new_points = (point("LH", 2000.0, 20, raw_id=4),)
    return state(points=points, new_points=new_points, events=events, leg_direction=DIRECTION_SELL)


def _interpret(rf_class, st, *, price, allow_counter_trend=True, index=_INDEX):
    interpreter = SignalInterpreter(allow_counter_trend=allow_counter_trend)
    return interpreter.interpret(
        prediction(rf_class),
        st,
        evaluation_index=index,
        price=price,
        price_reference="completed_close",
    )


@pytest.mark.parametrize("rf_class", sorted(DIRECTION_BY_CLASS))
def test_rf_class_maps_to_exact_direction(rf_class):
    st = _buy_state() if DIRECTION_BY_CLASS[rf_class] == DIRECTION_BUY else _sell_state()
    result = _interpret(rf_class, st, price=1990.0)
    assert result.direction == DIRECTION_BY_CLASS[rf_class]
    assert result.rf_direction == DIRECTION_BY_CLASS[rf_class]


def test_bullish_bos_matches_rf_direction_no_conflict():
    bos = event(EVENT_BOS, DIRECTION_BUY, 2100.0, _INDEX)
    result = _interpret("HL_TO_HH", _buy_state(events=(bos,)), price=1990.0)
    assert result.conflict is False
    assert result.event_direction == DIRECTION_BUY
    assert result.eligible is True


def test_bearish_choch_conflicts_with_bullish_rf_and_blocks_entry():
    choch = event(EVENT_CHOCH, DIRECTION_SELL, 1900.0, _INDEX)
    result = _interpret("HL_TO_HH", _buy_state(events=(choch,)), price=1990.0)
    assert result.conflict is True
    assert result.eligible is False
    assert result.reject_reason == "signal_conflict"
    assert result.direction == DIRECTION_BUY  # never flipped


def test_conflicting_event_never_flips_a_sell_direction():
    bos = event(EVENT_BOS, DIRECTION_BUY, 2100.0, _INDEX)
    result = _interpret("HH_TO_HL", _sell_state(events=(bos,)), price=1970.0)
    assert result.conflict is True
    assert result.direction == DIRECTION_SELL
    assert result.eligible is False


def test_stale_event_from_an_earlier_candle_is_ignored():
    stale = event(EVENT_BOS, DIRECTION_BUY, 2100.0, _INDEX - 3)
    result = _interpret("HL_TO_HH", _buy_state(events=(stale,)), price=1990.0)
    assert result.event is None
    assert result.conflict is False
    assert result.eligible is True


def test_counter_trend_enabled_allows_hh_to_hl_sell():
    points = (
        point("LH", 2100.0, 10, raw_id=1),
        point("LL", 1900.0, 14, raw_id=2),
        point("LL", 1850.0, 18, raw_id=3),
        point("HH", 2000.0, 20, raw_id=4),
    )
    st = _sell_state(points=points, new_points=(point("HH", 2000.0, 20, raw_id=4),))
    result = _interpret("HH_TO_HL", st, price=1990.0, allow_counter_trend=True)
    assert result.counter_trend is True
    assert result.eligible is True


def test_counter_trend_disabled_rejects_hh_to_hl_sell():
    points = (
        point("LH", 2100.0, 10, raw_id=1),
        point("LL", 1900.0, 14, raw_id=2),
        point("LL", 1850.0, 18, raw_id=3),
        point("HH", 2000.0, 20, raw_id=4),
    )
    st = _sell_state(points=points, new_points=(point("HH", 2000.0, 20, raw_id=4),))
    result = _interpret("HH_TO_HL", st, price=1990.0, allow_counter_trend=False)
    assert result.counter_trend is True
    assert result.eligible is False
    assert result.reject_reason == "counter_trend_disabled"


def test_counter_trend_disabled_rejects_ll_to_lh_buy():
    points = (
        point("HH", 2000.0, 10, raw_id=1),
        point("HL", 1900.0, 14, raw_id=2),
        point("HH", 2100.0, 18, raw_id=3),
        point("LL", 1950.0, 20, raw_id=4),
    )
    st = _buy_state(points=points, new_points=(point("LL", 1950.0, 20, raw_id=4),))
    result = _interpret("LL_TO_LH", st, price=1990.0, allow_counter_trend=False)
    assert result.eligible is False
    assert result.reject_reason == "counter_trend_disabled"


def test_counter_trend_disabled_keeps_aligned_classes_eligible():
    result = _interpret("HL_TO_HH", _buy_state(), price=1990.0, allow_counter_trend=False)
    assert result.counter_trend is False
    assert result.eligible is True


def test_aoi_rejection_when_price_outside_band():
    result = _interpret("HL_TO_HH", _buy_state(), price=2060.0)
    assert result.eligible is False
    assert result.reject_reason == "aoi_reject"
    assert result.direction == DIRECTION_BUY  # rejected setup is not reversed


def test_no_new_setup_pivot_blocks_entry():
    result = _interpret("HL_TO_HH", _buy_state(new_points=()), price=1990.0)
    assert result.eligible is False
    assert result.reject_reason == "no_new_setup_pivot"


def test_missing_anchor_yields_aoi_unavailable():
    points = (
        point("HL", 1900.0, 14, raw_id=1),
        point("HL", 1950.0, 20, raw_id=2),  # no HH anchor
    )
    st = _buy_state(points=points, new_points=(point("HL", 1950.0, 20, raw_id=2),))
    result = _interpret("HL_TO_HH", st, price=1990.0)
    assert result.eligible is False
    assert result.reject_reason == "aoi_unavailable"


def test_interpretation_exposes_aoi_and_setup_fields():
    result = _interpret("LH_TO_LL", _sell_state(), price=1970.0)
    assert result.eligible is True
    assert result.setup_kind == "LH"
    assert result.setup_confirm_index == 20
    assert result.aoi is not None
    assert result.aoi_contains_price is True
    assert result.as_fields()["direction"] == DIRECTION_SELL
