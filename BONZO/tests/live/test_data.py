"""Data-layer tests: completeness, ordering, rolling window and reconnect."""

from __future__ import annotations

import pytest

from bonzo.live.config import MT5Config
from bonzo.live.data import DataError, MT5DataFeed, RollingCandleWindow
from bonzo.live.mt5_interface import Candle

from mock_mt5 import MockMT5, make_candles


def _config(**overrides) -> MT5Config:
    payload = {"symbol": "XAUUSD", "window_bars": 800, "warmup_bars": 800}
    payload.update(overrides)
    return MT5Config(**payload)


def _feed(mock: MockMT5, config: MT5Config, logger) -> MT5DataFeed:
    feed = MT5DataFeed(mock, config, logger)
    feed.connect()
    return feed


def test_fetch_completed_excludes_forming_candle(test_logger):
    completed = make_candles(50)
    forming = make_candles(1, start=completed[-1].time + 300)[0]
    mock = MockMT5(candles=completed, forming=forming)
    feed = _feed(mock, _config(), test_logger)

    fetched = feed.fetch_completed(20)
    assert len(fetched) == 20
    assert all(candle.time != forming.time for candle in fetched)
    assert fetched[-1].time == completed[-1].time
    assert [c.time for c in fetched] == sorted(c.time for c in fetched)


def test_fetch_completed_requires_data(test_logger):
    mock = MockMT5(candles=[])
    feed = _feed(mock, _config(), test_logger)
    with pytest.raises(DataError):
        feed.fetch_completed(10)


def test_connect_rejects_untradeable_symbol(test_logger):
    mock = MockMT5(candles=make_candles(10), symbol_select_ok=False)
    feed = MT5DataFeed(mock, _config(), test_logger)
    with pytest.raises(DataError):
        feed.connect()


def test_window_advances_preserving_order_and_bounds():
    window = RollingCandleWindow(window_bars=5, warmup_bars=10)
    first = make_candles(10)
    added = window.seed(first)
    assert len(added) == 10
    assert window.last_time == first[-1].time
    assert window.window_bars == 5

    more = make_candles(3, start=first[-1].time + 300)
    new = window.update(more)
    assert len(new) == 3
    # warm-up bound enforced: never retains more than warmup_bars candles
    assert len(window) == 10
    assert window.candles()[-1].time == more[-1].time
    times = [candle.time for candle in window.candles()]
    assert times == sorted(times)


def test_window_skips_duplicate_and_ignores_stale():
    window = RollingCandleWindow(window_bars=3, warmup_bars=5)
    candles = make_candles(5)
    window.seed(candles)

    assert window.update([candles[-1]]) == []  # exact duplicate: skipped
    assert window.duplicates_skipped == 1
    assert window.update([candles[0]]) == []  # stale/older candle: ignored
    assert len(window) == 5


def test_window_raises_on_conflicting_duplicate():
    window = RollingCandleWindow(window_bars=3, warmup_bars=5)
    candles = make_candles(5)
    window.seed(candles)
    last = candles[-1]
    conflicting = Candle(
        time=last.time,
        open=last.open,
        high=last.high + 5.0,
        low=last.low,
        close=last.close,
        tick_volume=last.tick_volume,
        spread=last.spread,
        real_volume=0,
    )
    with pytest.raises(DataError):
        window.update([conflicting])


def test_window_detects_timestamp_gap():
    window = RollingCandleWindow(window_bars=2, warmup_bars=5)
    first = make_candles(2)
    window.seed(first)
    gapped = make_candles(1, start=first[-1].time + 600)  # skip one M5 bar
    window.update(gapped)
    assert len(window.gaps) == 1
    previous, step = window.gaps[0]
    assert previous == first[-1].time
    assert step == 600


def test_window_frame_columns():
    window = RollingCandleWindow(window_bars=3, warmup_bars=5)
    window.seed(make_candles(4))
    frame = window.frame()
    assert list(frame.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert len(frame) == 4


def test_feed_reconnect_reseeds(test_logger):
    completed = make_candles(30)
    forming = make_candles(1, start=completed[-1].time + 300)[0]
    mock = MockMT5(candles=completed, forming=forming)
    config = _config()
    feed = _feed(mock, config, test_logger)
    snapshot = feed.reconnect()
    assert snapshot.account.is_demo
    assert feed.fetch_completed(10)[0].time == completed[-10].time
