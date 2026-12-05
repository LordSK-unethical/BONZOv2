"""End-to-end engine tests: cycle orchestration, dedup, startup validation, recovery."""

from __future__ import annotations

import pytest

from bonzo.live.config import Level1Config, LoggingConfig, MT5Config
from bonzo.live.engine import BonzoLevel1Engine
from bonzo.structural.config import STRUCTURAL_CLASSES

from mock_mt5 import MockMT5, make_candles

WINDOW = 800
WARMUP = 800


def _config(tmp_path, model_paths, **overrides) -> Level1Config:
    mt5 = dict(
        symbol="XAUUSD",
        window_bars=WINDOW,
        warmup_bars=WARMUP,
        poll_seconds=0.0,
        reconnect_seconds=0.0,
        trading_enabled=False,
        demo_only=True,
    )
    mt5.update(overrides)
    return Level1Config(
        model=model_paths,
        mt5=MT5Config(**mt5),
        logging=LoggingConfig(console=False, log_dir=str(tmp_path / "logs")),
    )


def _seeded_mock(total: int = 1000) -> MockMT5:
    candles = make_candles(total)
    forming = make_candles(1, start=candles[-1].time + 300)[0]
    return MockMT5(candles=candles, forming=forming)


def _append(mock: MockMT5, count: int) -> None:
    start = mock.completed[-1].time + 300
    more = make_candles(count, start=start)
    mock.completed.extend(more)
    mock.forming = make_candles(1, start=more[-1].time + 300)[0]


def test_build_seeds_window_and_passes_startup_validation(tmp_path, model_paths, test_logger):
    mock = _seeded_mock()
    engine = BonzoLevel1Engine.build(_config(tmp_path, model_paths), mock, test_logger)
    assert len(engine.window) == WINDOW
    engine.startup_validation()  # must not raise
    engine.shutdown()


def test_insufficient_history_fails_startup_validation(tmp_path, model_paths, test_logger):
    mock = MockMT5(candles=make_candles(100))
    engine = BonzoLevel1Engine.build(_config(tmp_path, model_paths), mock, test_logger)
    assert engine.window.ready is False
    with pytest.raises(RuntimeError):
        engine.startup_validation()
    engine.shutdown()


def test_one_cycle_per_new_completed_candle(tmp_path, model_paths, test_logger):
    mock = _seeded_mock()
    engine = BonzoLevel1Engine.build(_config(tmp_path, model_paths), mock, test_logger)
    _append(mock, 3)

    results = engine.process_pending()
    assert len(results) == 3
    for result in results:
        assert result.prediction.predicted_class in STRUCTURAL_CLASSES
        assert result.outcome.action == "disabled"  # trading disabled by default
        assert "final_direction" in result.status
        assert result.status["rf_class"] == result.prediction.predicted_class
    engine.shutdown()


def test_completed_candle_is_never_processed_twice(tmp_path, model_paths, test_logger):
    mock = _seeded_mock()
    engine = BonzoLevel1Engine.build(_config(tmp_path, model_paths), mock, test_logger)
    _append(mock, 2)

    first = engine.process_pending()
    assert len(first) == 2
    second = engine.process_pending()  # no new candles
    assert second == []
    engine.shutdown()


def test_newly_completed_candle_advances_the_window(tmp_path, model_paths, test_logger):
    mock = _seeded_mock()
    engine = BonzoLevel1Engine.build(_config(tmp_path, model_paths), mock, test_logger)
    before = engine.window.last_time
    _append(mock, 1)
    engine.process_pending()
    assert engine.window.last_time > before
    assert len(engine.window) == WINDOW  # warm-up bound preserved
    engine.shutdown()


def test_recovery_reseeds_after_temporary_failure(tmp_path, model_paths, test_logger):
    mock = _seeded_mock()
    engine = BonzoLevel1Engine.build(_config(tmp_path, model_paths), mock, test_logger)

    mock.fail_rates = True
    with pytest.raises(RuntimeError):
        engine.process_pending()

    mock.fail_rates = False
    assert engine._recover(1) is True
    assert engine.window.ready
    engine.shutdown()


def test_resolve_price_defaults_to_completed_close(tmp_path, model_paths, test_logger):
    mock = _seeded_mock()
    engine = BonzoLevel1Engine.build(_config(tmp_path, model_paths), mock, test_logger)
    frame = engine.window.frame()
    prediction = type("P", (), {"predicted_class": "HL_TO_HH"})()
    price, reference = engine._resolve_price(frame, prediction)
    assert reference == "completed_close"
    assert price == pytest.approx(float(frame["close"].iloc[-1]))
    engine.shutdown()
