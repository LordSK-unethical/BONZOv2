"""Execution tests against a mocked MT5: truth table, safeguards, reconciliation.

No real orders are ever sent: every M5 interaction goes through ``MockMT5``.
"""

from __future__ import annotations

import pytest

from bonzo.live.config import MT5Config
from bonzo.live.execution import (
    ACTION_BLOCKED_DEMO,
    ACTION_CLOSE_FAILED,
    ACTION_DISABLED,
    ACTION_EXPOSURE_BLOCK,
    ACTION_HOLD,
    ACTION_NO_ACTION,
    ACTION_OPEN,
    ACTION_OPEN_FAILED,
    ACTION_REVERSE,
    ACTION_SPREAD_BLOCK,
    ExecutionEngine,
    ExecutionError,
)
from bonzo.live.mt5_interface import (
    ACCOUNT_TRADE_MODE_DEMO,
    ACCOUNT_TRADE_MODE_REAL,
    AccountInfo,
    Tick,
)

from helpers import interpretation
from mock_mt5 import MockMT5

MAGIC = 4242


def _config(**overrides) -> MT5Config:
    payload = dict(
        symbol="XAUUSD",
        window_bars=800,
        warmup_bars=800,
        magic=MAGIC,
        lot=0.01,
        max_spread_points=60.0,
        max_open_positions=1,
        trading_enabled=True,
        demo_only=True,
    )
    payload.update(overrides)
    return MT5Config(**payload)


def _engine(mock: MockMT5, config: MT5Config, test_logger) -> ExecutionEngine:
    return ExecutionEngine(mock, config, test_logger)


def test_trading_disabled_submits_nothing(test_logger):
    mock = MockMT5()
    engine = _engine(mock, _config(trading_enabled=False), test_logger)
    outcome = engine.execute(interpretation("BUY"))
    assert outcome.action == ACTION_DISABLED
    assert outcome.authorized is False
    assert mock.order_calls == []


def test_demo_only_rejects_real_account(test_logger):
    account = AccountInfo(login=1, server="Live", currency="USD", leverage=100, trade_mode=ACCOUNT_TRADE_MODE_REAL)
    mock = MockMT5(account=account)
    engine = _engine(mock, _config(), test_logger)
    with pytest.raises(ExecutionError):
        engine.validate_account(account)

    outcome = engine.execute(interpretation("BUY"))
    assert outcome.action == ACTION_BLOCKED_DEMO
    assert outcome.reason == "not_demo_account"
    assert mock.order_calls == []


def test_unverifiable_account_fails_closed(test_logger):
    mock = MockMT5()
    mock.account = None
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("BUY"))
    assert outcome.action == ACTION_BLOCKED_DEMO
    assert outcome.reason == "account_unavailable"
    assert mock.order_calls == []


def test_open_buy_when_flat(test_logger):
    mock = MockMT5()
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("BUY"))
    assert outcome.action == ACTION_OPEN
    assert outcome.position_side == "BUY"
    assert outcome.open_result.ok
    assert len(engine.bot_positions()) == 1


def test_open_sell_when_flat(test_logger):
    mock = MockMT5()
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("SELL"))
    assert outcome.action == ACTION_OPEN
    assert outcome.position_side == "SELL"
    assert len(engine.bot_positions()) == 1


def test_hold_buy_when_already_long(test_logger):
    mock = MockMT5()
    mock.add_position(ticket=1, direction="BUY", magic=MAGIC)
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("BUY"))
    assert outcome.action == ACTION_HOLD
    assert len(mock.order_calls) == 0


def test_hold_sell_when_already_short(test_logger):
    mock = MockMT5()
    mock.add_position(ticket=1, direction="SELL", magic=MAGIC)
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("SELL"))
    assert outcome.action == ACTION_HOLD
    assert len(mock.order_calls) == 0


def test_buy_to_sell_reversal(test_logger):
    mock = MockMT5()
    mock.add_position(ticket=1, direction="BUY", magic=MAGIC)
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("SELL"))
    assert outcome.action == ACTION_REVERSE
    assert outcome.position_side == "SELL"
    assert outcome.close_result.ok and outcome.open_result.ok
    assert [p.type for p in engine.bot_positions()] and engine.bot_positions()[0].is_sell


def test_sell_to_buy_reversal(test_logger):
    mock = MockMT5()
    mock.add_position(ticket=1, direction="SELL", magic=MAGIC)
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("BUY"))
    assert outcome.action == ACTION_REVERSE
    assert outcome.position_side == "BUY"
    assert engine.bot_positions()[0].is_buy


def test_failed_close_aborts_reversal(test_logger):
    mock = MockMT5()
    mock.add_position(ticket=1, direction="BUY", magic=MAGIC)
    mock.close_should_fail = True
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("SELL"))
    assert outcome.action == ACTION_CLOSE_FAILED
    assert outcome.reason == "close_not_confirmed"
    # the existing position is untouched and no reverse order was sent
    positions = engine.bot_positions()
    assert len(positions) == 1 and positions[0].is_buy
    assert all("position" in call for call in mock.order_calls)


def test_failed_open_when_flat(test_logger):
    mock = MockMT5()
    mock.open_should_fail = True
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("BUY"))
    assert outcome.action == ACTION_OPEN_FAILED
    assert outcome.reason == "open_rejected"
    assert engine.bot_positions() == []


def test_reverse_open_failure_leaves_flat(test_logger):
    mock = MockMT5()
    mock.add_position(ticket=1, direction="BUY", magic=MAGIC)
    mock.open_should_fail = True
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("SELL"))
    assert outcome.action == ACTION_OPEN_FAILED
    assert outcome.close_result.ok
    assert engine.bot_positions() == []


def test_duplicate_signal_does_not_open_twice(test_logger):
    mock = MockMT5()
    engine = _engine(mock, _config(), test_logger)
    first = engine.execute(interpretation("BUY"))
    second = engine.execute(interpretation("BUY"))
    assert first.action == ACTION_OPEN
    assert second.action == ACTION_HOLD
    open_calls = [call for call in mock.order_calls if "position" not in call]
    assert len(open_calls) == 1


def test_ineligible_setup_is_no_action(test_logger):
    mock = MockMT5()
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("BUY", eligible=False, reject_reason="aoi_reject"))
    assert outcome.action == ACTION_NO_ACTION
    assert outcome.reason == "aoi_reject"
    assert mock.order_calls == []


def test_spread_block(test_logger):
    mock = MockMT5(tick=Tick(time=1, bid=2000.0, ask=2010.0, last=2005.0, volume=1))
    engine = _engine(mock, _config(), test_logger)
    outcome = engine.execute(interpretation("BUY"))
    assert outcome.action == ACTION_SPREAD_BLOCK
    assert outcome.spread_points == pytest.approx(1000.0)
    assert mock.order_calls == []


def test_exposure_block(test_logger):
    mock = MockMT5()
    mock.add_position(ticket=1, direction="BUY", magic=MAGIC)
    mock.add_position(ticket=2, direction="BUY", magic=MAGIC)
    engine = _engine(mock, _config(max_open_positions=1), test_logger)
    outcome = engine.execute(interpretation("BUY"))
    assert outcome.action == ACTION_EXPOSURE_BLOCK
    assert mock.order_calls == []


def test_unrelated_position_is_never_touched(test_logger):
    mock = MockMT5()
    manual = mock.add_position(ticket=99, direction="SELL", magic=777, symbol="XAUUSD")
    engine = _engine(mock, _config(), test_logger)
    assert engine.bot_positions() == []  # foreign magic excluded

    outcome = engine.execute(interpretation("BUY"))
    assert outcome.action == ACTION_OPEN
    # the manual position survives and no order referenced it
    remaining = {p.ticket: p for p in mock.positions}
    assert manual.ticket in remaining and remaining[manual.ticket].magic == 777
    assert all(call.get("position") != manual.ticket for call in mock.order_calls)


def test_reconcile_reflects_actual_positions(test_logger):
    mock = MockMT5()
    engine = _engine(mock, _config(), test_logger)
    engine.execute(interpretation("BUY"))
    reconciled = engine.reconcile()
    assert len(reconciled) == 1
    mock.positions.clear()  # simulate a position closed elsewhere
    assert engine.reconcile() == []
