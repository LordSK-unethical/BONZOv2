"""Restart / recovery tests (spec §8, §9).

A Python restart (or EC2 reboot) must never implicitly grant permission to trade:
the persisted halt flag survives, and the reconciler reconstructs the real
terminal state before any further execution.
"""

from __future__ import annotations

import pytest

from bonzo.live.config import MT5Config
from bonzo.live.demo_execution import DEFAULT_TEST_MAGIC, DemoExecutionError, DemoExecutor
from bonzo.live.mt5_interface import ACCOUNT_TRADE_MODE_DEMO, AccountInfo
from bonzo.live.reconciliation import (
    ST_OPEN,
    ExecutionStateStore,
    Reconciler,
)

from mock_mt5 import MockMT5

MAGIC = DEFAULT_TEST_MAGIC


def _config() -> MT5Config:
    # Use the dedicated test magic so reconciliation tracks the demo position.
    return MT5Config(symbol="XAUUSD", magic=MAGIC)


def _mock() -> MockMT5:
    return MockMT5(
        account=AccountInfo(
            login=555,
            server="MetaQuotes-Demo",
            currency="USD",
            leverage=100,
            trade_mode=ACCOUNT_TRADE_MODE_DEMO,
            margin_free=100000.0,
        )
    )


def _state_path(tmp_path):
    return tmp_path / "state" / "execution_state.json"


def test_restart_reconstructs_open_position(tmp_path, test_logger):
    mock = _mock()
    config = _config()
    store = ExecutionStateStore(_state_path(tmp_path))
    executor = DemoExecutor(mock, config, test_logger, store, test_magic=MAGIC)
    opened = executor.submit("BUY", 0.01, confirmed=True)
    assert opened.ok

    # --- simulate a process restart: brand-new store loaded from disk ---
    restarted = ExecutionStateStore(_state_path(tmp_path))
    restored = restarted.get(opened.record.record_id)
    assert restored is not None and restored.position_id == opened.position.ticket

    report = Reconciler(mock, config, test_logger).reconcile(restarted)
    assert report.ok is True
    assert restarted.halted is False


def test_restart_with_vanished_position_halts_and_blocks_orders(tmp_path, test_logger):
    mock = _mock()
    config = _config()
    store = ExecutionStateStore(_state_path(tmp_path))
    executor = DemoExecutor(mock, config, test_logger, store, test_magic=MAGIC)
    opened = executor.submit("BUY", 0.01, confirmed=True)

    # The position disappears from the terminal without a closing deal.
    mock.positions = []

    restarted = ExecutionStateStore(_state_path(tmp_path))
    report = Reconciler(mock, config, test_logger).reconcile(restarted)
    assert report.ok is False
    assert restarted.halted is True

    # The persisted halt blocks a fresh executor after restart.
    reloaded = ExecutionStateStore(_state_path(tmp_path))
    assert reloaded.halted is True
    blocked = DemoExecutor(mock, config, test_logger, reloaded, test_magic=MAGIC)
    with pytest.raises(DemoExecutionError):
        blocked.submit("BUY", 0.01, confirmed=True)


def test_restart_does_not_resubmit_orders(tmp_path, test_logger):
    mock = _mock()
    config = _config()
    store = ExecutionStateStore(_state_path(tmp_path))
    executor = DemoExecutor(mock, config, test_logger, store, test_magic=MAGIC)
    executor.submit("BUY", 0.01, confirmed=True)
    calls_before = len(mock.order_calls)

    # Restart + reconcile must not place any new order.
    restarted = ExecutionStateStore(_state_path(tmp_path))
    Reconciler(mock, config, test_logger).reconcile(restarted)
    assert len(mock.order_calls) == calls_before


def test_open_record_state_survives_round_trip(tmp_path):
    store = ExecutionStateStore(_state_path(tmp_path))
    record = store.new_record(
        signal_id="s", symbol="XAUUSD", direction="BUY", volume=0.01, magic=MAGIC, comment="BONZO-DEMO-TEST"
    )
    store.update(record.record_id, state=ST_OPEN, position_id=1000, entry_price=2000.5)
    again = ExecutionStateStore(_state_path(tmp_path)).get(record.record_id)
    assert again.state == ST_OPEN
    assert again.position_id == 1000
    assert again.entry_price == 2000.5
