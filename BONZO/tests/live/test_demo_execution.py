"""Gated demo execution and cleanup tests (spec §7).

A successful API return is never treated as proof of execution: the executor
must confirm the real terminal position, must never resend after an ambiguous
timeout, and cleanup must only ever close the exact position the test created.
"""

from __future__ import annotations

import pytest

from bonzo.live.config import MT5Config
from bonzo.live.demo_execution import (
    DEFAULT_TEST_MAGIC,
    TEST_COMMENT,
    DemoExecutionError,
    DemoExecutor,
    validate_volume,
)
from bonzo.live.mt5_interface import (
    ACCOUNT_TRADE_MODE_DEMO,
    ACCOUNT_TRADE_MODE_REAL,
    AccountInfo,
    SymbolInfo,
    Tick,
)
from bonzo.live.reconciliation import (
    ST_ACCEPTED_NOT_FILLED,
    ST_OPEN,
    ST_ORDER_REJECTED,
    ExecutionStateStore,
)

from mock_mt5 import MockMT5


def _config() -> MT5Config:
    return MT5Config(symbol="XAUUSD", magic=20261205, max_spread_points=60.0)


def _mock(**kwargs) -> MockMT5:
    kwargs.setdefault("account", AccountInfo(
        login=555,
        server="MetaQuotes-Demo",
        currency="USD",
        leverage=100,
        trade_mode=ACCOUNT_TRADE_MODE_DEMO,
        margin_free=100000.0,
    ))
    return MockMT5(**kwargs)


def _executor(tmp_path, mock, test_logger, *, test_magic: int = DEFAULT_TEST_MAGIC) -> DemoExecutor:
    store = ExecutionStateStore(tmp_path / "state" / "execution_state.json")
    return DemoExecutor(mock, _config(), test_logger, store, test_magic=test_magic)


# -- preconditions ---------------------------------------------------------- #
def test_submit_requires_explicit_confirmation(tmp_path, test_logger):
    executor = _executor(tmp_path, _mock(), test_logger)
    with pytest.raises(DemoExecutionError):
        executor.submit("BUY", 0.01, confirmed=False)


def test_submit_refuses_live_account(tmp_path, test_logger):
    live = AccountInfo(
        login=1, server="Live", currency="USD", leverage=100, trade_mode=ACCOUNT_TRADE_MODE_REAL
    )
    executor = _executor(tmp_path, _mock(account=live), test_logger)
    with pytest.raises(DemoExecutionError):
        executor.submit("BUY", 0.01, confirmed=True)


def test_submit_refuses_when_store_halted(tmp_path, test_logger):
    executor = _executor(tmp_path, _mock(), test_logger)
    executor._store.halt("pending reconciliation")
    with pytest.raises(DemoExecutionError):
        executor.submit("BUY", 0.01, confirmed=True)


def test_invalid_volume_below_minimum(tmp_path, test_logger):
    executor = _executor(tmp_path, _mock(), test_logger)
    with pytest.raises(DemoExecutionError):
        executor.submit("BUY", 0.005, confirmed=True)


def test_invalid_volume_not_on_step(tmp_path, test_logger):
    executor = _executor(tmp_path, _mock(), test_logger)
    with pytest.raises(DemoExecutionError):
        executor.submit("BUY", 0.015, confirmed=True)


def test_invalid_volume_above_maximum(tmp_path, test_logger):
    executor = _executor(tmp_path, _mock(), test_logger)
    with pytest.raises(DemoExecutionError):
        executor.submit("BUY", 150.0, confirmed=True)


def test_validate_volume_unit():
    info = SymbolInfo(name="XAUUSD", description="", digits=2, point=0.01, spread=20,
                      trade_contract_size=100.0, trade_mode=4, volume_min=0.01,
                      volume_step=0.01, volume_max=100.0)
    validate_volume(0.01, info)  # no raise
    with pytest.raises(DemoExecutionError):
        validate_volume(0.0, info)


def test_widened_spread_blocks_order(tmp_path, test_logger):
    wide = Tick(time=1_700_000_000, bid=2000.0, ask=2001.0, last=2000.5, volume=1)
    executor = _executor(tmp_path, _mock(tick=wide), test_logger)
    with pytest.raises(DemoExecutionError):
        executor.submit("BUY", 0.01, confirmed=True)


def test_insufficient_margin_blocks_order(tmp_path, test_logger):
    poor = AccountInfo(login=1, server="MetaQuotes-Demo", currency="USD", leverage=100,
                       trade_mode=ACCOUNT_TRADE_MODE_DEMO, margin_free=1.0)
    executor = _executor(tmp_path, _mock(account=poor), test_logger)
    with pytest.raises(DemoExecutionError):
        executor.submit("BUY", 0.01, confirmed=True)


# -- happy path ------------------------------------------------------------- #
def test_confirmed_order_executes_and_is_confirmed(tmp_path, test_logger):
    mock = _mock()
    executor = _executor(tmp_path, mock, test_logger)
    result = executor.submit("BUY", 0.01, confirmed=True)

    assert result.ok is True
    assert result.stage == "executed"
    assert result.position is not None and result.position.symbol == "XAUUSD"
    record = result.record
    assert record is not None
    assert record.state == ST_OPEN
    assert record.position_id == result.position.ticket
    assert record.order_ticket != 0 and record.deal_ticket != 0
    assert record.entry_price > 0
    # The terminal really holds the position.
    assert any(p.ticket == result.position.ticket for p in mock.positions)


def test_preflight_reports_broker_facts(tmp_path, test_logger):
    executor = _executor(tmp_path, _mock(), test_logger)
    facts = executor.preflight("BUY", 0.01)
    for key in ("login", "server", "symbol", "spread_points", "volume", "filling_modes", "estimated_margin"):
        assert key in facts
    assert facts["symbol"] == "XAUUSD"


# -- failure / ambiguity ---------------------------------------------------- #
def test_rejected_order_is_recorded(tmp_path, test_logger):
    mock = _mock()
    mock.open_should_fail = True
    executor = _executor(tmp_path, mock, test_logger)
    result = executor.submit("BUY", 0.01, confirmed=True)
    assert result.ok is False
    assert result.stage == "rejected"
    assert result.record.state == ST_ORDER_REJECTED
    assert mock.positions == []


def test_accepted_but_not_filled_creates_no_position(tmp_path, test_logger):
    mock = _mock()
    mock.placed_only = True
    executor = _executor(tmp_path, mock, test_logger)
    result = executor.submit("BUY", 0.01, confirmed=True)
    assert result.ok is False
    assert result.stage == "accepted_not_filled"
    assert result.record.state == ST_ACCEPTED_NOT_FILLED
    assert mock.positions == []


def test_ambiguous_timeout_without_position_halts(tmp_path, test_logger, monkeypatch):
    mock = _mock()

    def _boom(request):  # noqa: ANN001
        raise RuntimeError("socket timeout")

    monkeypatch.setattr(mock, "order_send", _boom)
    executor = _executor(tmp_path, mock, test_logger)
    result = executor.submit("BUY", 0.01, confirmed=True)
    assert result.ok is False
    assert result.stage == "uncertain"
    assert executor._store.halted is True


def test_ambiguous_timeout_with_position_adopts_without_resend(tmp_path, test_logger):
    mock = _mock()
    mock.ambiguous_open = True  # order executes but the response is lost
    executor = _executor(tmp_path, mock, test_logger)
    result = executor.submit("BUY", 0.01, confirmed=True)

    assert result.ok is True
    assert result.position is not None
    assert len(mock.order_calls) == 1  # never resend after ambiguity
    assert executor._store.halted is False


def test_partial_fill_still_confirms_position(tmp_path, test_logger):
    mock = _mock()
    mock.partial_open = True
    executor = _executor(tmp_path, mock, test_logger)
    result = executor.submit("BUY", 0.01, confirmed=True)
    assert result.position is not None
    assert result.record.state == ST_OPEN


# -- cleanup ---------------------------------------------------------------- #
def test_cleanup_closes_only_the_test_position(tmp_path, test_logger):
    mock = _mock()
    executor = _executor(tmp_path, mock, test_logger)
    opened = executor.submit("BUY", 0.01, confirmed=True)
    record_id = opened.record.record_id

    result = executor.cleanup(record_id, confirmed=True)
    assert result.ok is True
    assert result.stage == "closed"
    assert all(p.ticket != opened.position.ticket for p in mock.positions)
    assert executor._store.get(record_id).state == "position_closed"


def test_cleanup_requires_confirmation(tmp_path, test_logger):
    mock = _mock()
    executor = _executor(tmp_path, mock, test_logger)
    opened = executor.submit("BUY", 0.01, confirmed=True)
    with pytest.raises(DemoExecutionError):
        executor.cleanup(opened.record.record_id, confirmed=False)


def test_cleanup_refuses_unowned_record(tmp_path, test_logger):
    executor = _executor(tmp_path, _mock(), test_logger)
    foreign = executor._store.new_record(
        signal_id="x", symbol="XAUUSD", direction="BUY", volume=0.01, magic=42, comment="MANUAL"
    )
    with pytest.raises(DemoExecutionError):
        executor.cleanup(foreign.record_id, confirmed=True)


def test_cleanup_refuses_position_not_owned_by_test(tmp_path, test_logger):
    mock = _mock()
    executor = _executor(tmp_path, mock, test_logger)
    # Record looks like ours but the terminal position has a foreign comment.
    record = executor._store.new_record(
        signal_id="x", symbol="XAUUSD", direction="BUY", volume=0.01,
        magic=DEFAULT_TEST_MAGIC, comment=TEST_COMMENT,
    )
    executor._store.update(record.record_id, state=ST_OPEN, position_id=9001)
    mock.add_position(ticket=9001, direction="BUY", magic=DEFAULT_TEST_MAGIC)  # comment="manual"

    with pytest.raises(DemoExecutionError):
        executor.cleanup(record.record_id, confirmed=True)
    # The foreign position is untouched.
    assert any(p.ticket == 9001 for p in mock.positions)


def test_cleanup_reports_already_closed(tmp_path, test_logger):
    executor = _executor(tmp_path, _mock(), test_logger)
    record = executor._store.new_record(
        signal_id="x", symbol="XAUUSD", direction="BUY", volume=0.01,
        magic=DEFAULT_TEST_MAGIC, comment=TEST_COMMENT,
    )
    executor._store.update(record.record_id, state=ST_OPEN, position_id=12345)  # not on terminal
    result = executor.cleanup(record.record_id, confirmed=True)
    assert result.ok is False
    assert result.stage == "already_closed"
