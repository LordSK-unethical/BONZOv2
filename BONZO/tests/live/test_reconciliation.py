"""Terminal / BONZO reconciliation tests (spec §8).

MT5 is the authoritative source of account truth: any disagreement must halt new
submissions, must be recorded, and must never move or compensate a position.
"""

from __future__ import annotations

from bonzo.live.config import MT5Config
from bonzo.live.mt5_interface import DEAL_ENTRY_IN, DEAL_ENTRY_OUT, Deal
from bonzo.live.reconciliation import (
    OPEN_LIKE_STATES,
    ST_CLOSED,
    ST_OPEN,
    ST_ORDER_REJECTED,
    ExecutionStateStore,
    Reconciler,
)

from mock_mt5 import MockMT5

MAGIC = 20261205


def _config() -> MT5Config:
    return MT5Config(symbol="XAUUSD", magic=MAGIC)


def _store(tmp_path) -> ExecutionStateStore:
    return ExecutionStateStore(tmp_path / "state" / "execution_state.json")


def _opening_deal(position_id: int) -> Deal:
    return Deal(
        ticket=position_id + 100,
        order=position_id,
        position_id=position_id,
        symbol="XAUUSD",
        type=0,
        entry=DEAL_ENTRY_IN,
        volume=0.01,
        price=2000.0,
        profit=0.0,
        magic=MAGIC,
        comment="BONZO-L1",
        time=1_700_000_000,
    )


def _closing_deal(position_id: int) -> Deal:
    return Deal(
        ticket=position_id + 200,
        order=position_id + 1,
        position_id=position_id,
        symbol="XAUUSD",
        type=1,
        entry=DEAL_ENTRY_OUT,
        volume=0.01,
        price=2001.0,
        profit=1.0,
        magic=MAGIC,
        comment="BONZO-L1",
        time=1_700_001_000,
    )


# -- durable state ---------------------------------------------------------- #
def test_state_store_persists_records_across_reload(tmp_path):
    path = tmp_path / "state" / "execution_state.json"
    store = ExecutionStateStore(path)
    record = store.new_record(
        signal_id="s1", symbol="XAUUSD", direction="BUY", volume=0.01, magic=MAGIC, comment="BONZO-L1"
    )
    store.update(record.record_id, state=ST_OPEN, position_id=1000, order_ticket=1000, deal_ticket=1100)

    reloaded = ExecutionStateStore(path)
    restored = reloaded.get(record.record_id)
    assert restored is not None
    assert restored.state == ST_OPEN
    assert restored.position_id == 1000
    assert restored.deal_ticket == 1100


def test_halt_flag_survives_restart(tmp_path):
    path = tmp_path / "state" / "execution_state.json"
    store = ExecutionStateStore(path)
    store.halt("discrepancy detected")
    assert store.halted is True

    reloaded = ExecutionStateStore(path)
    assert reloaded.halted is True
    assert "discrepancy" in reloaded.halt_reason
    reloaded.clear_halt()
    assert ExecutionStateStore(path).halted is False


def test_lookup_helpers(tmp_path):
    store = _store(tmp_path)
    record = store.new_record(
        signal_id="s", symbol="XAUUSD", direction="SELL", volume=0.01, magic=MAGIC, comment="BONZO-L1"
    )
    store.update(record.record_id, state=ST_OPEN, position_id=55, order_ticket=77)
    assert store.find_by_position(55).record_id == record.record_id
    assert store.find_by_order(77).record_id == record.record_id
    assert store.find_by_position(0) is None
    assert [r.record_id for r in store.open_records()] == [record.record_id]


# -- reconciliation --------------------------------------------------------- #
def test_matching_open_position_reconciles_clean(tmp_path, test_logger):
    mock = MockMT5()
    mock.add_position(ticket=1000, direction="BUY", magic=MAGIC)
    store = _store(tmp_path)
    record = store.new_record(
        signal_id="s", symbol="XAUUSD", direction="BUY", volume=0.01, magic=MAGIC, comment="BONZO-L1"
    )
    store.update(record.record_id, state=ST_OPEN, position_id=1000)

    report = Reconciler(mock, _config(), test_logger).reconcile(store)
    assert report.ok is True
    assert report.discrepancies == ()
    assert store.halted is False


def test_bonzo_expected_position_missing_halts(tmp_path, test_logger):
    mock = MockMT5()  # terminal shows nothing
    store = _store(tmp_path)
    record = store.new_record(
        signal_id="s", symbol="XAUUSD", direction="BUY", volume=0.01, magic=MAGIC, comment="BONZO-L1"
    )
    store.update(record.record_id, state=ST_OPEN, position_id=1000)

    report = Reconciler(mock, _config(), test_logger).reconcile(store)
    assert report.ok is False
    assert store.halted is True
    assert any("changed/closed outside BONZO" in d for d in report.discrepancies)


def test_untracked_bonzo_position_halts_but_is_untouched(tmp_path, test_logger):
    mock = MockMT5()
    stray = mock.add_position(ticket=4242, direction="SELL", magic=MAGIC)  # BONZO magic, unknown to store
    store = _store(tmp_path)

    report = Reconciler(mock, _config(), test_logger).reconcile(store)
    assert report.ok is False
    assert store.halted is True
    assert [p.ticket for p in report.untracked_positions] == [4242]
    # The stray position must still be on the terminal (never moved/closed).
    assert any(p.ticket == stray.ticket for p in mock.positions)
    assert any("untracked position" in d for d in report.discrepancies)


def test_foreign_magic_position_is_ignored_and_untouched(tmp_path, test_logger):
    mock = MockMT5()
    foreign = mock.add_position(ticket=7777, direction="SELL", magic=0)  # not BONZO's
    store = _store(tmp_path)

    report = Reconciler(mock, _config(), test_logger).reconcile(store)
    assert report.ok is True
    assert store.halted is False
    assert any(p.ticket == foreign.ticket for p in mock.positions)


def test_closing_deal_marks_record_closed(tmp_path, test_logger):
    mock = MockMT5()
    mock.deals.append(_opening_deal(1000))
    mock.deals.append(_closing_deal(1000))
    store = _store(tmp_path)
    record = store.new_record(
        signal_id="s", symbol="XAUUSD", direction="BUY", volume=0.01, magic=MAGIC, comment="BONZO-L1"
    )
    store.update(record.record_id, state=ST_OPEN, position_id=1000)

    report = Reconciler(mock, _config(), test_logger).reconcile(store)
    assert report.ok is True
    assert store.halted is False


def test_record_closed_but_terminal_still_open_disagrees(tmp_path, test_logger):
    mock = MockMT5()
    mock.add_position(ticket=1000, direction="BUY", magic=MAGIC)
    store = _store(tmp_path)
    record = store.new_record(
        signal_id="s", symbol="XAUUSD", direction="BUY", volume=0.01, magic=MAGIC, comment="BONZO-L1"
    )
    store.update(record.record_id, state=ST_CLOSED, position_id=1000)

    report = Reconciler(mock, _config(), test_logger).reconcile(store)
    assert report.ok is False
    assert store.halted is True
    assert any("MT5 still shows it open" in d for d in report.discrepancies)


def test_rejected_record_needs_no_position(tmp_path, test_logger):
    mock = MockMT5()
    store = _store(tmp_path)
    record = store.new_record(
        signal_id="s", symbol="XAUUSD", direction="BUY", volume=0.01, magic=MAGIC, comment="BONZO-L1"
    )
    store.update(record.record_id, state=ST_ORDER_REJECTED)

    report = Reconciler(mock, _config(), test_logger).reconcile(store)
    assert report.ok is True
    assert store.halted is False
    assert store.get(record.record_id).state == ST_ORDER_REJECTED


def test_adopt_closed_updates_open_like_records(tmp_path, test_logger):
    mock = MockMT5()
    mock.deals.append(_closing_deal(1000))
    store = _store(tmp_path)
    record = store.new_record(
        signal_id="s", symbol="XAUUSD", direction="BUY", volume=0.01, magic=MAGIC, comment="BONZO-L1"
    )
    store.update(record.record_id, state=ST_OPEN, position_id=1000)

    updated = Reconciler(mock, _config(), test_logger).adopt_closed(store)
    assert updated == [record.record_id]
    assert store.get(record.record_id).state == ST_CLOSED


def test_reconciliation_report_renders_discrepancy(tmp_path, test_logger):
    mock = MockMT5()
    mock.add_position(ticket=4242, direction="BUY", magic=MAGIC)
    store = _store(tmp_path)
    report = Reconciler(mock, _config(), test_logger).reconcile(store)
    text = report.render()
    assert "DISCREPANCY" in text
    assert "halted" in text
    payload = report.to_dict()
    assert payload["ok"] is False
    assert payload["halted"] is True


def test_open_like_states_constant():
    assert ST_OPEN in OPEN_LIKE_STATES
