"""Terminal/BONZO reconciliation and durable execution state (spec §8).

MetaTrader 5 is the **authoritative** source of account truth.  BONZO records
every execution attempt with stable identifiers and periodically (and after
every execution attempt) compares its own records with the terminal's live
positions and deals.

If the two disagree, BONZO:

* sets a persistent **halt** flag that blocks any new order submission,
* records the discrepancy with the raw orders/deals/positions for investigation,
* never guesses which side is correct and never opens a compensating position.

The halt flag is persisted, so a restart does **not** silently re-enable
trading; it must be reconciled and cleared explicitly.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

from .config import MT5Config
from .execution import ExecutionEngine
from .logging_utils import BonzoLogger
from .mt5_interface import DEAL_ENTRY_OUT, Deal, MT5Interface, Position

# -- execution states -------------------------------------------------------
ST_SIGNAL = "signal_generated"
ST_ORDER_REJECTED = "order_rejected"
ST_ACCEPTED_NOT_FILLED = "order_accepted_not_filled"
ST_PARTIAL = "partially_filled"
ST_FILLED = "fully_executed"
ST_OPEN = "position_open"
ST_CLOSED = "position_closed"
ST_EXTERNAL = "position_changed_external"
ST_UNCERTAIN = "result_uncertain"
ST_DISAGREE = "terminal_log_disagree"

#: States that imply BONZO believes a live position should exist.
OPEN_LIKE_STATES = frozenset({ST_FILLED, ST_OPEN, ST_PARTIAL, ST_ACCEPTED_NOT_FILLED, ST_UNCERTAIN})


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ExecutionRecord:
    """One execution attempt, with the identifiers MT5 actually returned."""

    record_id: str
    signal_id: str
    created_at: str
    symbol: str
    direction: str
    volume: float
    magic: int
    comment: str
    order_ticket: int = 0
    deal_ticket: int = 0
    position_id: int = 0
    entry_price: float = 0.0
    retcode: int = 0
    state: str = ST_SIGNAL
    close_order_ticket: int = 0
    close_deal_ticket: int = 0
    close_price: float = 0.0
    closed_at: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ExecutionRecord":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{key: value for key, value in data.items() if key in known})

    def as_fields(self) -> dict[str, object]:
        return dict(self.to_dict())


class ExecutionStateStore:
    """Durable, crash-safe store for execution records and the halt flag."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._records: dict[str, ExecutionRecord] = {}
        self._halted = False
        self._halt_reason = ""
        self.load()

    # -- persistence ------------------------------------------------------ #
    def load(self) -> None:
        if not self._path.is_file():
            return
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        self._halted = bool(payload.get("halted", False))
        self._halt_reason = str(payload.get("halt_reason", ""))
        self._records = {}
        for item in payload.get("records", []):
            record = ExecutionRecord.from_dict(dict(item))
            self._records[record.record_id] = record

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "halted": self._halted,
            "halt_reason": self._halt_reason,
            "records": [record.to_dict() for record in self._records.values()],
        }
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        tmp.replace(self._path)

    # -- records ---------------------------------------------------------- #
    def new_record(self, *, signal_id: str, symbol: str, direction: str, volume: float, magic: int, comment: str) -> ExecutionRecord:
        record = ExecutionRecord(
            record_id=uuid.uuid4().hex,
            signal_id=str(signal_id),
            created_at=now_iso(),
            symbol=symbol,
            direction=direction,
            volume=float(volume),
            magic=int(magic),
            comment=comment,
        )
        self._records[record.record_id] = record
        self.save()
        return record

    def update(self, record_id: str, **changes: object) -> ExecutionRecord:
        record = self._records[record_id]
        updated = replace(record, **changes)  # type: ignore[arg-type]
        self._records[record_id] = updated
        self.save()
        return updated

    def get(self, record_id: str) -> ExecutionRecord | None:
        return self._records.get(record_id)

    def records(self) -> list[ExecutionRecord]:
        return list(self._records.values())

    def open_records(self) -> list[ExecutionRecord]:
        return [r for r in self._records.values() if r.state in OPEN_LIKE_STATES]

    def find_by_position(self, position_id: int) -> ExecutionRecord | None:
        for record in self._records.values():
            if int(record.position_id) == int(position_id) and position_id:
                return record
        return None

    def find_by_order(self, order_ticket: int) -> ExecutionRecord | None:
        for record in self._records.values():
            if int(record.order_ticket) == int(order_ticket) and order_ticket:
                return record
        return None

    # -- halt flag -------------------------------------------------------- #
    @property
    def halted(self) -> bool:
        return self._halted

    @property
    def halt_reason(self) -> str:
        return self._halt_reason

    def halt(self, reason: str) -> None:
        self._halted = True
        self._halt_reason = str(reason)
        self.save()

    def clear_halt(self) -> None:
        self._halted = False
        self._halt_reason = ""
        self.save()


@dataclass(frozen=True)
class ReconciledRecord:
    record_id: str
    signal_id: str
    expected_state: str
    actual_state: str
    ok: bool
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ReconciliationReport:
    reconciled: tuple[ReconciledRecord, ...] = field(default_factory=tuple)
    untracked_positions: tuple[Position, ...] = field(default_factory=tuple)
    discrepancies: tuple[str, ...] = field(default_factory=tuple)
    halted: bool = False

    @property
    def ok(self) -> bool:
        return not self.discrepancies and not self.untracked_positions

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "halted": self.halted,
            "discrepancies": list(self.discrepancies),
            "untracked_positions": [
                {"ticket": p.ticket, "symbol": p.symbol, "magic": p.magic, "volume": p.volume}
                for p in self.untracked_positions
            ],
            "reconciled": [r.to_dict() for r in self.reconciled],
        }

    def render(self) -> str:
        lines = ["BONZO terminal/log reconciliation", "=" * 72]
        for item in self.reconciled:
            flag = "OK " if item.ok else "!! "
            lines.append(
                f" {flag} {item.record_id[:8]} signal={item.signal_id} "
                f"expected={item.expected_state} actual={item.actual_state}"
            )
            if item.detail:
                lines.append(f"      -> {item.detail}")
        for position in self.untracked_positions:
            lines.append(
                f" !!  untracked position ticket={position.ticket} magic={position.magic} "
                f"volume={position.volume} (not created by BONZO)"
            )
        lines.append("=" * 72)
        lines.append("result: " + ("MATCH" if self.ok else "DISCREPANCY"))
        if self.halted:
            lines.append("halted: new order submission is BLOCKED until reconciled")
        return "\n".join(lines)


class Reconciler:
    """Compare BONZO execution records with the authoritative terminal state."""

    def __init__(
        self,
        mt5: MT5Interface,
        config: MT5Config,
        logger: BonzoLogger,
        execution: ExecutionEngine | None = None,
    ) -> None:
        self._mt5 = mt5
        self._config = config
        self._logger = logger
        self._execution = execution or ExecutionEngine(mt5, config, logger)

    # -- queries ---------------------------------------------------------- #
    def bot_positions(self) -> list[Position]:
        return self._execution.bot_positions()

    def deals(self, *, lookback_days: int = 30, position: int | None = None) -> list[Deal]:
        now = datetime.now(timezone.utc)
        return list(
            self._mt5.history_deals_get(
                now - timedelta(days=int(lookback_days)),
                now,
                symbol=self._config.symbol,
                position=position,
            )
        )

    # -- reconciliation --------------------------------------------------- #
    def reconcile(self, store: ExecutionStateStore, *, lookback_days: int = 30) -> ReconciliationReport:
        positions = self.bot_positions()
        by_position = {int(p.ticket): p for p in positions}
        deals = self.deals(lookback_days=lookback_days)
        closed_positions = {
            int(d.position_id)
            for d in deals
            if int(d.entry) == DEAL_ENTRY_OUT and int(d.magic) == int(self._config.magic)
        }

        reconciled: list[ReconciledRecord] = []
        discrepancies: list[str] = []
        tracked_positions: set[int] = set()

        for record in sorted(store.records(), key=lambda r: r.created_at):
            outcome = self._evaluate(record, by_position, closed_positions)
            reconciled.append(outcome)
            if int(record.position_id):
                tracked_positions.add(int(record.position_id))
            if not outcome.ok:
                discrepancies.append(f"{record.record_id}: {outcome.detail}")

        untracked = tuple(
            position
            for ticket, position in by_position.items()
            if ticket not in tracked_positions
        )
        for position in untracked:
            discrepancies.append(
                f"untracked position {position.ticket} (magic={position.magic}): "
                "present on the terminal but unknown to BONZO"
            )

        if discrepancies:
            store.halt("; ".join(discrepancies))
            self._logger.error(
                "reconciliation_discrepancy",
                "terminal and local records disagree; new orders blocked",
                counts=len(discrepancies),
                discrepancies=discrepancies,
                positions=[
                    {"ticket": p.ticket, "magic": p.magic, "volume": p.volume, "type": p.type}
                    for p in positions
                ],
            )
        else:
            self._logger.info("reconciliation_ok", "terminal and local records match", records=len(reconciled))

        report = ReconciliationReport(
            reconciled=tuple(reconciled),
            untracked_positions=untracked,
            discrepancies=tuple(discrepancies),
            halted=store.halted,
        )
        return report

    def _evaluate(
        self,
        record: ExecutionRecord,
        positions: dict[int, Position],
        closed_positions: set[int],
    ) -> ReconciledRecord:
        position_id = int(record.position_id)
        live = positions.get(position_id) if position_id else None

        # Order was rejected or never submitted: nothing to reconcile against.
        if record.state in (ST_ORDER_REJECTED, ST_SIGNAL):
            return ReconciledRecord(record.record_id, record.signal_id, record.state, record.state, True, "no live position expected")

        if record.state == ST_CLOSED:
            if live is not None:
                return ReconciledRecord(
                    record.record_id,
                    record.signal_id,
                    ST_CLOSED,
                    ST_OPEN,
                    False,
                    "BONZO recorded the position as closed but MT5 still shows it open",
                )
            return ReconciledRecord(record.record_id, record.signal_id, ST_CLOSED, ST_CLOSED, True, "closed as recorded")

        # BONZO believes a position exists (open-like).
        if live is not None:
            consistent = (
                live.symbol == record.symbol
                and int(live.magic) == int(record.magic)
            )
            if consistent:
                return ReconciledRecord(
                    record.record_id,
                    record.signal_id,
                    record.state,
                    ST_OPEN,
                    True,
                    f"position {position_id} open, volume={live.volume}",
                )
            return ReconciledRecord(
                record.record_id,
                record.signal_id,
                record.state,
                ST_DISAGREE,
                False,
                f"position {position_id} exists but symbol/magic differ from the record",
            )

        if position_id and position_id in closed_positions:
            return ReconciledRecord(
                record.record_id,
                record.signal_id,
                record.state,
                ST_CLOSED,
                True,
                "position closed (closing deal found) - state can be updated",
            )

        if record.state == ST_UNCERTAIN:
            return ReconciledRecord(
                record.record_id,
                record.signal_id,
                ST_UNCERTAIN,
                ST_UNCERTAIN,
                False,
                "execution result uncertain and no matching terminal position or close deal",
            )

        return ReconciledRecord(
            record.record_id,
            record.signal_id,
            record.state,
            ST_EXTERNAL,
            False,
            "BONZO expects an open position but MT5 shows none (changed/closed outside BONZO)",
        )

    # -- helpers ---------------------------------------------------------- #
    def adopt_closed(self, store: ExecutionStateStore, record_ids: Iterable[str] | None = None) -> list[str]:
        """Update records the reconciler proved closed.  Never guesses."""

        deals = self.deals()
        closed = {
            int(d.position_id)
            for d in deals
            if int(d.entry) == DEAL_ENTRY_OUT and int(d.magic) == int(self._config.magic)
        }
        updated: list[str] = []
        for record in store.records():
            if record_ids is not None and record.record_id not in set(record_ids):
                continue
            if record.state in OPEN_LIKE_STATES and int(record.position_id) in closed:
                store.update(record.record_id, state=ST_CLOSED, closed_at=now_iso())
                updated.append(record.record_id)
        return updated
