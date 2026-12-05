"""Gated demo order execution and safe cleanup (spec §7).

This module submits **one** explicitly authorized market order on a verified
DEMO account, using a dedicated test magic number and an identifiable comment.
It is deliberately not wired into the autonomous loop: the default service
configuration never enables it.

Safety properties:

* demo-only; a live account is refused before any request is built;
* requires an explicit ``confirmed=True`` flag and an explicitly configured
  volume that is validated against the broker's real symbol volume rules;
* validates available margin before sending;
* uses a dedicated test magic + comment so it can never touch unrelated
  positions, and cleanup only ever closes the exact position this test created;
* never resends after an ambiguous timeout — it reconciles the terminal state
  first and, if the outcome cannot be proven, records ``result_uncertain`` and
  halts rather than risking a duplicate order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from .config import MT5Config
from .logging_utils import BonzoLogger
from .mt5_interface import (
    ORDER_FILLING_FOK,
    ORDER_FILLING_IOC,
    ORDER_TYPE_BUY,
    ORDER_TYPE_SELL,
    SYMBOL_FILLING_FOK,
    SYMBOL_FILLING_IOC,
    TRADE_ACTION_DEAL,
    TRADE_RETCODE_DONE,
    TRADE_RETCODE_PLACED,
    AccountInfo,
    Deal,
    MT5Interface,
    OrderResult,
    Position,
    SymbolInfo,
)
from .reconciliation import (
    ST_ACCEPTED_NOT_FILLED,
    ST_FILLED,
    ST_OPEN,
    ST_ORDER_REJECTED,
    ST_PARTIAL,
    ST_UNCERTAIN,
    ExecutionRecord,
    ExecutionStateStore,
    now_iso,
)

#: Default dedicated test magic.  Distinct from the production magic.
DEFAULT_TEST_MAGIC = 999_001
#: Identifiable comment for the demo test order (<= 31 chars).
TEST_COMMENT = "BONZO-DEMO-TEST"

TRADE_RETCODE_DONE_PARTIAL = 10010
TRADE_RETCODE_REQUOTE = 10004
TRADE_RETCODE_TIMEOUT = 10031
TRADE_RETCODE_TOO_MANY = 10024

#: Explicit broker rejections (safe to report as rejected).
REJECTION_RETCODES = frozenset(
    {10004, 10006, 10007, 10013, 10014, 10015, 10016, 10018, 10019, 10020, 10021, 10026, 10027, 10030, 10034, 10036}
)
#: Ambiguous outcomes: never resend, reconcile the terminal instead.
AMBIGUOUS_RETCODES = frozenset({TRADE_RETCODE_TIMEOUT, TRADE_RETCODE_TOO_MANY, -1})


class DemoExecutionError(RuntimeError):
    """Raised when preconditions for a demo order are not satisfied."""


@dataclass(frozen=True)
class DemoExecutionResult:
    ok: bool
    stage: str
    message: str
    record: ExecutionRecord | None = None
    position: Position | None = None
    deal: Deal | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stage": self.stage,
            "message": self.message,
            "record": None if self.record is None else self.record.to_dict(),
            "position": None
            if self.position is None
            else {
                "ticket": self.position.ticket,
                "symbol": self.position.symbol,
                "volume": self.position.volume,
                "price_open": self.position.price_open,
                "type": self.position.type,
                "magic": self.position.magic,
                "comment": self.position.comment,
            },
            "deal": None
            if self.deal is None
            else {
                "ticket": self.deal.ticket,
                "order": self.deal.order,
                "position_id": self.deal.position_id,
                "price": self.deal.price,
                "volume": self.deal.volume,
            },
            "details": self.details or {},
        }


def choose_filling(symbol_info: SymbolInfo) -> int:
    """Pick a filling mode the broker actually supports for a market order."""

    if symbol_info.filling_mode & SYMBOL_FILLING_IOC:
        return ORDER_FILLING_IOC
    if symbol_info.filling_mode & SYMBOL_FILLING_FOK:
        return ORDER_FILLING_FOK
    # No advertised support: fall back to IOC (the production default) and let
    # the broker reject it explicitly rather than guessing.
    return ORDER_FILLING_IOC


def validate_volume(volume: float, symbol_info: SymbolInfo) -> None:
    """Validate a volume against the broker's real symbol rules."""

    volume = float(volume)
    if volume <= 0:
        raise DemoExecutionError("test volume must be > 0")
    vmin = float(symbol_info.volume_min or 0.0)
    vmax = float(symbol_info.volume_max or 0.0)
    step = float(symbol_info.volume_step or 0.0)
    if vmin and volume < vmin:
        raise DemoExecutionError(f"test volume {volume} below broker minimum {vmin}")
    if vmax and volume > vmax:
        raise DemoExecutionError(f"test volume {volume} above broker maximum {vmax}")
    if step:
        steps = round(volume / step)
        if abs(volume - steps * step) > 1e-9:
            raise DemoExecutionError(f"test volume {volume} is not a multiple of the broker step {step}")


def estimate_margin(volume: float, price: float, symbol_info: SymbolInfo, account: AccountInfo) -> float:
    leverage = float(account.leverage or 0.0)
    if leverage <= 0:
        return 0.0
    return float(volume) * float(symbol_info.trade_contract_size) * float(price) / leverage


class DemoExecutor:
    """Submit and clean up a single, explicitly authorized demo market order."""

    def __init__(
        self,
        mt5: MT5Interface,
        config: MT5Config,
        logger: BonzoLogger,
        store: ExecutionStateStore,
        *,
        test_magic: int = DEFAULT_TEST_MAGIC,
        comment: str = TEST_COMMENT,
    ) -> None:
        self._mt5 = mt5
        self._config = config
        self._logger = logger
        self._store = store
        self._test_magic = int(test_magic)
        self._comment = str(comment)

    # -- preconditions ---------------------------------------------------- #
    def _account(self) -> AccountInfo:
        account = self._mt5.account_info()
        if account is None:
            raise DemoExecutionError("account_info() unavailable; failing closed")
        if not account.is_demo:
            raise DemoExecutionError(
                f"refusing demo test order: account trade_mode={account.trade_mode} is not demo"
            )
        if self._config.demo_only and not account.is_demo:
            raise DemoExecutionError("demo_only is enabled but the account is not demo")
        return account

    def preflight(self, direction: str, volume: float) -> dict[str, Any]:
        """Run every non-destructive check and return the measured facts."""

        account = self._account()
        symbol = self._config.symbol
        if not self._mt5.symbol_select(symbol, True):
            raise DemoExecutionError(f"symbol_select({symbol}) failed")
        info = self._mt5.symbol_info(symbol)
        if info is None or float(info.point) <= 0 or int(info.trade_mode) == 0:
            raise DemoExecutionError(f"symbol {symbol} is not tradeable")
        tick = self._mt5.symbol_info_tick(symbol)
        if tick is None or float(tick.bid) <= 0 or float(tick.ask) <= 0:
            raise DemoExecutionError("no valid bid/ask quote available")
        spread_points = (float(tick.ask) - float(tick.bid)) / float(info.point)
        if spread_points > float(self._config.max_spread_points):
            raise DemoExecutionError(
                f"spread {spread_points:.1f}pts exceeds max {self._config.max_spread_points}pts"
            )
        validate_volume(volume, info)

        price = float(tick.ask) if direction == "BUY" else float(tick.bid)
        required = estimate_margin(volume, price, info, account)
        if account.margin_free and required > float(account.margin_free):
            raise DemoExecutionError(
                f"insufficient free margin: need ~{required:.2f}, free={account.margin_free:.2f}"
            )
        return {
            "login": account.login,
            "server": account.server,
            "trade_mode": account.trade_mode,
            "symbol": symbol,
            "spread_points": round(spread_points, 2),
            "bid": tick.bid,
            "ask": tick.ask,
            "volume": float(volume),
            "volume_min": info.volume_min,
            "volume_max": info.volume_max,
            "volume_step": info.volume_step,
            "filling_modes": list(info.filling_modes),
            "estimated_margin": round(required, 4),
            "margin_free": account.margin_free,
            "price": price,
        }

    # -- submission ------------------------------------------------------- #
    def submit(self, direction: str, volume: float, *, confirmed: bool) -> DemoExecutionResult:
        direction = str(direction).upper()
        if direction not in ("BUY", "SELL"):
            raise DemoExecutionError(f"direction must be BUY or SELL, got {direction!r}")
        if not confirmed:
            raise DemoExecutionError(
                "demo order not confirmed: pass --confirm-demo-order to place this order"
            )
        if self._store.halted:
            raise DemoExecutionError(
                "refusing to submit: store is halted pending reconciliation: " + self._store.halt_reason
            )

        facts = self.preflight(direction, volume)
        symbol = self._config.symbol
        info = self._mt5.symbol_info(symbol)
        tick = self._mt5.symbol_info_tick(symbol)

        record = self._store.new_record(
            signal_id=f"demo-{now_iso()}",
            symbol=symbol,
            direction=direction,
            volume=float(volume),
            magic=self._test_magic,
            comment=self._comment,
        )
        self._logger.info(
            "demo_order_submitting",
            "submitting explicitly confirmed demo market order",
            record_id=record.record_id,
            direction=direction,
            volume=volume,
            magic=self._test_magic,
            spread_points=facts["spread_points"],
        )

        request = {
            "action": TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(volume),
            "type": ORDER_TYPE_BUY if direction == "BUY" else ORDER_TYPE_SELL,
            "price": float(tick.ask) if direction == "BUY" else float(tick.bid),
            "deviation": int(self._config.deviation_points),
            "magic": self._test_magic,
            "comment": self._comment,
            "type_filling": choose_filling(info),
        }

        try:
            result = self._mt5.order_send(request)
        except Exception as exc:  # noqa: BLE001 - treat transport errors as ambiguous
            self._store.update(record.record_id, state=ST_UNCERTAIN, notes=f"order_send raised {type(exc).__name__}: {exc}")
            return self._resolve_uncertain(record, f"order_send raised: {exc}")

        record = self._store.update(
            record.record_id,
            retcode=int(result.retcode),
            order_ticket=int(result.order),
            deal_ticket=int(result.deal),
            entry_price=float(result.price or request["price"]),
        )
        stage = self._stage_for_retcode(int(result.retcode))

        if stage == ST_ORDER_REJECTED:
            record = self._store.update(record.record_id, state=ST_ORDER_REJECTED, notes=result.comment)
            self._logger.error("demo_order_rejected", "demo order rejected by broker", retcode=result.retcode, comment=result.comment)
            return DemoExecutionResult(False, "rejected", f"broker rejected the order (retcode={result.retcode}: {result.comment})", record=record, details=facts)

        if stage == ST_UNCERTAIN:
            record = self._store.update(record.record_id, state=ST_UNCERTAIN, notes=f"ambiguous retcode {result.retcode}")
            return self._resolve_uncertain(record, f"ambiguous retcode {result.retcode}")

        if stage == ST_ACCEPTED_NOT_FILLED:
            record = self._store.update(record.record_id, state=ST_ACCEPTED_NOT_FILLED, notes=result.comment)
            self._logger.warning("demo_order_placed", "order accepted but not yet filled", retcode=result.retcode)
            return DemoExecutionResult(False, "accepted_not_filled", "order accepted but not filled; no position confirmed", record=record, details=facts)

        if stage == ST_PARTIAL:
            record = self._store.update(record.record_id, state=ST_PARTIAL, notes=result.comment)
            self._logger.warning("demo_order_partial", "order partially filled", retcode=result.retcode, volume=result.volume)

        # DONE (or partial): confirm the real position from the terminal.
        return self._confirm(record, result, facts)

    def _stage_for_retcode(self, retcode: int) -> str:
        if retcode == TRADE_RETCODE_DONE:
            return ST_FILLED
        if retcode == TRADE_RETCODE_DONE_PARTIAL:
            return ST_PARTIAL
        if retcode == TRADE_RETCODE_PLACED:
            return ST_ACCEPTED_NOT_FILLED
        if retcode in AMBIGUOUS_RETCODES:
            return ST_UNCERTAIN
        if retcode in REJECTION_RETCODES:
            return ST_ORDER_REJECTED
        return ST_UNCERTAIN

    def _confirm(self, record: ExecutionRecord, result: OrderResult, facts: dict[str, Any]) -> DemoExecutionResult:
        position = self._find_test_position(record)
        if position is None:
            # A successful retcode with no visible position is NOT proof of
            # execution; reconcile rather than assume.
            self._store.update(record.record_id, state=ST_UNCERTAIN, notes="retcode ok but no position visible")
            return self._resolve_uncertain(record, "retcode indicated success but no terminal position was found")

        record = self._store.update(
            record.record_id,
            position_id=int(position.ticket),
            entry_price=float(position.price_open),
        )
        deals = self._deals_for(record)
        opener = next((d for d in deals if d.is_entry_in), None)
        record = self._store.update(
            record.record_id,
            state=ST_OPEN,
            deal_ticket=int(opener.ticket) if opener else int(result.deal),
        )
        self._logger.info(
            "demo_order_filled",
            "demo order executed and confirmed at the terminal",
            record_id=record.record_id,
            position_id=position.ticket,
            order_ticket=record.order_ticket,
            deal_ticket=record.deal_ticket,
            entry_price=position.price_open,
            volume=position.volume,
        )
        return DemoExecutionResult(
            True,
            "executed",
            f"demo position {position.ticket} opened and confirmed",
            record=record,
            position=position,
            deal=opener,
            details=facts,
        )

    def _resolve_uncertain(self, record: ExecutionRecord, reason: str) -> DemoExecutionResult:
        """Never resend.  Look for the position; if found adopt, else halt."""

        position = self._find_test_position(record)
        if position is not None:
            record = self._store.update(
                record.record_id,
                position_id=int(position.ticket),
                entry_price=float(position.price_open),
            )
            deals = self._deals_for(record)
            opener = next((d for d in deals if d.is_entry_in), None)
            record = self._store.update(
                record.record_id,
                state=ST_OPEN,
                deal_ticket=int(opener.ticket) if opener else record.deal_ticket,
                notes=f"resolved after ambiguity: {reason}",
            )
            self._logger.warning(
                "demo_order_resolved",
                "ambiguous result resolved by terminal query (no resend)",
                record_id=record.record_id,
                position_id=position.ticket,
            )
            return DemoExecutionResult(True, "executed", "ambiguous result resolved: position found and adopted", record=record, position=position, deal=opener, details={})

        self._store.halt(f"uncertain demo execution {record.record_id}: {reason}")
        self._logger.error(
            "demo_execution_uncertain",
            "execution result uncertain and no position found; halting new submissions",
            record_id=record.record_id,
            reason=reason,
        )
        return DemoExecutionResult(False, "uncertain", f"execution result uncertain: {reason}", record=record)

    # -- lookups ---------------------------------------------------------- #
    def _find_test_position(self, record: ExecutionRecord) -> Position | None:
        positions = self._mt5.positions_get(self._config.symbol) or ()
        matches = [
            p
            for p in positions
            if int(p.magic) == self._test_magic
            and p.symbol == self._config.symbol
            and p.comment == self._comment
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1 and record.position_id:
            for position in matches:
                if int(position.ticket) == int(record.position_id):
                    return position
        return matches[0] if matches else None

    def _deals_for(self, record: ExecutionRecord) -> list[Deal]:
        if not record.position_id:
            return []
        return [
            d
            for d in self._mt5.history_deals_get(
                _epoch_dt(-30), _epoch_dt(1), symbol=self._config.symbol, position=int(record.position_id)
            )
        ]

    # -- cleanup ---------------------------------------------------------- #
    def cleanup(self, record_id: str, *, confirmed: bool) -> DemoExecutionResult:
        if not confirmed:
            raise DemoExecutionError("cleanup not confirmed: pass --confirm-cleanup to close the test position")
        record = self._store.get(record_id)
        if record is None:
            raise DemoExecutionError(f"unknown execution record: {record_id}")
        if int(record.magic) != self._test_magic or record.comment != self._comment:
            raise DemoExecutionError(
                "refusing cleanup: record was not created by the demo execution test "
                f"(magic={record.magic}, comment={record.comment!r})"
            )
        if not record.position_id:
            return DemoExecutionResult(False, "no_position", "record has no confirmed position to close", record=record)

        positions = self._mt5.positions_get(self._config.symbol) or ()
        target = next((p for p in positions if int(p.ticket) == int(record.position_id)), None)
        if target is None:
            self._store.update(record.record_id, state="position_closed", closed_at=now_iso())
            return DemoExecutionResult(False, "already_closed", "test position is not open at the terminal", record=record)
        # Ownership guard: only ever close the exact test position.
        if int(target.magic) != self._test_magic or target.comment != self._comment:
            raise DemoExecutionError(
                f"refusing cleanup: position {target.ticket} is not owned by the demo test"
            )

        info = self._mt5.symbol_info(self._config.symbol)
        tick = self._mt5.symbol_info_tick(self._config.symbol)
        order_type = ORDER_TYPE_SELL if target.is_buy else ORDER_TYPE_BUY
        price = float(tick.bid) if target.is_buy else float(tick.ask)
        request = {
            "action": TRADE_ACTION_DEAL,
            "symbol": self._config.symbol,
            "volume": float(target.volume),
            "type": order_type,
            "position": int(target.ticket),
            "price": price,
            "deviation": int(self._config.deviation_points),
            "magic": self._test_magic,
            "comment": self._comment,
            "type_filling": choose_filling(info),
        }
        result = self._mt5.order_send(request)

        remaining = self._mt5.positions_get(self._config.symbol) or ()
        still_open = any(int(p.ticket) == int(target.ticket) for p in remaining)
        if result.ok and not still_open:
            closes = [d for d in self._deals_for(record) if d.is_entry_out]
            close_deal = closes[-1] if closes else None
            record = self._store.update(
                record.record_id,
                state="position_closed",
                close_order_ticket=int(result.order),
                close_deal_ticket=int(close_deal.ticket) if close_deal else int(result.deal),
                close_price=float(result.price or price),
                closed_at=now_iso(),
            )
            self._logger.info(
                "demo_cleanup_done",
                "test position closed",
                record_id=record.record_id,
                position_id=target.ticket,
                close_deal_ticket=record.close_deal_ticket,
            )
            return DemoExecutionResult(True, "closed", f"test position {target.ticket} closed", record=record, deal=close_deal)

        self._logger.error(
            "demo_cleanup_failed",
            "test position close not confirmed",
            record_id=record.record_id,
            position_id=target.ticket,
            retcode=result.retcode,
        )
        return DemoExecutionResult(False, "close_failed", f"close not confirmed (retcode={result.retcode})", record=record)


def _epoch_dt(days_offset: int) -> datetime:
    return datetime.now(timezone.utc) + timedelta(days=days_offset)
