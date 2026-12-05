"""Execution engine: position management, reversal and safeguards.

The engine turns an authorized interpretation into real MT5 requests.  It:

* only ever touches positions carrying this bot's ``magic`` number (spec §10);
* follows the position/reversal truth table exactly (spec §10);
* verifies every order via ``retcode`` **and** a fresh position query, never
  assuming a successful Python call means an executed order;
* enforces the safeguards in spec §11 (lot, spread, deviation, exposure, trading
  switch, demo-only) and fails closed when the account mode cannot be verified.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import MT5Config
from .logging_utils import BonzoLogger
from .mt5_interface import (
    ORDER_FILLING_IOC,
    ORDER_TYPE_BUY,
    ORDER_TYPE_SELL,
    TRADE_ACTION_DEAL,
    AccountInfo,
    MT5Interface,
    OrderResult,
    Position,
    SymbolInfo,
    Tick,
)
from .strategy import SignalInterpretation
from .structure import DIRECTION_BUY, DIRECTION_SELL

ACTION_OPEN = "open"
ACTION_HOLD = "hold"
ACTION_REVERSE = "reverse"
ACTION_CLOSE_FAILED = "close_failed"
ACTION_OPEN_FAILED = "open_failed"
ACTION_DISABLED = "disabled"
ACTION_BLOCKED_DEMO = "blocked_demo"
ACTION_NO_ACTION = "no_action"
ACTION_SPREAD_BLOCK = "spread_block"
ACTION_EXPOSURE_BLOCK = "exposure_block"

_ORDER_COMMENT = "BONZO-L1"


class ExecutionError(RuntimeError):
    """Raised for unrecoverable execution-environment problems."""


@dataclass(frozen=True)
class ExecutionOutcome:
    """Result of one execution attempt, including reconciled position state."""

    action: str
    direction: str
    authorized: bool
    reason: str
    positions: tuple[Position, ...] = ()
    close_result: OrderResult | None = None
    open_result: OrderResult | None = None
    spread_points: float | None = None

    @property
    def position_side(self) -> str:
        if not self.positions:
            return "FLAT"
        return "BUY" if self.positions[0].is_buy else "SELL"

    def as_fields(self) -> dict[str, object]:
        fields: dict[str, object] = {
            "action": self.action,
            "direction": self.direction,
            "authorized": self.authorized,
            "reason": self.reason,
            "position": self.position_side,
            "open_positions": len(self.positions),
        }
        if self.spread_points is not None:
            fields["spread_points"] = round(float(self.spread_points), 2)
        if self.close_result is not None:
            fields["close_retcode"] = self.close_result.retcode
        if self.open_result is not None:
            fields["open_retcode"] = self.open_result.retcode
        return fields


class ExecutionEngine:
    """Masked position management for a single instrument + magic number."""

    def __init__(
        self,
        mt5: MT5Interface,
        config: MT5Config,
        logger: BonzoLogger,
    ) -> None:
        self._mt5 = mt5
        self._config = config
        self._logger = logger

    # -- account / safeties ---------------------------------------------- #
    def validate_account(self, account: AccountInfo) -> None:
        """Fail closed when a demo-only bot is pointed at a non-demo account."""

        if self._config.demo_only and not account.is_demo:
            raise ExecutionError(
                "demo_only is enabled but the connected account is not a demo "
                f"account (trade_mode={account.trade_mode}); refusing to trade"
            )

    def bot_positions(self, symbol: str | None = None) -> list[Position]:
        """Return only the positions owned by this bot (magic + symbol)."""

        target = symbol or self._config.symbol
        positions = self._mt5.positions_get(target) or ()
        return [
            position
            for position in positions
            if int(position.magic) == int(self._config.magic) and position.symbol == target
        ]

    def reconcile(self, symbol: str | None = None) -> list[Position]:
        """Re-query actual MT5 positions owned by this bot."""

        return self.bot_positions(symbol)

    # -- main entry ------------------------------------------------------- #
    def execute(self, interpretation: SignalInterpretation) -> ExecutionOutcome:
        symbol = self._config.symbol
        positions = self.bot_positions(symbol)
        position_side = "FLAT" if not positions else ("BUY" if positions[0].is_buy else "SELL")

        # (1) Master trading switch -------------------------------------------------
        if not self._config.trading_enabled:
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_DISABLED,
                    direction=interpretation.direction,
                    authorized=False,
                    reason="trading_disabled",
                    positions=tuple(positions),
                ),
                event="exec_disabled",
                message="trading disabled; no order submitted",
            )

        # (2) Demo-only enforcement (fail closed) -----------------------------------
        account = self._mt5.account_info()
        if account is None:
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_BLOCKED_DEMO,
                    direction=interpretation.direction,
                    authorized=False,
                    reason="account_unavailable",
                    positions=tuple(positions),
                ),
                event="exec_blocked",
                message="account_info() unavailable; failing closed",
            )
        if self._config.demo_only and not account.is_demo:
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_BLOCKED_DEMO,
                    direction=interpretation.direction,
                    authorized=False,
                    reason="not_demo_account",
                    positions=tuple(positions),
                ),
                event="exec_blocked",
                message="demo_only enabled but account is not demo; failing closed",
                trade_mode=account.trade_mode,
            )

        # (3) Setup eligibility -----------------------------------------------------
        if not interpretation.eligible:
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_NO_ACTION,
                    direction=interpretation.direction,
                    authorized=False,
                    reason=interpretation.reject_reason or "ineligible",
                    positions=tuple(positions),
                ),
                event="exec_no_action",
                message="setup not eligible; holding current position",
            )

        # (4) Market/tick + spread --------------------------------------------------
        tick = self._mt5.symbol_info_tick(symbol)
        symbol_info = self._mt5.symbol_info(symbol)
        if tick is None or symbol_info is None or symbol_info.point <= 0:
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_NO_ACTION,
                    direction=interpretation.direction,
                    authorized=False,
                    reason="market_data_unavailable",
                    positions=tuple(positions),
                ),
                event="exec_no_action",
                message="tick/symbol info unavailable",
            )
        spread_points = (float(tick.ask) - float(tick.bid)) / float(symbol_info.point)
        if spread_points > float(self._config.max_spread_points):
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_SPREAD_BLOCK,
                    direction=interpretation.direction,
                    authorized=False,
                    reason="spread_too_wide",
                    positions=tuple(positions),
                    spread_points=spread_points,
                ),
                event="exec_spread_block",
                message="spread exceeds the configured maximum",
                max_spread_points=self._config.max_spread_points,
            )

        # (5) Exposure guard --------------------------------------------------------
        if len(positions) > int(self._config.max_open_positions):
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_EXPOSURE_BLOCK,
                    direction=interpretation.direction,
                    authorized=False,
                    reason="exposure_limit",
                    positions=tuple(positions),
                    spread_points=spread_points,
                ),
                event="exec_exposure_block",
                message="open exposure exceeds the configured maximum",
                max_open_positions=self._config.max_open_positions,
            )

        # (6) Truth table -----------------------------------------------------------
        return self._apply_decision(interpretation, positions, position_side, tick, symbol_info, spread_points)

    # -- truth table ------------------------------------------------------ #
    def _apply_decision(
        self,
        interpretation: SignalInterpretation,
        positions: list[Position],
        position_side: str,
        tick: Tick,
        symbol_info: SymbolInfo,
        spread_points: float,
    ) -> ExecutionOutcome:
        direction = interpretation.direction
        current: Position | None = positions[0] if positions else None

        if current is None:
            result = self._open(direction, tick, symbol_info)
            verified = self.bot_positions()
            if not result.ok or not verified:
                return self._log_outcome(
                    ExecutionOutcome(
                        action=ACTION_OPEN_FAILED,
                        direction=direction,
                        authorized=True,
                        reason="open_rejected" if not result.ok else "open_not_confirmed",
                        positions=tuple(verified),
                        open_result=result,
                        spread_points=spread_points,
                    ),
                    event="exec_open_failed",
                    message="open order was not confirmed",
                )
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_OPEN,
                    direction=direction,
                    authorized=True,
                    reason="opened",
                    positions=tuple(verified),
                    open_result=result,
                    spread_points=spread_points,
                ),
                event="exec_open",
                message="position opened",
            )

        same_side = (current.is_buy and direction == DIRECTION_BUY) or (
            current.is_sell and direction == DIRECTION_SELL
        )
        if same_side:
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_HOLD,
                    direction=direction,
                    authorized=True,
                    reason="already_aligned",
                    positions=tuple(positions),
                    spread_points=spread_points,
                ),
                event="exec_hold",
                message="existing position already matches the decision",
            )

        # Opposite direction: close first, verify, then open the reverse.
        close_result = self._close(current, tick, symbol_info)
        remaining = self.bot_positions()
        still_open = any(position.ticket == current.ticket for position in remaining)
        if not close_result.ok or still_open:
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_CLOSE_FAILED,
                    direction=direction,
                    authorized=True,
                    reason="close_not_confirmed",
                    positions=tuple(remaining),
                    close_result=close_result,
                    spread_points=spread_points,
                ),
                event="exec_close_failed",
                message="close of the existing position was not confirmed; reverse aborted",
            )

        open_result = self._open(direction, tick, symbol_info)
        verified = self.bot_positions()
        aligned = any(
            (position.is_buy and direction == DIRECTION_BUY)
            or (position.is_sell and direction == DIRECTION_SELL)
            for position in verified
        )
        if not open_result.ok or not aligned:
            return self._log_outcome(
                ExecutionOutcome(
                    action=ACTION_OPEN_FAILED,
                    direction=direction,
                    authorized=True,
                    reason="reverse_open_not_confirmed",
                    positions=tuple(verified),
                    close_result=close_result,
                    open_result=open_result,
                    spread_points=spread_points,
                ),
                event="exec_open_failed",
                message="reverse open was not confirmed",
            )
        return self._log_outcome(
            ExecutionOutcome(
                action=ACTION_REVERSE,
                direction=direction,
                authorized=True,
                reason="reversed",
                positions=tuple(verified),
                close_result=close_result,
                open_result=open_result,
                spread_points=spread_points,
            ),
            event="exec_reverse",
            message="position reversed",
        )

    # -- order helpers ---------------------------------------------------- #
    def _open(self, direction: str, tick: Tick, symbol_info: SymbolInfo) -> OrderResult:
        if direction == DIRECTION_BUY:
            order_type, price = ORDER_TYPE_BUY, float(tick.ask)
        else:
            order_type, price = ORDER_TYPE_SELL, float(tick.bid)
        request = {
            "action": TRADE_ACTION_DEAL,
            "symbol": symbol_info.name or self._config.symbol,
            "volume": float(self._config.lot),
            "type": order_type,
            "price": price,
            "deviation": int(self._config.deviation_points),
            "magic": int(self._config.magic),
            "comment": _ORDER_COMMENT,
            "type_filling": ORDER_FILLING_IOC,
        }
        return self._order(request)

    def _close(self, position: Position, tick: Tick, symbol_info: SymbolInfo) -> OrderResult:
        if position.is_buy:
            order_type, price = ORDER_TYPE_SELL, float(tick.bid)
        else:
            order_type, price = ORDER_TYPE_BUY, float(tick.ask)
        request = {
            "action": TRADE_ACTION_DEAL,
            "symbol": symbol_info.name or self._config.symbol,
            "volume": float(position.volume),
            "type": order_type,
            "position": int(position.ticket),
            "price": price,
            "deviation": int(self._config.deviation_points),
            "magic": int(self._config.magic),
            "comment": _ORDER_COMMENT,
            "type_filling": ORDER_FILLING_IOC,
        }
        return self._order(request)

    def _order(self, request: dict[str, object]) -> OrderResult:
        result = self._mt5.order_send(request)
        self._logger.info(
            "order_result",
            "order request submitted",
            request_type=request.get("type"),
            position=request.get("position"),
            volume=request.get("volume"),
            price=request.get("price"),
            retcode=result.retcode,
            deal=result.deal,
            ok=result.ok,
        )
        return result

    # -- logging ---------------------------------------------------------- #
    def _log_outcome(self, outcome: ExecutionOutcome, *, event: str, message: str, **extra: object) -> ExecutionOutcome:
        fields = outcome.as_fields()
        fields.update(extra)
        self._logger.info(event, message, **fields)
        return outcome
