"""Deterministic, in-memory MetaTrader 5 double for the Level 1 test-suite.

The mock mirrors the small surface defined by ``bonzo.live.mt5_interface`` and
never touches a real terminal.  It can simulate order rejection, close failure
and rate-fetch failure so the execution and recovery paths can be tested without
sending a single real order.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from bonzo.live.mt5_interface import (
    ACCOUNT_TRADE_MODE_DEMO,
    DEAL_ENTRY_IN,
    DEAL_ENTRY_OUT,
    POSITION_TYPE_BUY,
    POSITION_TYPE_SELL,
    SYMBOL_FILLING_FOK,
    SYMBOL_FILLING_IOC,
    TRADE_RETCODE_DONE,
    TRADE_RETCODE_PLACED,
    AccountInfo,
    Candle,
    Deal,
    OrderResult,
    Position,
    SymbolInfo,
    TerminalInfo,
    Tick,
)

STEP_SECONDS = 300


def make_candles(
    count: int,
    *,
    start: int = 1_700_000_000,
    base: float = 2000.0,
    seed: int = 0,
    step: int = STEP_SECONDS,
) -> list[Candle]:
    """Return ``count`` deterministic pseudo-random M5 candles (oldest first)."""

    rng = np.random.default_rng(seed)
    candles: list[Candle] = []
    price = float(base)
    stamp = int(start)
    for _ in range(count):
        open_ = price
        close = open_ + float(rng.normal(0.0, 0.4))
        high = max(open_, close) + float(abs(rng.normal(0.0, 0.3)))
        low = min(open_, close) - float(abs(rng.normal(0.0, 0.3)))
        candles.append(
            Candle(
                time=stamp,
                open=open_,
                high=high,
                low=low,
                close=close,
                tick_volume=int(rng.integers(1, 500)),
                spread=20,
                real_volume=0,
            )
        )
        price = close
        stamp += step
    return candles


class MockMT5:
    """In-memory implementation of :class:`bonzo.live.mt5_interface.MT5Interface`."""

    def __init__(
        self,
        *,
        candles: Sequence[Candle] | None = None,
        forming: Candle | None = None,
        account: AccountInfo | None = None,
        symbol_info: SymbolInfo | None = None,
        tick: Tick | None = None,
        positions: Sequence[Position] | None = None,
        init_ok: bool = True,
        connected: bool = True,
        symbol_select_ok: bool = True,
    ) -> None:
        self.completed = list(candles or [])
        self.forming = forming
        self.account = account or AccountInfo(
            login=12345678,
            server="MockBroker-Demo",
            currency="USD",
            leverage=100,
            trade_mode=ACCOUNT_TRADE_MODE_DEMO,
        )
        self.symbol_info_data = symbol_info or SymbolInfo(
            name="XAUUSD",
            description="Gold vs US Dollar",
            digits=2,
            point=0.01,
            spread=20,
            trade_contract_size=100.0,
            trade_mode=4,
            volume_min=0.01,
            volume_step=0.01,
            volume_max=100.0,
            filling_mode=SYMBOL_FILLING_FOK | SYMBOL_FILLING_IOC,
        )
        self.tick = tick or Tick(time=1_700_000_000, bid=2000.0, ask=2000.2, last=2000.1, volume=1)
        self.positions = list(positions or [])
        self.deals: list[Deal] = []

        self.init_ok = init_ok
        self.connected = connected
        self.symbol_select_ok = symbol_select_ok

        self.initialized = False
        self.rates_calls = 0
        self.fail_rates = False
        self.close_should_fail = False
        self.open_should_fail = False
        #: Simulate transport ambiguity: the order really executes but the
        #: response is lost (retcode 10031).
        self.ambiguous_open = False
        #: Simulate "accepted but not filled": retcode 10008, no position.
        self.placed_only = False
        #: Simulate a partial fill: the position really opens but the broker
        #: reports retcode 10010 (done, partial).
        self.partial_open = False
        self.order_calls: list[dict[str, Any]] = []
        self._next_ticket = 1000
        self._next_deal = 5000

    # -- lifecycle -------------------------------------------------------- #
    def initialize(self) -> bool:
        self.initialized = self.init_ok
        return self.init_ok

    def shutdown(self) -> None:
        self.initialized = False

    def last_error(self) -> tuple[int, str]:
        return (0, "ok")

    # -- info ------------------------------------------------------------- #
    def terminal_info(self) -> TerminalInfo | None:
        return TerminalInfo(
            company="MockBroker",
            name="MockTerminal",
            build=4000,
            connected=self.connected,
            maxbars=100000,
        )

    def account_info(self) -> AccountInfo | None:
        return self.account

    def symbol_info(self, symbol: str) -> SymbolInfo | None:
        return self.symbol_info_data

    def symbol_select(self, symbol: str, enable: bool = True) -> bool:
        return self.symbol_select_ok

    def symbol_info_tick(self, symbol: str) -> Tick | None:
        return self.tick

    # -- market data ------------------------------------------------------ #
    def copy_rates_from_pos(
        self, symbol: str, timeframe: int, start_pos: int, count: int
    ) -> Sequence[Candle]:
        self.rates_calls += 1
        if self.fail_rates:
            raise RuntimeError("rates unavailable")
        if count <= 0:
            return []
        series = list(self.completed)
        if self.forming is not None:
            series.append(self.forming)
        return series[-count:]

    # -- positions / orders ---------------------------------------------- #
    def positions_get(self, symbol: str | None = None) -> Sequence[Position]:
        if symbol is None:
            return list(self.positions)
        return [position for position in self.positions if position.symbol == symbol]

    def orders_get(self, symbol: str | None = None) -> Sequence[Any]:
        return []

    def history_deals_get(
        self,
        date_from: Any,
        date_to: Any,
        *,
        symbol: str | None = None,
        position: int | None = None,
    ) -> Sequence[Deal]:
        deals = list(self.deals)
        if symbol is not None:
            deals = [deal for deal in deals if deal.symbol == symbol]
        if position is not None:
            deals = [deal for deal in deals if deal.position_id == int(position)]
        return deals

    def order_send(self, request: dict[str, Any]) -> OrderResult:
        self.order_calls.append(dict(request))
        ticket = request.get("position")
        if ticket is not None:  # close request
            if self.close_should_fail:
                return OrderResult(retcode=10004, comment="requote", request=request)
            closed = [p for p in self.positions if p.ticket == int(ticket)]
            self.positions = [
                position for position in self.positions if position.ticket != int(ticket)
            ]
            if closed:
                self._record_deal(
                    entry=DEAL_ENTRY_OUT,
                    position=closed[0],
                    volume=float(request.get("volume", closed[0].volume)),
                    price=float(request.get("price", closed[0].price_open)),
                )
            return OrderResult(
                retcode=TRADE_RETCODE_DONE,
                deal=int(ticket),
                order=int(ticket),
                volume=float(request.get("volume", 0.0)),
                price=float(request.get("price", 0.0)),
                comment="close",
                request=request,
            )

        if self.open_should_fail:  # open request
            return OrderResult(retcode=10006, comment="rejected", request=request)

        if self.placed_only:  # accepted but never filled: no position is created
            return OrderResult(retcode=TRADE_RETCODE_PLACED, comment="placed", request=request)

        new_ticket = self._next_ticket
        self._next_ticket += 1
        position = Position(
            ticket=new_ticket,
            symbol=str(request.get("symbol")),
            type=int(request.get("type", POSITION_TYPE_BUY)),
            volume=float(request.get("volume", 0.01)),
            price_open=float(request.get("price", 0.0)),
            magic=int(request.get("magic", 0)),
            comment=str(request.get("comment", "")),
        )
        self.positions.append(position)
        self._record_deal(
            entry=DEAL_ENTRY_IN,
            position=position,
            volume=position.volume,
            price=position.price_open,
        )
        if self.ambiguous_open:
            # The order really executed, but the response is lost in transit.
            return OrderResult(retcode=10031, comment="timeout", request=request)
        if self.partial_open:
            return OrderResult(
                retcode=10010,
                deal=new_ticket,
                order=new_ticket,
                volume=position.volume,
                price=position.price_open,
                comment="partial",
                request=request,
            )
        return OrderResult(
            retcode=TRADE_RETCODE_DONE,
            deal=new_ticket,
            order=new_ticket,
            volume=float(request.get("volume", 0.0)),
            price=float(request.get("price", 0.0)),
            comment="open",
            request=request,
        )

    def _record_deal(
        self,
        *,
        entry: int,
        position: Position,
        volume: float,
        price: float,
    ) -> Deal:
        deal = Deal(
            ticket=self._next_deal,
            order=position.ticket,
            position_id=position.ticket,
            symbol=position.symbol,
            type=position.type,
            entry=entry,
            volume=float(volume),
            price=float(price),
            profit=0.0,
            magic=position.magic,
            comment=position.comment,
            time=int(time.time()),
        )
        self._next_deal += 1
        self.deals.append(deal)
        return deal

    # -- test helpers ----------------------------------------------------- #
    def add_position(
        self,
        *,
        ticket: int,
        direction: str,
        magic: int,
        symbol: str = "XAUUSD",
        volume: float = 0.01,
    ) -> Position:
        position = Position(
            ticket=ticket,
            symbol=symbol,
            type=POSITION_TYPE_BUY if direction == "BUY" else POSITION_TYPE_SELL,
            volume=volume,
            price_open=2000.0,
            magic=magic,
            comment="manual",
        )
        self.positions.append(position)
        return position
