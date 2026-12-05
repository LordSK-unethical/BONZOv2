"""Thin abstraction over the MetaTrader 5 Python API.

The rest of the bot depends only on :class:`MT5Interface`, never on the
``MetaTrader5`` package directly.  This keeps every module importable (and
unit-testable) on interpreters where ``MetaTrader5`` is not installed, and lets
the test-suite drive a deterministic :class:`MockMT5`.

``MetaTrader5`` wheels are only published for Python 3.13; the live bot must run
on that interpreter.  The import is therefore deferred to ``RealMT5.__init__``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, Sequence, runtime_checkable

# --------------------------------------------------------------------------- #
# MetaTrader 5 numeric constants (mirrored so mocks need no mt5 install)
# --------------------------------------------------------------------------- #
POSITION_TYPE_BUY = 0
POSITION_TYPE_SELL = 1

ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1

TRADE_ACTION_DEAL = 1

ORDER_TIME_GTC = 0
ORDER_FILLING_FOK = 0
ORDER_FILLING_IOC = 1
ORDER_FILLING_RETURN = 2

TRADE_RETCODE_DONE = 10009
TRADE_RETCODE_PLACED = 10008

ACCOUNT_TRADE_MODE_DEMO = 0
ACCOUNT_TRADE_MODE_CONTEST = 1
ACCOUNT_TRADE_MODE_REAL = 2

#: Symbol ``filling_mode`` bitmask (distinct from the order-request enum above).
SYMBOL_FILLING_FOK = 1
SYMBOL_FILLING_IOC = 2

#: Deal ``entry`` values.
DEAL_ENTRY_IN = 0
DEAL_ENTRY_OUT = 1
DEAL_ENTRY_INOUT = 2
DEAL_ENTRY_OUT_BY = 3

TIMEFRAME_NAMES = {
    "M1": 1, "M2": 2, "M3": 3, "M4": 4, "M5": 5, "M6": 6,
    "M10": 10, "M12": 12, "M15": 15, "M20": 20, "M30": 30,
    "H1": 16385, "H2": 16386, "H3": 16387, "H4": 16388,
    "H6": 16390, "H8": 16392, "H12": 16396,
    "D1": 16408, "W1": 32769, "MN1": 49153,
}


def timeframe_code(name: str) -> int:
    """Map a timeframe name (e.g. ``"M5"``) to its MT5 enum value."""

    key = str(name).upper()
    if key not in TIMEFRAME_NAMES:
        raise ValueError(f"unknown timeframe: {name}")
    return TIMEFRAME_NAMES[key]


def _to_utc(epoch_seconds: int | float) -> datetime:
    return datetime.fromtimestamp(int(epoch_seconds), tz=timezone.utc)


# --------------------------------------------------------------------------- #
# Plain data containers (broker-agnostic)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TerminalInfo:
    company: str
    name: str
    build: int
    connected: bool
    maxbars: int


@dataclass(frozen=True)
class AccountInfo:
    login: int
    server: str
    currency: str
    leverage: int
    trade_mode: int
    balance: float = 0.0
    equity: float = 0.0
    margin: float = 0.0
    margin_free: float = 0.0
    trade_allowed: bool = True
    name: str = ""

    @property
    def is_demo(self) -> bool:
        return int(self.trade_mode) in (
            ACCOUNT_TRADE_MODE_DEMO,
            ACCOUNT_TRADE_MODE_CONTEST,
        )

    @property
    def is_real(self) -> bool:
        return int(self.trade_mode) == ACCOUNT_TRADE_MODE_REAL


@dataclass(frozen=True)
class SymbolInfo:
    name: str
    description: str
    digits: int
    point: float
    spread: int
    trade_contract_size: float
    trade_mode: int
    volume_min: float = 0.01
    volume_step: float = 0.01
    volume_max: float = 0.0
    filling_mode: int = 0
    visible: bool = True

    @property
    def filling_modes(self) -> tuple[str, ...]:
        """Human-readable list of the broker's supported filling modes."""
        modes = []
        if self.filling_mode & SYMBOL_FILLING_FOK:
            modes.append("FOK")
        if self.filling_mode & SYMBOL_FILLING_IOC:
            modes.append("IOC")
        return tuple(modes)


@dataclass(frozen=True)
class Tick:
    time: int
    bid: float
    ask: float
    last: float
    volume: int


@dataclass(frozen=True)
class Candle:
    time: int  # broker server time (epoch seconds)
    open: float
    high: float
    low: float
    close: float
    tick_volume: int
    spread: int
    real_volume: int

    @property
    def timestamp(self) -> datetime:
        return _to_utc(self.time)


@dataclass(frozen=True)
class Position:
    ticket: int
    symbol: str
    type: int
    volume: float
    price_open: float
    magic: int
    comment: str
    sl: float = 0.0
    tp: float = 0.0
    profit: float = 0.0

    @property
    def is_buy(self) -> bool:
        return int(self.type) == POSITION_TYPE_BUY

    @property
    def is_sell(self) -> bool:
        return int(self.type) == POSITION_TYPE_SELL


@dataclass(frozen=True)
class Deal:
    """One executed deal from the terminal history (authoritative fill record).

    Deal, order and position identifiers are three distinct values and must
    never be conflated (spec §8).
    """

    ticket: int
    order: int
    position_id: int
    symbol: str
    type: int
    entry: int
    volume: float
    price: float
    profit: float
    magic: int
    comment: str
    time: int

    @property
    def is_entry_in(self) -> bool:
        return int(self.entry) in (DEAL_ENTRY_IN, DEAL_ENTRY_INOUT)

    @property
    def is_entry_out(self) -> bool:
        return int(self.entry) in (DEAL_ENTRY_OUT, DEAL_ENTRY_INOUT, DEAL_ENTRY_OUT_BY)


@dataclass(frozen=True)
class OrderResult:
    retcode: int
    deal: int = 0
    order: int = 0
    volume: float = 0.0
    price: float = 0.0
    comment: str = ""
    request: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return int(self.retcode) in (TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED)


@runtime_checkable
class MT5Interface(Protocol):
    """Minimal MT5 surface used by the bot."""

    def initialize(self) -> bool: ...

    def shutdown(self) -> None: ...

    def last_error(self) -> tuple[int, str]: ...

    def terminal_info(self) -> TerminalInfo | None: ...

    def account_info(self) -> AccountInfo | None: ...

    def symbol_info(self, symbol: str) -> SymbolInfo | None: ...

    def symbol_select(self, symbol: str, enable: bool = True) -> bool: ...

    def symbol_info_tick(self, symbol: str) -> Tick | None: ...

    def copy_rates_from_pos(self, symbol: str, timeframe: int, start_pos: int, count: int) -> Sequence[Candle]: ...

    def positions_get(self, symbol: str | None = None) -> Sequence[Position]: ...

    def orders_get(self, symbol: str | None = None) -> Sequence[Any]: ...

    def history_deals_get(
        self,
        date_from: datetime,
        date_to: datetime,
        *,
        symbol: str | None = None,
        position: int | None = None,
    ) -> Sequence[Deal]: ...

    def order_send(self, request: dict[str, Any]) -> OrderResult: ...


# --------------------------------------------------------------------------- #
# Real implementation
# --------------------------------------------------------------------------- #
class RealMT5:
    """``MT5Interface`` backed by the actual ``MetaTrader5`` package."""

    def __init__(
        self,
        path: str | None = None,
        *,
        login: int | None = None,
        password: str | None = None,
        server: str | None = None,
        timeout: int | None = None,
    ) -> None:
        try:
            import MetaTrader5 as mt5  # type: ignore import-not-found
        except ImportError as exc:  # pragma: no cover - depends on interpreter
            raise RuntimeError(
                "MetaTrader5 is not installed. The live bot must run on Python 3.13."
            ) from exc
        self._mt5 = mt5
        self._path = path
        self._login = login
        self._password = password
        self._server = server
        self._timeout = timeout

    def initialize(self) -> bool:
        kwargs: dict[str, Any] = {}
        if self._path:
            kwargs["path"] = self._path
        if self._login is not None:
            kwargs["login"] = int(self._login)
        if self._password is not None:
            kwargs["password"] = str(self._password)
        if self._server is not None:
            kwargs["server"] = str(self._server)
        if self._timeout is not None:
            kwargs["timeout"] = int(self._timeout)
        if kwargs:
            return bool(self._mt5.initialize(**kwargs))
        return bool(self._mt5.initialize())

    def shutdown(self) -> None:
        self._mt5.shutdown()

    def last_error(self) -> tuple[int, str]:
        code, message = self._mt5.last_error()
        return int(code), str(message)

    def terminal_info(self) -> TerminalInfo | None:
        info = self._mt5.terminal_info()
        if info is None:
            return None
        return TerminalInfo(
            company=str(getattr(info, "company", "")),
            name=str(getattr(info, "name", "")),
            build=int(getattr(info, "build", 0)),
            connected=bool(getattr(info, "connected", False)),
            maxbars=int(getattr(info, "maxbars", 0)),
        )

    def account_info(self) -> AccountInfo | None:
        info = self._mt5.account_info()
        if info is None:
            return None
        return AccountInfo(
            login=int(getattr(info, "login", 0)),
            server=str(getattr(info, "server", "")),
            currency=str(getattr(info, "currency", "")),
            leverage=int(getattr(info, "leverage", 0)),
            trade_mode=int(getattr(info, "trade_mode", -1)),
            balance=float(getattr(info, "balance", 0.0)),
            equity=float(getattr(info, "equity", 0.0)),
            margin=float(getattr(info, "margin", 0.0)),
            margin_free=float(getattr(info, "margin_free", 0.0)),
            trade_allowed=bool(getattr(info, "trade_allowed", True)),
            name=str(getattr(info, "name", "")),
        )

    def symbol_info(self, symbol: str) -> SymbolInfo | None:
        info = self._mt5.symbol_info(symbol)
        if info is None:
            return None
        return SymbolInfo(
            name=str(getattr(info, "name", symbol)),
            description=str(getattr(info, "description", "")),
            digits=int(getattr(info, "digits", 0)),
            point=float(getattr(info, "point", 0.0)),
            spread=int(getattr(info, "spread", 0)),
            trade_contract_size=float(getattr(info, "trade_contract_size", 0.0)),
            trade_mode=int(getattr(info, "trade_mode", -1)),
            volume_min=float(getattr(info, "volume_min", 0.01)),
            volume_step=float(getattr(info, "volume_step", 0.01)),
            volume_max=float(getattr(info, "volume_max", 0.0)),
            filling_mode=int(getattr(info, "filling_mode", 0)),
            visible=bool(getattr(info, "visible", True)),
        )

    def symbol_select(self, symbol: str, enable: bool = True) -> bool:
        return bool(self._mt5.symbol_select(symbol, enable))

    def symbol_info_tick(self, symbol: str) -> Tick | None:
        tick = self._mt5.symbol_info_tick(symbol)
        if tick is None:
            return None
        return Tick(
            time=int(getattr(tick, "time", 0)),
            bid=float(getattr(tick, "bid", 0.0)),
            ask=float(getattr(tick, "ask", 0.0)),
            last=float(getattr(tick, "last", 0.0)),
            volume=int(getattr(tick, "volume", 0)),
        )

    def copy_rates_from_pos(self, symbol: str, timeframe: int, start_pos: int, count: int) -> Sequence[Candle]:
        rates = self._mt5.copy_rates_from_pos(symbol, timeframe, start_pos, count)
        if rates is None:
            return []
        return [
            Candle(
                time=int(row["time"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                tick_volume=int(row["tick_volume"]),
                spread=int(row["spread"]),
                real_volume=int(row["real_volume"]),
            )
            for row in rates
        ]

    def positions_get(self, symbol: str | None = None) -> Sequence[Position]:
        raw = self._mt5.positions_get(symbol=symbol) if symbol else self._mt5.positions_get()
        if raw is None:
            return []
        return [
            Position(
                ticket=int(getattr(p, "ticket", 0)),
                symbol=str(getattr(p, "symbol", "")),
                type=int(getattr(p, "type", -1)),
                volume=float(getattr(p, "volume", 0.0)),
                price_open=float(getattr(p, "price_open", 0.0)),
                magic=int(getattr(p, "magic", 0)),
                comment=str(getattr(p, "comment", "")),
                sl=float(getattr(p, "sl", 0.0)),
                tp=float(getattr(p, "tp", 0.0)),
                profit=float(getattr(p, "profit", 0.0)),
            )
            for p in raw
        ]

    def orders_get(self, symbol: str | None = None) -> Sequence[Any]:
        raw = self._mt5.orders_get(symbol=symbol) if symbol else self._mt5.orders_get()
        return list(raw) if raw else []

    def history_deals_get(
        self,
        date_from: datetime,
        date_to: datetime,
        *,
        symbol: str | None = None,
        position: int | None = None,
    ) -> Sequence[Deal]:
        kwargs: dict[str, Any] = {}
        if symbol:
            kwargs["symbol"] = symbol
        if position is not None:
            kwargs["position"] = int(position)
        raw = self._mt5.history_deals_get(date_from, date_to, **kwargs)
        if raw is None:
            return []
        return [
            Deal(
                ticket=int(getattr(deal, "ticket", 0)),
                order=int(getattr(deal, "order", 0)),
                position_id=int(getattr(deal, "position_id", 0)),
                symbol=str(getattr(deal, "symbol", "")),
                type=int(getattr(deal, "type", -1)),
                entry=int(getattr(deal, "entry", -1)),
                volume=float(getattr(deal, "volume", 0.0)),
                price=float(getattr(deal, "price", 0.0)),
                profit=float(getattr(deal, "profit", 0.0)),
                magic=int(getattr(deal, "magic", 0)),
                comment=str(getattr(deal, "comment", "")),
                time=int(getattr(deal, "time", 0)),
            )
            for deal in raw
        ]

    def order_send(self, request: dict[str, Any]) -> OrderResult:
        result = self._mt5.order_send(request)
        if result is None:
            return OrderResult(retcode=-1, comment="order_send returned None", request=request)
        return OrderResult(
            retcode=int(getattr(result, "retcode", -1)),
            deal=int(getattr(result, "deal", 0)),
            order=int(getattr(result, "order", 0)),
            volume=float(getattr(result, "volume", 0.0)),
            price=float(getattr(result, "price", 0.0)),
            comment=str(getattr(result, "comment", "")),
            request=dict(request),
        )
