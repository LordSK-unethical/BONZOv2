"""MT5 market data: connection/validation feed and the rolling candle window.

Only *completed* candles ever enter the window.  The MT5 terminal always
returns the currently forming bar at position ``0``; it is dropped before the
data reaches the model so an incomplete candle can never be used for a
completed-candle inference cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from .config import MT5Config
from .logging_utils import BonzoLogger
from .mt5_interface import (
    AccountInfo,
    Candle,
    MT5Interface,
    SymbolInfo,
    TerminalInfo,
    Tick,
    timeframe_code,
)

#: Expected M5 step between consecutive candles.
EXPECTED_STEP_SECONDS = 300


class DataError(RuntimeError):
    """Raised when market data is missing, duplicated or out of order."""


@dataclass(frozen=True)
class FeedSnapshot:
    """Result of a connection/validation attempt."""

    terminal: TerminalInfo
    account: AccountInfo
    symbol: SymbolInfo


class MT5DataFeed:
    """Connect to an already-running MT5 terminal and retrieve M5 candles."""

    def __init__(self, mt5: MT5Interface, config: MT5Config, logger: BonzoLogger) -> None:
        self._mt5 = mt5
        self._config = config
        self._logger = logger
        self._timeframe = timeframe_code(config.timeframe)

    # -- lifecycle -------------------------------------------------------- #
    def connect(self) -> FeedSnapshot:
        """Initialise the terminal and validate account + symbol."""

        if not self._mt5.initialize():
            code, message = self._mt5.last_error()
            raise DataError(f"MT5 initialize failed ({code}): {message}")

        terminal = self._mt5.terminal_info()
        if terminal is None:
            raise DataError("MT5 terminal_info() returned None after initialize()")
        if not terminal.connected:
            raise DataError("MT5 terminal is not connected to the broker")

        account = self._mt5.account_info()
        if account is None:
            raise DataError("MT5 account_info() returned None")

        symbol = self._config.symbol
        if not self._mt5.symbol_select(symbol, True):
            code, message = self._mt5.last_error()
            raise DataError(f"symbol_select({symbol}) failed ({code}): {message}")
        info = self._mt5.symbol_info(symbol)
        if info is None:
            raise DataError(f"symbol_info({symbol}) returned None")
        if info.trade_mode == 0 and info.point <= 0:  # trade disabled sentinel
            raise DataError(f"symbol {symbol} is not tradeable (trade_mode={info.trade_mode})")

        self._logger.info(
            "mt5_connected",
            "MT5 connection validated",
            terminal=terminal.name,
            company=terminal.company,
            build=terminal.build,
            login=account.login,
            server=account.server,
            currency=account.currency,
            symbol=symbol,
            trade_mode=account.trade_mode,
        )
        return FeedSnapshot(terminal=terminal, account=account, symbol=info)

    def shutdown(self) -> None:
        self._mt5.shutdown()

    def reconnect(self) -> FeedSnapshot:
        """Best-effort reconnect used after a temporary terminal disconnection."""

        try:
            self._mt5.shutdown()
        except Exception:  # noqa: BLE001 - shutdown must never mask the real error
            pass
        return self.connect()

    # -- market data ------------------------------------------------------ #
    def fetch_completed(self, count: int) -> list[Candle]:
        """Return ``count`` completed candles, newest last, forming bar dropped."""

        if count < 1:
            raise ValueError("count must be >= 1")
        raw = list(self._mt5.copy_rates_from_pos(self._config.symbol, self._timeframe, 0, count + 1))
        if len(raw) < 2:
            code, message = self._mt5.last_error()
            raise DataError(f"MT5 returned too few candles ({len(raw)}) ({code}): {message}")
        # Position 0 is the currently forming bar; drop it.
        completed = raw[:-1]
        completed.sort(key=lambda candle: candle.time)
        return completed[-count:]

    def current_tick(self) -> Tick | None:
        return self._mt5.symbol_info_tick(self._config.symbol)


class RollingCandleWindow:
    """Completed-candle buffer with duplicate, ordering and gap handling.

    The buffer retains up to ``warmup_bars`` completed candles.  ``window_bars``
    is the guaranteed minimum used for inference; the extra history is the
    feature warm-up (see the Feature Parity Report).
    """

    def __init__(
        self,
        window_bars: int,
        warmup_bars: int,
        logger: BonzoLogger | None = None,
    ) -> None:
        if warmup_bars < window_bars:
            raise ValueError("warmup_bars must be >= window_bars")
        self._window_bars = int(window_bars)
        self._warmup_bars = int(warmup_bars)
        self._logger = logger
        self._candles: list[Candle] = []
        self._by_time: dict[int, Candle] = {}
        self.gaps: list[tuple[int, int]] = []  # (previous_time, missing_seconds)
        self.duplicates_skipped = 0

    # -- properties ------------------------------------------------------- #
    @property
    def window_bars(self) -> int:
        return self._window_bars

    @property
    def warmup_bars(self) -> int:
        return self._warmup_bars

    @property
    def last_time(self) -> int | None:
        return self._candles[-1].time if self._candles else None

    def __len__(self) -> int:
        return len(self._candles)

    @property
    def ready(self) -> bool:
        return len(self._candles) >= self._window_bars

    def candles(self) -> list[Candle]:
        return list(self._candles)

    def window(self) -> list[Candle]:
        return self._candles[-self._window_bars:]

    # -- ingestion -------------------------------------------------------- #
    def seed(self, candles: Sequence[Candle]) -> list[Candle]:
        """Initialise the window from historical candles (oldest first)."""

        self._candles = []
        self._by_time = {}
        self.gaps = []
        self.duplicates_skipped = 0
        return self._ingest(candles, allow_gap_log=False)

    def update(self, candles: Sequence[Candle]) -> list[Candle]:
        """Append newly completed candles; return only the genuinely new ones."""

        return self._ingest(candles, allow_gap_log=True)

    def _ingest(self, candles: Sequence[Candle], *, allow_gap_log: bool) -> list[Candle]:
        ordered = sorted(candles, key=lambda candle: candle.time)
        added: list[Candle] = []
        for candle in ordered:
            last = self.last_time
            if last is not None:
                if candle.time < last:
                    # Already-known (or stale) candle: never reprocess.
                    continue
                if candle.time == last:
                    known = self._by_time[candle.time]
                    if _same_candle(known, candle):
                        self.duplicates_skipped += 1
                        continue
                    raise DataError(
                        f"conflicting duplicate candle at {candle.time}: "
                        f"stored={known} incoming={candle}"
                    )
                step = candle.time - last
                if step != EXPECTED_STEP_SECONDS:
                    self.gaps.append((last, step))
                    if allow_gap_log and self._logger is not None:
                        self._logger.warning(
                            "timestamp_gap",
                            "timestamp gap detected between completed candles",
                            previous_time=last,
                            next_time=candle.time,
                            missing_seconds=step - EXPECTED_STEP_SECONDS,
                        )
            self._candles.append(candle)
            self._by_time[candle.time] = candle
            added.append(candle)

        if len(self._candles) > self._warmup_bars:
            overflow = len(self._candles) - self._warmup_bars
            for candle in self._candles[:overflow]:
                self._by_time.pop(candle.time, None)
            del self._candles[:overflow]
        return added

    # -- export ----------------------------------------------------------- #
    def frame(self) -> pd.DataFrame:
        """Return the retained candles as an OHLCV frame (oldest first)."""

        if not self._candles:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
        timestamps = pd.to_datetime([c.time for c in self._candles], unit="s", utc=True)
        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "open": [c.open for c in self._candles],
                "high": [c.high for c in self._candles],
                "low": [c.low for c in self._candles],
                "close": [c.close for c in self._candles],
                # tick_volume is the broker tick count; the model's volume
                # features are self-normalised ratios, so the scale is absorbed.
                "volume": [float(c.tick_volume) for c in self._candles],
            }
        )


def _same_candle(left: Candle, right: Candle) -> bool:
    return (
        left.open == right.open
        and left.high == right.high
        and left.low == right.low
        and left.close == right.close
        and left.tick_volume == right.tick_volume
    )
