"""Dump the MetaTrader 5 (WinProfx-Live) XAUUSD M5 history for cross-validation.

Run with Python 3.13 (MetaTrader5 wheels are unavailable for 3.15):

    py -3.13 scripts/mt5_dump.py

This does not feed the primary dataset - it is an independent second broker
source used only to measure price differences and prove the Dukascopy series is
not synthetic.
"""

from __future__ import annotations

import csv
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt5

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "raw" / "mt5"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    if not mt5.initialize():
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()}")

    symbol = "XAUUSD"
    if not mt5.symbol_select(symbol, True):
        raise SystemExit(f"symbol_select failed: {mt5.last_error()}")

    info = mt5.symbol_info(symbol)
    account = mt5.account_info()
    terminal = mt5.terminal_info()

    rows: dict[int, tuple] = {}
    for pos in range(0, 200_000, 10_000):
        chunk = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, pos, 10_000)
        if chunk is None or len(chunk) == 0:
            break
        for r in chunk:
            rows[int(r["time"])] = (
                int(r["time"]),
                float(r["open"]),
                float(r["high"]),
                float(r["low"]),
                float(r["close"]),
                int(r["tick_volume"]),
                int(r["spread"]),
                float(r["real_volume"]),
            )
        if len(chunk) < 10_000:
            break

    if not rows:
        raise SystemExit("no M5 bars returned by the terminal")

    ordered = [rows[k] for k in sorted(rows)]
    csv_path = OUT / "xauusd_m5_winprofx.csv.gz"
    with gzip.open(csv_path, "wt", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["server_time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]
        )
        for r in ordered:
            writer.writerow(
                [
                    datetime.fromtimestamp(r[0], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    r[1], r[2], r[3], r[4], r[5], r[6], r[7],
                ]
            )

    meta = {
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "timeframe": "M5",
        "bars": len(ordered),
        "first_server_time": datetime.fromtimestamp(ordered[0][0], tz=timezone.utc).isoformat(),
        "last_server_time": datetime.fromtimestamp(ordered[-1][0], tz=timezone.utc).isoformat(),
        "note": (
            "MT5 bar times are broker server time (offset resolved during "
            "cross-validation). tick_volume is the broker tick count; "
            "real_volume is broker real volume (0 for this CFD feed)."
        ),
        "symbol_info": {
            k: getattr(info, k)
            for k in (
                "name", "description", "path", "digits", "point", "spread",
                "trade_contract_size", "currency_base", "currency_profit", "trade_mode",
            )
        },
        "account": {
            k: getattr(account, k) for k in ("login", "server", "currency", "leverage")
        },
        "terminal": {
            k: getattr(terminal, k) for k in ("company", "name", "build", "maxbars", "connected")
        },
    }
    (OUT / "mt5_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    mt5.shutdown()
    print(json.dumps(meta, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
