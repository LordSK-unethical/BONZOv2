# XAUUSD M5 Historical Dataset (Dukascopy BID)

Genuine 5-minute OHLCV history for XAUUSD (spot gold vs USD), acquired from the
Dukascopy Bank public chart feed, validated and stored as Parquet, CSV and SQLite.

## At a glance

| Item | Value |
|---|---|
| Rows | **1,700,699** |
| Coverage | **2003-05-05 -> 2026-12-03 20:25 UTC** |
| Timeframe | M5 |
| Price side | BID |
| Source | Dukascopy Bank SA (single provider) |
| Volume | Dukascopy provider-native (not exchange real volume) |
| Requested target | 5,000,000 |
| Delivered | 34% of target - the complete genuine history available |

**Why not 5,000,000?** 5M M5 candles = 47.6 years of continuous 24/7 trading
(~66.5 calendar years at 24/5). Electronic XAUUSD 5-minute history only starts
in 2003, so ~1.7M is the physical maximum. No synthetic, duplicated,
interpolated or forward-filled rows were added.

## Layout

```
xauusd_dataset/
  raw/dukascopy/xauusd_bid_5min/
    pages/YYYY/<cursor_ms>.jsonp.gz   # immutable raw API responses
    manifest.jsonl                    # SHA-256, cursor, row counts per page
    acquisition_run.json
  raw/mt5/                            # independent cross-check snapshot
  processed/
    xauusd_m5.parquet                 # primary analytical dataset
    xauusd_m5.csv.gz                  # interoperability
    xauusd_m5.sqlite                  # SQL querying (stdlib sqlite3)
    build_summary.json
  validation/                         # checks, gaps, jumps, flags, quality report
  metadata/dataset_metadata.json
  reports/                            # feasibility, quality, provenance, reproduce
  scripts/                            # acquisition + pipeline + reports
```

## Schema

| Column | Type | Notes |
|---|---|---|
| timestamp | timestamp[ms, UTC] | candle open, 5-minute grid |
| open | float64 | BID |
| high | float64 | BID |
| low | float64 | BID |
| close | float64 | BID |
| volume | float64 | Dukascopy native volume units |

## Quick start

```powershell
cd BONZOv2
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "
import pandas as pd
df = pd.read_parquet('xauusd_dataset/processed/xauusd_m5.parquet')
print(df.shape, df.timestamp.min(), df.timestamp.max())
print(df.tail())
"
```

SQL:

```sql
SELECT * FROM candles WHERE timestamp >= '2024-01-01' ORDER BY ts_ms LIMIT 20;
```

## Reproduce

```powershell
cd BONZOv2
powershell -ExecutionPolicy Bypass -File xauusd_dataset\scripts\run_all.ps1
```

See `xauusd_dataset/reports/04_reproduction.md` for stage-by-stage commands and expected outputs.

> The SQLite file is stored with **Git LFS** because it exceeds GitHub's 100 MB
> per-file limit. Run `git lfs install && git lfs pull` after cloning to get it.

## Validation summary

- 0 OHLC violations, 0 duplicate timestamps, 0 ordering violations, 0 off-grid timestamps.
- 24,263 market gaps classified; weekends/holidays/session breaks preserved.
- 7,412 price jumps and 410 abnormal ranges flagged (not deleted).
- Independent MT5 (WinProfx) cross-check: 98,898 overlapping bars,
  correlation 0.9999995, median difference $0.25 (0.6 bps).
- `validation/final_verification.json`: all hashes and invariants passed.

## Limitations

- Single broker feed; other brokers quote different XAUUSD prices and volumes.
- 2003-2005 sessions are sparse (early electronic market).
- Dukascopy volume is provider-native, not exchange real volume.
- Research use only; redistribution is subject to Dukascopy's terms.
