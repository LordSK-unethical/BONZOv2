# 04 - Reproducing the Pipeline

Environment setup runs from the repository root (`BONZOv2/`); the pipeline
stages below run from `xauusd_dataset/`.

## Environment

    cd BONZOv2
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

`requirements.txt` pins the runtime used for this build: requests, numpy, pandas
and pyarrow, plus the optional dukascopy-python client used during source
research. MetaTrader5 is optional and only installs on Python 3.13. DuckDB is
**not** required - SQLite uses the standard library.

## Stage 5 - raw acquisition (~1 s, resumable)

    ..\.venv\Scripts\python.exe scripts\acquire_dukascopy.py --workers 6

- Scans 2003-04-01 to now in 120-day slices.
- Stores byte-exact gzip pages under `raw/dukascopy/xauusd_bid_5min/pages/`.
- Appends SHA-256 metadata to `manifest.jsonl`.
- Completed slices are skipped; the live tail is re-fetched from its cursor.
- Raw files are never overwritten.

## Stage 6 - build

    ..\.venv\Scripts\python.exe scripts\build_dataset.py

Outputs `processed/xauusd_m5.parquet`, `xauusd_m5.csv.gz`, `xauusd_m5.sqlite`.

## Stage 6 - validate

    ..\.venv\Scripts\python.exe scripts\validate.py

Writes `validation/*` and `validation/quality_report.md`.

## Independent cross-check (optional)

    py -3.13 scripts\mt5_dump.py
    ..\.venv\Scripts\python.exe scripts\crosscheck_mt5.py

Requires the MT5 terminal logged in (WinProfx-Live).

## Metadata and reports

    ..\.venv\Scripts\python.exe scripts\make_metadata.py
    ..\.venv\Scripts\python.exe scripts\make_reports.py

## Independent verification (required before delivery)

    ..\.venv\Scripts\python.exe scripts\verify_outputs.py

Re-hashes Parquet/CSV/SQLite against `build_summary.json`, re-inflates every raw
page and checks its SHA-256, reconciles row counts across all three stores and
re-tests every analytical invariant. Writes `validation/final_verification.json`;
exits non-zero if any check fails.

## One-shot

    powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1

## Expected result

- Rows: **1,700,699**
- Coverage: **2003-05-05 -> 2026-12-03**
- Raw pages: **295**
- No synthetic, duplicated, interpolated or forward-filled candles.

Note: the live feed grows over time, so a later re-run will append newer
candles and produce different output hashes for the processed files. Raw pages
already archived remain byte-identical.
