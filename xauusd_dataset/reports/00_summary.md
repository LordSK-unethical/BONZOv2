# XAUUSD M5 Dataset - Executive Summary

Generated: 2026-12-03 20:55 UTC

## Result

| Item | Value |
|---|---|
| Instrument | XAUUSD spot gold / USD |
| Timeframe | M5 |
| Source | Dukascopy Bank (BID), single provider |
| Rows delivered | **1,700,699** |
| Coverage | **2003-05-05 -> 2026-12-03** (23.6 years) |
| Requested target | 5,000,000 |
| Target achieved | **34.0%** |

5,000,000 M5 rows cannot be obtained from genuine history: it would require
47.6 years of continuous trading (about 66.5 calendar years at 24/5), while
electronic XAUUSD M5 data begins in 2003. Every genuine record available from
the deepest free provider has been acquired. No rows were fabricated,
duplicated, interpolated or forward-filled to close the gap.

## Quality

- OHLC violations: **0**
- Duplicate timestamps: **0**
- Ordering violations: **0**
- Off-grid timestamps: **0**
- Null / non-finite cells: **0**
- Main gaps: **24,263** (weekends 991, holidays 366, session breaks 3,140)
- Flagged jumps / ranges: **7,412 / 410** (flagged, not deleted)
- Independent MT5 cross-check: **0.9999995** correlation over 98,898 bars, median difference $0.245

## Deliverables

| # | Deliverable | Location |
|---|---|---|
| 1 | Source feasibility report | `reports/01_source_feasibility.md` |
| 2 | Acquisition script | `scripts/acquire_dukascopy.py` |
| 3 | Processing pipeline | `scripts/build_dataset.py`, `validate.py` |
| 4 | Raw data | `raw/dukascopy/xauusd_bid_5min/pages/` + manifest |
| 5 | Validated dataset | `processed/xauusd_m5.parquet` / `.csv.gz` / `.sqlite` |
| 6 | Metadata | `metadata/dataset_metadata.json` |
| 7 | Quality report | `validation/quality_report.md`, `reports/02_data_quality.md` |
| 8 | Gaps & suspicious records | `validation/gaps.csv`, `jumps.csv`, `flagged_rows.parquet` |
| 9 | Provenance report | `reports/03_provenance.md` |
| 10 | Reproduction instructions | `reports/04_reproduction.md`, `scripts/run_all.ps1` |
| 11 | Independent verification | `validation/final_verification.json`, `scripts/verify_outputs.py` |

## Storage schema

`timestamp` (UTC ms, candle open), `open`, `high`, `low`, `close`, `volume`
(float64). Volume is Dukascopy provider-native, not exchange real volume.

## Limitations

- Single broker feed; other brokers quote different prices (quantified against MT5).
- Early 2003-2005 sessions are sparse.
- Dukascopy native volume cannot be compared directly with exchange volume.
- Research use only; redistribution is subject to Dukascopy's terms.
