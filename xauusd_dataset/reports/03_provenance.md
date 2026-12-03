# 03 - Source Provenance & Reproducibility

Generated: 2026-12-03 20:55 UTC

## Source

| Field | Value |
|---|---|
| Provider | Dukascopy Bank SA |
| Endpoint | `https://freeserv.dukascopy.com/2.0/index.php` |
| API | `path=chart/json3` |
| Instrument | `XAU/USD` |
| Price side | `BID` |
| Interval | `5MIN` |
| Timestamp base | UTC milliseconds (candle open) |
| Pagination | forward `last_update`, 6,000-candle pages |
| Retrieval | 2026-12-03T20:33:23.495010+00:00 |
| Licence | Dukascopy free chart data - personal/research use; redistribution restricted |

## Raw layer (immutable)

- Pages: **295** gzip-compressed JSONP responses (29.0 MB)
- Manifest: `raw/dukascopy/xauusd_bid_5min/manifest.jsonl`
- Manifest SHA-256: `c4ea56e0507f6c023d44485cc4fa1e36115863970779958fb3d9c92d22d487c4`
- Every manifest record stores the URL cursor, HTTP body SHA-256, gzip SHA-256, byte size, row count, first/last timestamp and fetch time.
- Files are write-once; a re-run verifies existing bytes instead of overwriting them.

### Pages per year

| year | pages |
| --- | --- |
| 2003 | 5 |
| 2004 | 9 |
| 2005 | 11 |
| 2006 | 12 |
| 2007 | 12 |
| 2008 | 16 |
| 2009 | 15 |
| 2010 | 15 |
| 2011 | 15 |
| 2012 | 14 |
| 2013 | 12 |
| 2014 | 13 |
| 2015 | 12 |
| 2016 | 12 |
| 2017 | 12 |
| 2018 | 12 |
| 2019 | 12 |
| 2020 | 13 |
| 2021 | 12 |
| 2022 | 12 |
| 2023 | 12 |
| 2024 | 12 |
| 2025 | 13 |
| 2026 | 12 |

## Transformations applied

| Step | Effect |
|---|---|
| Page parsing | 1,863,899 raw records read |
| Duplicate removal | 163,200 byte-identical records from overlapping pages removed |
| Duplicate conflicts | 0 |
| Partial candles | 0 dropped (none open at build time) |
| Sorting | ascending by timestamp, strict |
| Final rows | 1,700,699 |

No interpolation, forward-fill, resampling, rounding or synthetic rows are applied. Prices are stored exactly as published (float64).

## Output hashes

| File | SHA-256 |
|---|---|
| `processed/xauusd_m5.parquet` | `9ff187b94fdece1ccd1648618f26c8885a0aa6dbb10c4266dc9ce54e04020f7d` |
| `processed/xauusd_m5.csv.gz` | `24c99fd21359483423174cee230293e9578e2ce7eea466c5226ae2f3aa33e792` |
| `processed/xauusd_m5.sqlite` | `55d983ab45cea93d2779789fb05b8507243312aceea2aa67c21acefb96fb94b4` |

## Independent cross-check (not merged)

| Metric | Value |
|---|---|
| Second source | WinProfx-Live / MetaTrader 5 |
| Server-time offset (per-day detection) | UTC+3 (2025-07-09 -> 2026-10-30) / UTC+2 (2026-11-02 -> 2026-12-03) |
| Overlapping bars | 98,898 |
| Close correlation | 0.9999995 |
| Median price difference | $0.245 (0.60 bps) |
| 95th percentile absolute difference | $0.50 (1.16 bps) |
| Largest absolute difference | $43.61 (88.9 bps), isolated fast-market print |

Broker feeds are not identical; the difference distribution is expected and is the reason the two sources are never mixed. Offset schedule: `validation/mt5_offset_schedule.csv`; monthly detail: `validation/mt5_crosscheck_monthly.csv`.

## Known source characteristics

- Saturday candles present: **3,648** (2005 and 2007-2011); preserved as source-specific weekend sessions.
- Early-era sessions (2003-2005) are short and sparse.
- Dukascopy daily maintenance break is preserved as a gap.
