# BONZO full-history market-structure processing

Generated: 2026-12-03T22:48:25.139850+00:00  
Source: `xauusd_dataset\processed\xauusd_m5.parquet`  
Coverage: **2003-05-05T00:00:00+00:00** to **2026-12-03T20:25:00+00:00**  
Rows: **1,700,699** (enriched output: **1,700,699**)  
Status: **PASSED**

## 1. Executive summary

The single-pass Numba kernel processed all 1,700,699 M5 candles in **197.2 ms** on its first call (including cached JIT load) and **40.9 ms** warm (median of 5 runs). Warm throughput was **41.63 M rows/s**. The complete measured read -> compute -> enrich -> write -> integrity-check pipeline took **4.984 s** (341.23 k rows/s end-to-end).

All 34/34 gates passed. The source Parquet hash was unchanged, all OHLCV values round-tripped exactly, and full-batch and chunked processing produced identical output hashes. No Random Forest training was started and no algorithm parameter was changed.

## 2. Configuration and environment

| Item | Value |
|---|---|
| Instrument / timeframe | XAUUSD M5, BID |
| ATR | Wilder period 14, NaN before index 13; no filling |
| Reversal | 1.5x ATR, close confirmation |
| Initial leg | up |
| Labels | HH/LH/EQH highs, HL/LL/EQL lows; first high/low unclassified |
| Trend timing | Confirmation bar only (no look-ahead) |
| Engine | single-pass Numba kernel (ATR + swing state + labels + trend) |
| Threads per series | 1 |
| Python | 3.15.2 (tags/v3.15.2:5e58eaa, Oct 25 2026, 17:27:03) [MSC v.1951 64 bit (AMD64)] |
| NumPy / pandas / PyArrow | 2.5.5 / 3.1.2 / 26.0.1 |
| Numba / psutil | 0.68.1 / 7.2.2 |
| Machine | Windows-11-10.0.26100-SP0 |
| Logical / physical CPUs | 16 / 8 |

## 3. Outputs and checksums

| File | Rows | Size | SHA-256 |
|---|---:|---:|---|
| Enriched per-bar Parquet | 1,700,699 | 97.67 MB | `346a2a40e18c1989639e9d85d738cb37437a641c6be54081bc1ec057c9f7cbb8` |
| Confirmed swings Parquet | 188,743 | 13.41 MB | `bc8657a6d1f2e256d0d5b5bb326cf842eceadc3fa3d9d9e87b96c1bd6032c607` |

All output files are in `BONZO/data/processed/market_structure/`. `checksums.sha256` covers every file in that directory. Source SHA-256 remained `9ff187b94fdece1ccd1648618f26c8885a0aa6dbb10c4266dc9ce54e04020f7d`.

## 4. Measured processing performance

| Phase | Time |
|---|---:|
| source sha256 | 33.5 ms |
| parquet read | 86.5 ms |
| prepare arrays | 2.7 ms |
| compute cold | 197.2 ms |
| enrich | 921.6 ms |
| write enriched | 1.718 s |
| write swings | 246.5 ms |
| integrity validation | 1.778 s |
| statistics | 948.4 ms |
| **Main pipeline** (hash + read + compute + enrich + write + integrity) | **4.984 s** |
| Full run incl. before/after tests | 12.504 s |

The full-run figure is measured through both test suites. Writing metadata, the report and the checksum file happens afterwards; the script prints the final total wall time on exit.

| Metric | Value |
|---|---:|
| Cold first call (includes cached JIT load) | 197.2 ms |
| Warm median (5 runs) | 40.9 ms |
| Warm min / max | 40.0 ms / 41.7 ms |
| Cold throughput | 8.62 M rows/s |
| Warm throughput | 41.63 M rows/s |
| End-to-end throughput (main pipeline) | 341.23 k rows/s |
| Compute CPU utilisation (cold) | 95.07% |
| Compute CPU utilisation (warm) | 91.97% |
| Pipeline CPU utilisation | 194.37% |
| RSS after imports | 114.07 MB |
| Sampled peak RSS (through enrichment and writes) | 1,330.03 MB |
| Sampled peak RSS (whole run) | 1,330.03 MB |
| Process peak working set | 1,330.03 MB |
| Source Parquet read | 86.5 ms (473.02 MB/s) |
| Enriched Parquet write | 1.718 s (56.85 MB/s) |
| Enriched output size | 97.67 MB |
| Swings output size | 13.41 MB |
| Total output size | 111.08 MB |

Peak RSS values are direct process measurements. The single-series kernel is serial, so the compute phases consume about one logical core (warm 91.97% of one core in this run). The pipeline figure is process CPU-time divided by wall time across all threads; it can exceed 100% because PyArrow uses multiple cores while writing, not because the kernel is parallel.

Warnings: 0; errors: 0.

## 5. Data integrity and correctness gates

| Gate | Result |
|---|---|
| source hash matches published | PASS |
| source unchanged after processing | PASS |
| row counts match | PASS |
| timestamps match exactly | PASS |
| timestamps strictly increasing | PASS |
| no duplicate timestamps | PASS |
| ohlcv preserved exactly | PASS |
| atr bit identical to reference | PASS |
| atr warmup nan | PASS |
| atr finite after warmup | PASS |
| swing extreme index in range | PASS |
| swing confirm index in range | PASS |
| swing price equals bar extreme | PASS |
| confirmation not before extreme | PASS |
| swing extreme ts matches | PASS |
| swing confirm ts matches | PASS |
| no swing exposed before confirmation | PASS |
| swing types alternate | PASS |
| confirmed count monotonic | PASS |
| trend changes only on confirmation | PASS |
| transition only on confirmation | PASS |
| trend codes valid | PASS |
| swing codes valid | PASS |
| classification codes valid | PASS |
| enriched trend matches codes | PASS |
| enriched swing class matches codes | PASS |
| enriched swing type matches codes | PASS |
| enriched leg direction matches | PASS |
| enriched atr matches | PASS |
| enriched confirmed count matches | PASS |
| deterministic batch sha256 | PASS |
| chunked outputs identical | PASS |
| tests before passed | PASS |
| tests after passed | PASS |

- Source rows: **1,700,699**; enriched rows: **1,700,699**; swing rows: **188,743**.
- Timestamps match exactly, are strictly increasing and unique: **True** / **True**.
- OHLCV columns preserved exactly: **True**.
- ATR bit-identical to the pure sequential reference: **True** (max abs diff 0.0, NaN mismatches 0).
- Confirmed swings: **188,743** (94,372 highs, 94,371 lows).
- Chunk size 50,000: **IDENTICAL** (35 chunks, 77.1 ms, ATR max abs diff 0.0).
- Chunk size 5,000: **IDENTICAL** (341 chunks, 63.1 ms, ATR max abs diff 0.0).
- Batch determinism (cold vs 5 warm hashes): **True**.

### Test suite

- Before processing: **PASS** (2.39 s).
- After processing: **PASS** (2.37 s).
- Before output: `53 passed in 1.67s`
- After output: `53 passed in 1.66s`

## 6. Structural statistics

### 6.1 Swing classifications

| Classification | Count | Share of confirmed swings |
|---|---:|---:|
| HH | 45,213 | 23.95% |
| HL | 49,384 | 26.16% |
| LH | 48,990 | 25.96% |
| LL | 44,810 | 23.74% |
| EQH | 168 | 0.09% |
| EQL | 176 | 0.09% |
| Unclassified (first high/low) | 2 | 0.00% |
| **Total** | **188,743** | **100.00%** |

### 6.2 Trend distribution

| Trend | Bars | Share |
|---|---:|---:|
| BULLISH | 549,232 | 32.29% |
| BEARISH | 533,192 | 31.35% |
| TRANSITIONAL | 618,086 | 36.34% |
| UNDETERMINED | 189 | 0.01% |
| **Total** | **1,700,699** | **100.00%** |

Trend changes: **95,405**; contiguous trend runs: **95,406**; median run length **12.0 bars**.

### 6.3 Swing confirmation delays

| Measure | Bars | Minutes |
|---|---:|---:|
| Minimum | 0.00 | 0.00 |
| 25th percentile | 1.00 | 5.00 |
| Median | 2.00 | 10.00 |
| 75th percentile | 4.00 | 20.00 |
| 90th percentile | 7.00 | 35.00 |
| 95th percentile | 9.00 | 50.00 |
| 99th percentile | 17.00 | 110.00 |
| Maximum | 176.00 | 4600.00 |
| Mean | 3.23 | 25.11 |

Delay is measured from the price-extreme bar to the confirmation bar. Minutes can exceed bars x 5 when a market gap lies between them.

Longest five confirmation delays (ranked by bar count):

| Swing | Class | Extreme (UTC) | Confirmation (UTC) | Bars | Minutes |
|---|---|---|---|---:|---:|
| HIGH | LH | 2005-07-04T08:35:00+00:00 | 2005-07-04T23:40:00+00:00 | 176 | 905.00 |
| HIGH | HH | 2006-01-16T15:05:00+00:00 | 2006-01-16T23:55:00+00:00 | 100 | 530.00 |
| HIGH | LH | 2005-02-25T03:15:00+00:00 | 2005-02-25T10:35:00+00:00 | 86 | 440.00 |
| HIGH | HH | 2005-06-01T01:30:00+00:00 | 2005-06-01T08:30:00+00:00 | 84 | 420.00 |
| LOW | LL | 2005-12-26T12:15:00+00:00 | 2005-12-26T19:40:00+00:00 | 82 | 445.00 |

Longest five confirmation delays (ranked by elapsed minutes):

| Swing | Class | Extreme (UTC) | Confirmation (UTC) | Bars | Minutes |
|---|---|---|---|---:|---:|
| LOW | HL | 2020-12-24T18:20:00+00:00 | 2020-12-27T23:00:00+00:00 | 5 | 4600.00 |
| LOW | HL | 2018-03-29T20:35:00+00:00 | 2018-04-01T22:00:00+00:00 | 5 | 4405.00 |
| LOW | LL | 2017-12-29T21:40:00+00:00 | 2018-01-01T23:00:00+00:00 | 4 | 4400.00 |
| LOW | HL | 2023-12-29T21:45:00+00:00 | 2024-01-01T23:00:00+00:00 | 3 | 4395.00 |
| LOW | HL | 2020-12-31T21:50:00+00:00 | 2021-01-03T23:00:00+00:00 | 2 | 4390.00 |

### 6.4 Swing frequency by UTC session

| Session | Bars | Confirmed swings | Share | Swings / 1,000 bars |
|---|---:|---:|---:|---:|
| Asia (00-07 UTC) | 582,796 | 66,179 | 35.06% | 113.55 |
| London (08-12 UTC) | 364,813 | 43,388 | 22.99% | 118.93 |
| London/NY overlap (13-15 UTC) | 218,974 | 27,436 | 14.54% | 125.29 |
| New York (16-20 UTC) | 363,308 | 32,671 | 17.31% | 89.93 |
| Late (21-23 UTC) | 170,808 | 19,069 | 10.10% | 111.64 |

Sessions are fixed UTC clock buckets for description only; exchange DST rules are not modelled and no algorithm behaviour depends on them.

### 6.5 ATR distribution

| Measure | ATR (USD) | ATR / close (%) |
|---|---:|---:|
| Minimum | 0.0282 | 0.0018 |
| 1st percentile | 0.2537 | 0.0206 |
| 5th percentile | 0.3995 | 0.0296 |
| 25th percentile | 0.6805 | 0.0502 |
| Median | 0.9288 | 0.0766 |
| 75th percentile | 1.3807 | 0.1327 |
| 95th percentile | 3.6888 | 0.2184 |
| 99th percentile | 7.2871 | 0.2816 |
| Maximum | 62.3891 | 1.2681 |
| Mean | 1.3237 | 0.0978 |
| Standard deviation | 1.5020 | 0.0646 |

Valid ATR bars: **1,700,686**; warm-up NaNs: **13**. ATR at confirmation median: **0.9642 USD**.

### 6.6 Gaps and abnormal observations around structural events

| Metric | Value |
|---|---:|
| Gaps (timestamp diff > 5 min) | 24,263 |
| Gaps in validation file | 24,263 |
| Flagged rows (jump/range) | 7,467 |
| Abnormal-range rows | 410 |
| Zero-range candles | 628 |
| Base rate: bar near a gap (+/-5) | 6.97% |
| Base rate: flagged row | 0.44% |
| Base rate: abnormal range | 0.02% |
| Base rate: zero range | 0.04% |

| Structural event | Swings | Share |
|---|---:|---:|
| Gap within +/-5 bars of extreme | 9,697 | 5.14% |
| Gap within +/-5 bars of confirmation | 9,864 | 5.23% |
| Extreme bar is first bar after a gap | 2,335 | 1.24% |
| Confirmation bar is first bar after a gap | 2,657 | 1.41% |
| Extreme bar flagged (jump/range) | 1,826 | 0.97% |
| Confirmation bar flagged (jump/range) | 2,682 | 1.42% |
| Extreme bar abnormal range | 256 | 0.14% |
| Confirmation bar abnormal range | 191 | 0.10% |
| Extreme bar zero range | 36 | 0.02% |
| Confirmation bar zero range | 48 | 0.03% |
| Any flag/abnormal at extreme or confirmation | 3,828 | 2.03% |

Gap classes:

| Class | Count |
|---|---:|
| intraday_thin | 18,324 |
| daily_session_break | 3,140 |
| unexpected_gap | 1,442 |
| weekend | 991 |
| holiday_or_suspension | 366 |

Longest gaps:

| From | To | Minutes | Class |
|---|---|---:|---|
| 2015-12-24 18:30:00+00:00 | 2015-12-27 23:00:00+00:00 | 4590.0 | weekend |
| 2020-12-24 18:40:00+00:00 | 2020-12-27 23:00:00+00:00 | 4580.0 | weekend |
| 2013-03-28 20:55:00+00:00 | 2013-03-31 22:00:00+00:00 | 4385.0 | weekend |
| 2015-12-31 21:55:00+00:00 | 2016-01-03 23:00:00+00:00 | 4385.0 | weekend |
| 2016-03-24 20:55:00+00:00 | 2016-03-27 22:00:00+00:00 | 4385.0 | weekend |

Observations (descriptive only; the algorithm was not changed):

- Gap boundaries within +/-5 bars cover 6.97% of all bars; the same window covers 5.14% of swing extremes and 5.23% of confirmation bars.
- Flagged rows are 0.44% of all bars, 0.97% of swing extremes and 1.42% of confirmation bars.
- 2657 confirmations occur on the first bar after a gap; 2335 extremes do. These are descriptive co-occurrences, not causal claims.

## 7. Integrity notes and limitations

- The source Parquet file is opened read-only and its SHA-256 is unchanged.
- No candles were added, removed, filled, interpolated or reordered.
- The enriched file keeps every source row and all original OHLCV columns exactly.
- Structural fields are published on confirmation bars; extreme timestamps remain separate.
- The serial kernel uses one core by design; parallel processes only help independent series.
- Session buckets and gap/abnormal comparisons are descriptive, not causal.
- No Random Forest training, MT5 connection, trade execution or parameter change was performed.

## 8. Reproduction

```powershell
.\.venv\Scripts\python.exe BONZO\scripts\process_full_history.py
```

The script verifies the source hash, runs the complete test suite before and after, writes the outputs, and fails if any integrity gate is false.
