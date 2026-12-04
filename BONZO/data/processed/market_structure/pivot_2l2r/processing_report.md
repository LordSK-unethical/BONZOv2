# Fractal / Pivot (2L/2R) Processing Report

Generated: 2026-12-04T01:21:02.282779+00:00

This report describes an **independent** pivot pipeline. It does not import or
modify the ATR market-structure engine, its artefacts, tests or visualizer.
The source OHLCV dataset was opened read-only and verified before and after the
run. Correct pivot structure does **not** establish profitability.

## 1. Input

| Property | Value |
|---|---|
| Source | `xauusd_dataset\processed\xauusd_m5.parquet` |
| Rows | 1,700,699 |
| Coverage | 2003-05-05T00:00:00+00:00 to 2026-12-03T20:25:00+00:00 |
| Columns | `timestamp, open, high, low, close, volume` |
| SHA-256 before | `9ff187b94fdece1ccd1648618f26c8885a0aa6dbb10c4266dc9ce54e04020f7d` |
| SHA-256 expected | `9ff187b94fdece1ccd1648618f26c8885a0aa6dbb10c4266dc9ce54e04020f7d` |
| Source unchanged | True |

## 2. Algorithm

- **Pivot high**: `high[i] > high[i-k]` for every `k = 1..2` and
  `high[i] > high[i+k]` for every `k = 1..2`.
- **Pivot low**: symmetric with `low` and strict `<`.
- **No equality fallback**: `>=` and `<=` are never used.
- **Confirmation**: candle `i+2` must be complete. A pivot is never
  exposed earlier. Nominal delay is 10 minutes;
  gap-crossing pivots can take longer in wall-clock time.
- **Classification**: each accepted pivot is compared with the previous accepted structural pivot
  of the same type only. Highs become HH/LH/EQH; lows become HL/LL/EQL. The first high and first
  low are unclassified. Equality tolerance is 0.0.
- **Sequence**: raw detections alternate through a deterministic sequencer. Consecutive same-type
  candidates are buffered and only the most extreme is retained when an opposite pivot arrives.
  Ties keep the earliest pivot. Superseded candidates stay in `raw_pivots.parquet` with a reason.
- **Dual-pivot candles**: a candle whose high and low are both strict pivots is retained raw but
  excluded from the structural sequence, because M5 OHLC cannot reveal which extreme formed first.
- **Trend**: `HH+HL => BULLISH`, `LH+LL => BEARISH`, both sides classified otherwise =>
  `TRANSITIONAL`, missing a side => `UNDETERMINED`. Values are published on the confirmation
  candle and carried forward without retroactive changes.
- **Gaps**: no resampling, filling or synthetic candles. Gaps are annotated from
  `xauusd_dataset/validation/gaps.csv`; confirmation remains bar-based.

## 3. Outputs

| File | Rows | Columns | Size (MB) | SHA-256 |
|---|---:|---:|---:|---|
| `pivot_structure.parquet` | 1,700,699 | 27 | 44.305 | `f28a33762f4337b2a27127b8f85ff9f0fa742da019b93a2fbcadccc7fb265f1e` |
| `raw_pivots.parquet` | 459,295 | 24 | 17.241 | `06c3f37f5955655b93e2ba526872a72a3d712b968dd3772e466c7e3790bb52ee` |

`pivot_structure.parquet` contains the original OHLCV columns unchanged plus
pivot type, class, price, extreme/confirm timestamps and indices, structural
sequence, trend, trend transition, publication flags, raw-pivot markers and
data-quality flags.

`raw_pivots.parquet` contains every raw detection, including dual pivots and
superseded same-type candidates. `accepted` and `drop_reason` make the
disposition of every row explicit.

## 4. Counts and distributions

| Metric | Count |
|---|---:|
| Raw pivots | 459,295 |
| Raw highs | 227,222 |
| Raw lows | 232,073 |
| Accepted structural points | 355,566 |
| Accepted highs | 177,783 |
| Accepted lows | 177,783 |
| Dual-pivot events | 8,612 |
| EQH | 496 |
| EQL | 386 |
| EQH + EQL | 882 |
| Trend transitions | 188,115 |

### Accepted class distribution

| Class | Count | Fraction |
|---|---:|---:|
| HH | 85,041 | 23.92% |
| HL | 94,473 | 26.57% |
| LH | 92,245 | 25.94% |
| LL | 82,923 | 23.32% |
| EQH | 496 | 0.14% |
| EQL | 386 | 0.11% |
| UNCLASSIFIED | 2 | 0.00% |

### Raw disposition

| Drop reason | Count | Fraction of raw |
|---|---:|---:|
| (accepted / none) | 355,566 | 77.42% |
| less_extreme_same_type | 86,034 | 18.73% |
| dual_pivot_ambiguous | 17,224 | 3.75% |
| equal_extreme_kept_earlier | 471 | 0.10% |

## 5. Data quality

| Check | Value |
|---|---:|
| Source timestamp gaps | 24,263 |
| Candles after a gap | 24,263 |
| Candles before a gap | 24,263 |
| Invalid OHLC candles | 0 |
| Pivots delayed beyond nominal by a gap | 10,818 |
| Maximum confirmation delay (minutes) | 4585.0 |

### Validation checks

| Check | Result |
|---|---|
| source_ohlcv_preserved_exactly | PASS |
| raw_ids_unique | PASS |
| accepted_count_matches_flag | PASS |
| no_dual_pivot_in_structure | PASS |
| structural_sequence_contiguous | PASS |
| structural_sequence_alternates | PASS |
| accepted_confirmations_monotonic | PASS |
| confirmation_index_rule | PASS |
| confirm_time_matches_candle | PASS |
| pivot_prices_match_source_high_low | PASS |
| every_raw_pivot_has_disposition | PASS |
| drop_reasons_known | PASS |
| publication_on_confirmation_bar_only | PASS |
| publication_count_matches_accepted | PASS |
| timestamps_unique | PASS |

## 6. Performance

Measured on the full 1,700,699-row history.

| Stage | Seconds |
|---|---:|
| Read source Parquet | 0.0834 |
| Raw pivot detection | 0.4667 |
| Structural sequencing | 5.7225 |
| Per-candle publication | 9.729 |
| Validation | 4.3777 |
| Parquet write | 2.0279 |
| Full `process_candles` parity run | 15.8012 |
| Total wall clock | 40.9097 |

| Metric | Value |
|---|---:|
| Throughput | 41,572 candles/s |
| Raw pivots per second | 11,227 |
| Peak RSS | 1664.5 MB |
| Python | 3.15.2 |

### Visualizer query timing

| Operation | Seconds |
|---|---:|
| Open store (timestamps + metadata) | 0.1994 |
| Query 500 candles | 0.1344 |
| Query 2,000 candles | 0.134 |
| Inspect one pivot's source evidence | 0.1293 |

The dashboard queries only the requested window at full M5 resolution; it never
renders all 1,700,699 rows at once.

## 7. Reproduction

```powershell
.\.venv\Scripts\python.exe BONZO/scripts/process_pivot_history.py
```

Expected output directory:

`BONZO\data\processed\market_structure\pivot_2l2r`

## 8. Limitations

- A 2L/2R fractal is a local rule; it is not a complete trading system.
- Confirmation is bar-based. Across weekends and data gaps the wall-clock delay
  can be much larger than the nominal delay.
- A dual high/low candle is ambiguous at M5 resolution and is intentionally
  excluded from the alternating structural sequence.
- Same-type candidates are resolved with the next opposite pivot. The retained
  point is attached to its own confirmation candle for alignment, but the
  selection cannot be final until that opposite pivot confirms.
- Classification is descriptive and does not forecast future prices.
- The pipeline makes no claim about profitability, risk or execution quality.
