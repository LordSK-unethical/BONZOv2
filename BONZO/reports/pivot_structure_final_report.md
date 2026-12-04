# Fractal / Pivot (2L/2R) — final implementation report

**Instrument:** XAUUSD  
**Timeframe:** M5  
**Dataset:** `xauusd_dataset/processed/xauusd_m5.parquet`  
**Pipeline:** `pivot_2l2r`  
**Status:** complete; all validation checks passed

This is an independent pivot market-structure baseline. It does not replace,
import, modify or overwrite the existing ATR market-structure implementation,
artefacts, tests or visualizer. No model was trained, no MT5 connection was
opened and no trade was executed.

> Correct pivot structure does **not** establish profitability, predictive power
> or a trading edge. The tests and charts prove faithful implementation and
> representation, not future returns.

## 1. Files created

### Pivot engine

| File | Purpose |
| --- | --- |
| `BONZO/src/bonzo/pivot_structure/__init__.py` | Public exports and constants |
| `BONZO/src/bonzo/pivot_structure/config.py` | `PivotConfig` (left/right, strict flag, equality tolerance) |
| `BONZO/src/bonzo/pivot_structure/detector.py` | Vectorised batch detector and causal streaming detector |
| `BONZO/src/bonzo/pivot_structure/classification.py` | Structural sequencer, HH/HL/LH/LL/EQH/EQL classification, trend, per-candle publication |
| `BONZO/src/bonzo/pivot_structure/processing.py` | Batch/incremental processor, parity helpers, frame comparison |

### Visualizer

| File | Purpose |
| --- | --- |
| `BONZO/src/bonzo/pivot_visualization/__init__.py` | Public exports |
| `BONZO/src/bonzo/pivot_visualization/data.py` | Read-only PyArrow query layer and validation-evidence lookup |
| `BONZO/src/bonzo/pivot_visualization/figures.py` | Plotly candles, pivots, labels, zigzag, confirmations, trend bands, quality overlays |
| `BONZO/src/bonzo/pivot_visualization/app.py` | Dash dashboard, controls and pivot-validation panel |
| `BONZO/tools/pivot_structure_visualizer.py` | CLI entry point (serve or export standalone HTML) |
| `BONZO/reports/pivot_visualization_guide.md` | Operator guide |
| `BONZO/reports/pivot_visualization_examples/` | Three offline HTML examples + `manifest.json` |

### Processing, tests and outputs

| File | Purpose |
| --- | --- |
| `BONZO/scripts/process_pivot_history.py` | Full-history processing, validation and report generation |
| `BONZO/tests/test_pivot_structure.py` | 32 algorithm and edge-case tests |
| `BONZO/tests/test_pivot_visualization.py` | 29 visualizer, marker, timing, evidence and callback tests |
| `BONZO/data/processed/market_structure/pivot_2l2r/pivot_structure.parquet` | Per-candle structural output |
| `BONZO/data/processed/market_structure/pivot_2l2r/raw_pivots.parquet` | Every raw pivot and its disposition |
| `BONZO/data/processed/market_structure/pivot_2l2r/algorithm_config.json` | Exact configuration |
| `BONZO/data/processed/market_structure/pivot_2l2r/metadata.json` | Source hash, schema, counts, notes |
| `BONZO/data/processed/market_structure/pivot_2l2r/statistics.json` | Distributions, quality, performance, query timing |
| `BONZO/data/processed/market_structure/pivot_2l2r/checksums.sha256` | Artefact hashes |
| `BONZO/data/processed/market_structure/pivot_2l2r/processing_report.md` | Generated processing report |

**No existing ATR file was modified.**

## 2. Algorithm

### 2.1 Raw detection

With default `left = 2`, `right = 2` and strict comparisons:

- **Pivot high at `i`:** `high[i] > high[i-2]`, `high[i] > high[i-1]`,
  `high[i] > high[i+1]`, `high[i] > high[i+2]`.
- **Pivot low at `i`:** the symmetric rule with `low` and `<`.
- Equality never produces a pivot. `>=` / `<=` are not used as a silent
  fallback.
- Bars at the dataset boundary (fewer than `left` or `right` neighbours) cannot
  be pivots.
- A candle can be both a strict high and a strict low. Such a **dual pivot** is
  kept in `raw_pivots.parquet`, flagged, and excluded from the alternating
  structural sequence because M5 OHLC cannot reveal which extreme happened
  first inside the candle.
- Detection is vectorised with NumPy; a separate causal streaming detector adds
  bars one at a time and emits only when the right-side window is complete.

### 2.2 Confirmation and causality

- A pivot at bar `i` becomes available only after candle `i + right` is fully
  completed. With the default `right = 2`, the confirmation candle is `i + 2`
  and the nominal delay is 10 minutes.
- The output stores `swing_extreme_time` and `swing_confirm_time` separately.
  Nothing is published on the extreme bar.
- `confirmation_delay_bars` is always exactly 2. Wall-clock delay can exceed
  10 minutes across a timestamp gap; this is recorded rather than hidden.
- The visualizer applies the same rule: a pivot is included only when its
  `confirm_time` lies inside the viewed window.

### 2.3 Structural sequence

- Confirmed pivots are fed through a deterministic sequencer that alternates
  HIGH → LOW → HIGH → LOW.
- Consecutive same-type candidates are buffered. When an opposite pivot
  eventually confirms, only the **most extreme** candidate of the run is kept
  (highest high / lowest low).
- Exact extreme ties keep the earlier pivot. The loser remains in
  `raw_pivots.parquet` with `equal_extreme_kept_earlier`.
- Superseded same-type candidates remain raw with `less_extreme_same_type`.
- Dual pivots remain raw with `dual_pivot_ambiguous`.
- Sequence numbers are 1-based and contiguous over accepted points. Every raw
  pivot has exactly one explicit disposition: accepted or a drop reason.

### 2.4 Classification and trend

- A confirmed HIGH is compared only with the previous accepted structural HIGH:
  `HH`, `LH` or `EQH`.
- A confirmed LOW is compared only with the previous accepted structural LOW:
  `HL`, `LL` or `EQL`.
- The first high and first low are unclassified.
- Equality uses the configured tolerance, default `0.0` price units. The
  tolerance is recorded in `algorithm_config.json` and `metadata.json`.
- Trend is `UNDETERMINED` until both sides have classes; `BULLISH` for HH + HL;
  `BEARISH` for LH + LL; otherwise `TRANSITIONAL`.
- Trend and class values are published on the confirmation candle and carried
  forward without retroactive changes.

### 2.5 Robustness

- Invalid OHLC and missing values suppress pivots in the affected window.
- Timestamp gaps are annotated from `gaps.csv`; nothing is resampled, filled or
  synthesised.
- Incremental processing rejects out-of-order bars and conflicting duplicate
  timestamps, ignores identical duplicates, and never re-emits a pivot.
- Batch and incremental paths are checked for parity.

## 3. Dataset and timing

| Property | Value |
| --- | ---: |
| Source rows | 1,700,699 |
| First timestamp | `2003-05-05 00:00` UTC |
| Last timestamp | `2026-12-03 20:25` UTC |
| Columns | `timestamp, open, high, low, close, volume` |
| Source SHA-256 | `9ff187b94fdece1ccd1648618f26c8885a0aa6dbb10c4266dc9ce54e04020f7d` |
| Invalid OHLC candles | 0 |

Confirmation timing:

| Metric | Value |
| --- | ---: |
| Right-side bars | 2 |
| Nominal delay | 10 minutes |
| Delay bars | exactly 2 for all 459,295 raw pivots |
| Delay minutes: min / median / mean | 10.0 / 10.0 / 14.14 |
| Delay minutes: p99 / p99.9 / max | 20.0 / 2,657.06 / 4,585.0 |
| Pivots delayed beyond nominal by a gap | 10,818 |

The 4,585-minute maximum is caused by a market/data gap; it is **not** a
confirmation-rule violation.

## 4. Pivot statistics

| Metric | Count |
| --- | ---: |
| Raw pivots | 459,295 |
| Raw highs | 227,222 |
| Raw lows | 232,073 |
| Accepted structural points | 355,566 |
| Accepted highs | 177,783 |
| Accepted lows | 177,783 |
| Dual-pivot events | 8,612 |
| Dual-pivot raw rows | 17,224 |
| EQH | 496 |
| EQL | 386 |
| EQH + EQL | 882 |
| Trend-transition events | 188,115 |

### Accepted class distribution

| Class | Count | Fraction |
| --- | ---: | ---: |
| HH | 85,041 | 23.92% |
| HL | 94,473 | 26.57% |
| LH | 92,245 | 25.94% |
| LL | 82,923 | 23.32% |
| EQH | 496 | 0.14% |
| EQL | 386 | 0.11% |
| UNCLASSIFIED | 2 | 0.0006% |
| **Total** | **355,566** | **100%** |

### Raw disposition

| Disposition | Count | Fraction of raw |
| --- | ---: | ---: |
| Accepted / none | 355,566 | 77.42% |
| `less_extreme_same_type` | 86,034 | 18.73% |
| `dual_pivot_ambiguous` | 17,224 | 3.75% |
| `equal_extreme_kept_earlier` | 471 | 0.10% |

## 5. Data quality

| Check | Value |
| --- | ---: |
| Source timestamp gaps | 24,263 |
| Candles before a gap | 24,263 |
| Candles after a gap | 24,263 |
| Candles touching a gap | 39,174 |
| Invalid OHLC candles | 0 |
| Validation checks passed | 15 / 15 |

Validation checks cover source OHLCV preservation, unique raw IDs, accepted flag
consistency, no dual pivot in the structure, contiguous and alternating
sequence, monotonic confirmations, exact `i + 2` rule, confirmation-candle
matching, source high/low matching, complete raw dispositions, known drop
reasons, publication only on confirmation bars, publication count parity and
unique timestamps.

## 6. Performance

Full-history run on this workspace:

| Stage | Seconds |
| --- | ---: |
| Read source Parquet | 0.0834 |
| Raw pivot detection | 0.4667 |
| Structural sequencing + classification | 5.7225 |
| Per-candle publication | 9.7290 |
| Validation | 4.3777 |
| Parquet write | 2.0279 |
| Full `process_candles` parity run | 15.8012 |
| **Total wall clock** | **40.9097** |

| Metric | Value |
| --- | ---: |
| Throughput | 41,572 candles/s |
| Raw pivots/s | 11,227 |
| Peak RSS | 1,664.5 MB |
| Python | 3.15.2 |
| Platform | Windows 11 |

Visualizer query timing:

| Operation | Seconds |
| --- | ---: |
| Open store | 0.1994 |
| Query last 500 candles | 0.1344 |
| Query last 2,000 candles | 0.1340 |
| Inspect one pivot's evidence | 0.1293 |
| Hard window limit | 10,000 bars |

The dashboard never renders the full 1.7M-row history. It queries the selected
window at full M5 resolution from Parquet.

## 7. Outputs and checksums

| File | Rows | Size | SHA-256 |
| --- | ---: | ---: | --- |
| `pivot_structure.parquet` | 1,700,699 | 44.305 MB | `f28a33762f4337b2a27127b8f85ff9f0fa742da019b93a2fbcadccc7fb265f1e` |
| `raw_pivots.parquet` | 459,295 | 17.241 MB | `06c3f37f5955655b93e2ba526872a72a3d712b968dd3772e466c7e3790bb52ee` |
| `algorithm_config.json` | — | 0.004 MB | `744ce8fbb4f8de5abefa96af5dcc13da361951c49494ae62ba404819bbb50080` |
| `metadata.json` | — | 0.009 MB | `a1ace56e1444fd5d975523b68bc28c6eaaa8b821d55e26f82f110b4a6f9c4b2d` |
| `statistics.json` | — | 0.008 MB | `c5588d409cce6ae3a83ef394f935bae395f26a8670aea4ebde1129f98d448ff3` |
| `processing_report.md` | — | 0.007 MB | `29b1643ad819b02da25b6d126a8472eac9285c5043176406083f0fc4aa47f8e6` |

`pivot_structure.parquet` preserves the original OHLCV columns exactly and adds:
pivot type, classification, swing price, extreme/confirm timestamps and indices,
bars to confirmation, structural sequence, trend, trend transition, publication
flags, confirmed structural count, raw pivot count and markers, dual-pivot and
invalid-OHLC flags, gap-before/after flags and gap duration.

`raw_pivots.parquet` preserves every detection, including superseded same-type
candidates and both rows of each dual-pivot event, with `accepted` and
`drop_reason`.

Verify the checksums from the repository root:

```powershell
Get-Content BONZO\data\processed\market_structure\pivot_2l2r\checksums.sha256
```

## 8. Source integrity

The source is never written. It was hashed before and after the run:

| File | SHA-256 | Status |
| --- | --- | --- |
| `xauusd_dataset/processed/xauusd_m5.parquet` | `9ff187b94fdece1ccd1648618f26c8885a0aa6dbb10c4266dc9ce54e04020f7d` | unchanged |
| ATR enriched `xauusd_m5_market_structure.parquet` | `346a2a40e18c1989639e9d85d738cb37437a641c6be54081bc1ec057c9f7cbb8` | unchanged |
| ATR `swings.parquet` | `bc8657a6d1f2e256d0d5b5bb326cf842eceadc3fa3d9d9e87b96c1bd6032c607` | unchanged |

The ATR artefacts and tests remain intact.

## 9. Tests

Run the full suite:

```powershell
.\.venv\Scripts\python.exe -m pytest BONZO\tests -q
```

Current result:

```text
143 passed, 7 warnings in 41 s
```

The seven warnings are the pre-existing upstream `dash_table` deprecation
warnings. They are unrelated to the pivot pipeline.

Pivot-specific commands:

```powershell
.\.venv\Scripts\python.exe -m pytest BONZO\tests\test_pivot_structure.py -q
.\.venv\Scripts\python.exe -m pytest BONZO\tests\test_pivot_visualization.py -q
```

Coverage includes:

- strict high/low detection, equality rejection, configurable widths, dataset
  boundaries and short frames;
- exact two-right-bar confirmation, no publication before confirmation, gaps
  extending wall-clock delay;
- alternating structure, most-extreme retention, exact-tie retention, HH/HL and
  LH/LL labels, EQ tolerance, same-type-only classification;
- dual pivots, outside bars, invalid OHLC, NaN windows, timestamp gaps;
- incremental/batch parity, duplicate updates, out-of-order rejection,
  deterministic repeated processing and exact source preservation;
- every raw pivot having a disposition and publication on confirmation bars
  only;
- visualizer source fidelity, marker prices, confirmation closes, no-lookahead
  visibility, structural ordering, labels, hover fields, quality overlays, gap
  overlays, validation evidence, toggles, read-only hashes, app layout and
  callbacks.

## 10. Launch instructions

Serve the dashboard (default last 500 candles, port 8060):

```powershell
.\.venv\Scripts\python.exe BONZO\tools\pivot_structure_visualizer.py
```

Open an explicit UTC range:

```powershell
.\.venv\Scripts\python.exe BONZO\tools\pivot_structure_visualizer.py `
    --start "2024-10-08 08:00" --end "2024-10-10 20:00"
```

Export a standalone offline HTML chart:

```powershell
.\.venv\Scripts\python.exe BONZO\tools\pivot_structure_visualizer.py `
    --export BONZO/reports/pivot_visualization_examples/my_chart.html --last 500
```

Regenerate all artefacts:

```powershell
.\.venv\Scripts\python.exe BONZO\scripts\process_pivot_history.py
```

Open the checked-in examples directly in a browser:

- `BONZO/reports/pivot_visualization_examples/pivot_last_500.html`
- `BONZO/reports/pivot_visualization_examples/pivot_range_2024-10-08_to_2024-10-10.html`
- `BONZO/reports/pivot_visualization_examples/pivot_last_2000.html`

For controls, marker semantics, validation mode and the full test description,
see `BONZO/reports/pivot_visualization_guide.md`.

## 11. Limitations

- A 2L/2R fractal is a local geometric rule, not a complete trading strategy.
- Strict comparisons intentionally reject equal highs/lows.
- The default equality tolerance is zero; changing it changes EQH/EQL counts
  and must be documented with any new artefacts.
- Dual-pivot candles are genuinely ambiguous at M5 OHLC resolution and are
  excluded from the alternating structure.
- Structural selection of a same-type run cannot be final until the next
  opposite pivot confirms; accepted points are published on their own
  confirmation bar for alignment.
- Confirmation is counted in bars. Across weekends and data gaps the wall-clock
  delay can be far longer than 10 minutes.
- The visualizer is an audit tool. It does not predict price, measure strategy
  expectancy or prove profitability.
- No ML, MT5, order execution or portfolio logic was added.
