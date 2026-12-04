# Pivot (2L/2R) visualisation guide

A standalone, read-only inspector for the **independent** Fractal / Pivot
(2L/2R) market-structure baseline. It plots the original XAUUSD M5 candles and
the already-computed pivot artefacts so a human can audit detection,
confirmation timing, classification and structural ordering.

This tool does **not** recompute pivots, read or modify the ATR(14)
market-structure artefacts, train a model, connect MT5 or place orders. It is
separate from `bonzo.visualization` and from the ATR visualizer.

> A correct pivot, a clean chart and a passing test suite only show that the
> stored structure is represented faithfully. They do **not** establish a
> trading edge or profitability.

## 1. Deliverables

| Path | Purpose |
| --- | --- |
| `BONZO/tools/pivot_structure_visualizer.py` | CLI entry point: serve the dashboard or export one standalone HTML chart |
| `BONZO/src/bonzo/pivot_visualization/data.py` | Read-only PyArrow query layer (`PivotStructureStore`, `PivotChartWindow`) |
| `BONZO/src/bonzo/pivot_visualization/figures.py` | Plotly figure builders and hover text |
| `BONZO/src/bonzo/pivot_visualization/app.py` | Dash dashboard, controls and validation panel |
| `BONZO/src/bonzo/pivot_visualization/__init__.py` | Public exports |
| `BONZO/reports/pivot_visualization_examples/` | Three offline interactive HTML examples + `manifest.json` |
| `BONZO/tests/test_pivot_structure.py` | 32 detection, structure, classification, parity and causality tests |
| `BONZO/tests/test_pivot_visualization.py` | 29 window, marker, timing, evidence, callback and integrity tests |

The visualizer imports only the pivot Parquet outputs, the metadata and the
validation gap table. It never imports the ATR calculation engine.

## 2. Inputs

| Input | Use |
| --- | --- |
| `BONZO/data/processed/market_structure/pivot_2l2r/pivot_structure.parquet` | One row per source candle: original OHLCV plus the published pivot/trend fields |
| `BONZO/data/processed/market_structure/pivot_2l2r/raw_pivots.parquet` | Every raw pivot, its confirmation, classification, disposition and drop reason |
| `BONZO/data/processed/market_structure/pivot_2l2r/metadata.json` | Dataset bounds, authoritative source hash and schema |
| `BONZO/data/processed/market_structure/pivot_2l2r/statistics.json` | Processing, quality and performance statistics |
| `BONZO/data/processed/market_structure/pivot_2l2r/algorithm_config.json` | Exact algorithm configuration |
| `xauusd_dataset/validation/gaps.csv` | Timestamp gaps used only for visual warnings |
| `xauusd_dataset/processed/xauusd_m5.parquet` | Immutable source OHLCV; verified by hash, never written |

Dataset fingerprint used by the checked-in examples:

- rows: `1,700,699`
- coverage: `2003-05-05 00:00` → `2026-12-03 20:25` UTC
- source SHA-256: `9ff187b94fdece1ccd1648618f26c8885a0aa6dbb10c4266dc9ce54e04020f7d`
- `pivot_structure.parquet` SHA-256: `f28a33762f4337b2a27127b8f85ff9f0fa742da019b93a2fbcadccc7fb265f1e`
- `raw_pivots.parquet` SHA-256: `06c3f37f5955655b93e2ba526872a72a3d712b968dd3772e466c7e3790bb52ee`

`manifest.json` records each example's window, counts, size and hash at
generation time.

## 3. Running

From the repository root (`C:\Users\LordSK\Desktop\AI Trading\dukas`):

```powershell
# Dashboard on http://127.0.0.1:8060, default last 500 candles
.\.venv\Scripts\python.exe BONZO\tools\pivot_structure_visualizer.py

# Dashboard starting on an explicit UTC range
.\.venv\Scripts\python.exe BONZO\tools\pivot_structure_visualizer.py `
    --start "2024-10-08 08:00" --end "2024-10-10 20:00"

# Different bind address / port
.\.venv\Scripts\python.exe BONZO\tools\pivot_structure_visualizer.py `
    --host 127.0.0.1 --port 8061

# One standalone offline HTML chart, no server
.\.venv\Scripts\python.exe BONZO\tools\pivot_structure_visualizer.py `
    --export BONZO/reports/pivot_visualization_examples/my_chart.html --last 500
```

The exported HTML embeds Plotly, so it opens offline in a browser.

## 4. Dashboard controls

- **Start / End (UTC)** — explicit range. Naive timestamps are interpreted as
  UTC; `Load range` applies them.
- **Last N candles** — `200`, `500`, `1000` or `2000`; `Load last N` applies the
  preset. Default is 500.
- **Hard window limit** — 10,000 bars per view. The full 1.7M-row history is
  never rendered at once.
- **Toggles** — high pivots, low pivots, HH/HL/LH/LL/EQH/EQL labels, structural
  zigzag, trend background, confirmation markers, and quality/gap markers.
- **Zoom / pan** — wheel zoom, drag to pan, double-click to reset. Zooming only
  changes the viewport; it does not re-query or resample the data.
- **Visible structural points** — a sortable/filterable table of every raw pivot
  confirmed inside the loaded window, with type, class, price, extreme time,
  confirmation time, right-side bars, wall-clock delay, sequence, trend,
  accepted flag, drop reason and dual-pivot flag.
- **Pivot validation** — choose any `raw_id` in the loaded window to open the
  audit panel.

## 5. What is drawn

| Element | Position / meaning |
| --- | --- |
| Candlesticks | Every original M5 bar in the window, unchanged OHLCV |
| Filled high marker | Accepted structural HIGH at the extreme candle's actual high |
| Filled low marker | Accepted structural LOW at the extreme candle's actual low |
| Open high/low marker | Raw pivot that was not accepted into the structure |
| Class label | Stored class at the accepted extreme: `HH`, `HL`, `LH`, `LL`, `EQH`, `EQL`; the first high and first low are unclassified |
| Confirmation diamond | On the confirmation candle, using that candle's close |
| Zigzag | Chronological path through accepted structural extreme times and prices, including one prior confirmed point as context |
| Trend background | Green / red / amber / grey bands built from the published per-candle trend |
| Dropped candidate | Grey open circle for a same-type pivot superseded by a more extreme one |
| Dual-pivot marker | Purple `x` for a candle that was both a strict high and a strict low; excluded from the structure |
| Gap warning | Dotted vertical line at the candle before a timestamp gap, with a duration annotation |
| Invalid-OHLC marker | Purple square above a candle failing basic OHLC validity checks |

Hover on any pivot shows: pivot type, class, price, **extreme time**,
**confirmation time**, right-side confirmation bars, wall-clock confirmation
delay, structural sequence, trend, quality flags and `raw_id`. Extreme and
confirmation are deliberately separate values.

### Window and look-ahead rules

- A pivot is visible only when its `confirm_time` lies inside the requested
  window. A pivot confirmed after the window end is never drawn.
- The structural context is **one** already-confirmed point before the window;
  it is used for the zigzag only.
- Windows are contiguous slices of the source index. Nothing is resampled,
  forward-filled or synthesised; weekends and missing bars remain gaps.
- Pivot publication is bar-based: a 2R pivot becomes available at the close of
  candle `i + 2`, not at the extreme candle.

## 6. Validation mode

Select a `raw_id` and the panel shows:

1. **Detection and timing** — status, type, class, sequence, trend, price,
   extreme time/index, confirmation time/index, confirmation close, right-side
   bars, wall-clock delay, exact availability time and quality flags.
2. **Strict high conditions** — the four comparisons
   `high[i] > high[i-2]`, `high[i] > high[i-1]`, `high[i] > high[i+1]`,
   `high[i] > high[i+2]`, each marked PASS or FAIL.
3. **Strict low conditions** — the symmetric four `<` comparisons.
4. **Source candles** — the two left candles, the extreme candle, the two right
   candles and the confirmation candle, with role labels, OHLCV and validity.

For a HIGH pivot the high comparisons must all pass; for a LOW pivot the low
comparisons must all pass. The other side is shown so the dual-pivot check is
explicit rather than hidden.

The panel also states that the point is **not available before confirmation**.
The confirmation candle is the second right-side candle. Across a timestamp gap
the wall-clock delay can exceed the nominal 10 minutes even though the bar count
is still exactly two.

## 7. Example charts

Open any file in `BONZO/reports/pivot_visualization_examples/` directly in a
browser. All use the full default overlay set.

| Chart | Start (UTC) | End (UTC) | Candles | Raw pivots | Accepted | Why this window |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `pivot_last_500.html` | 2026-12-02 01:50 | 2026-12-03 20:25 | 500 | 128 | 96 | Default last-500 view near the dataset end |
| `pivot_range_2024-10-08_to_2024-10-10.html` | 2024-10-08 08:00 | 2024-10-10 20:00 | 685 | 183 | 145 | Explicit multi-session range with trend changes |
| `pivot_last_2000.html` | 2026-11-24 10:05 | 2026-12-03 20:25 | 2,000 | 538 | 437 | Larger context for structural ordering and labels |

`manifest.json` contains the exact counts, sizes and SHA-256 hashes.

## 8. Verification performed

`BONZO/tests/test_pivot_visualization.py` uses the real artefacts and checks:

1. **Dataset bounds** — store range matches `metadata.json`.
2. **Source fidelity** — each window equals the exact source slice; no synthetic,
   dropped or duplicated candles; chronological order preserved.
3. **Last-N parity** — `query_last_n(n)` equals an explicit range query.
4. **Bounds enforcement** — reversed/out-of-range requests and windows above
   10,000 bars are rejected.
5. **Marker correctness** — every plotted pivot price equals the source candle's
   actual high or low at the stored extreme time.
6. **Confirmation timing** — confirmation never precedes the extreme, the index
   delta is exactly two bars, the delay is at least 10 minutes, and the
   confirmation close matches the source candle.
7. **No look-ahead** — a pivot is absent from a window ending one minute before
   its confirmation and present in a window ending at its confirmation.
8. **Publication window** — every returned pivot was confirmed inside the
   viewed window; context points were confirmed before it.
9. **Structural integrity** — the sequence alternates high/low and increments by
   one; the zigzag follows that order.
10. **Class labels** — only classified accepted pivots get annotations.
11. **Hover content** — type, class, price, extreme time, confirmation time,
    right-side bars, sequence, trend, quality and `raw_id` are present.
12. **Quality overlays** — a real dual pivot produces the ambiguity marker and a
    real gap produces the warning overlay.
13. **Trend bands** — runs cover the window exactly once.
14. **Validation evidence** — two left candles, extreme, two right candles,
    four strict comparisons per side, confirmation candle, exact availability
    time and source-price match.
15. **Toggles** — every overlay can be disabled; the rendered row count never
    exceeds the window.
16. **Read-only integrity** — artefact SHA-256 values are unchanged after
    querying, plotting and evidence lookups.
17. **App smoke test** — layout and both callbacks are created.
18. **Callback behaviour** — preset, explicit range and toggle-only updates
    produce the requested view.

The full BONZO suite currently passes **143 tests** (82 pre-existing + 32 pivot
structure + 29 pivot visualizer), with only the known upstream `dash_table`
deprecation warnings.

## 9. Limitations

- Pivots are geometric descriptions, not trade signals. Nothing here measures
  expectancy, drawdown or profitability.
- Strict comparisons mean equal highs/lows are **not** pivots; this is intentional
  and configurable only by changing `left`, `right` and the equality tolerance
  in the processing pipeline, not in the viewer.
- A dual-pivot candle is ambiguous on M5 OHLC: the high and low order inside the
  candle is unknown, so it is preserved raw and excluded from the alternating
  structure.
- Same-type runs retain the most extreme candidate. Superseded pivots remain in
  `raw_pivots.parquet` with a drop reason rather than being silently discarded.
- Confirmation is counted in bars, not wall-clock minutes, so a gap can make a
  two-bar confirmation take much longer in real time.
- The viewer is a research and audit tool. It does not prove that the pivot
  definition is predictive or profitable.
