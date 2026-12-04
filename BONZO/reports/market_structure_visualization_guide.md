# Market-structure visualization guide

A standalone, read-only inspector for the **already computed** XAUUSD M5 market
structure. The tool plots original candles and the published swing events so a
human can check them before feature engineering. It does not recompute market
structure, change ATR(14), adjust the 1.5× confirmation rule, retrain anything,
or touch MT5.

> Passing tests and rendered charts show that the plot is a faithful projection
> of the stored dataset. They do **not** prove the swing algorithm is
> profitable, predictive or correct for trading. Visual review can only find
> obvious defects.

## 1. Deliverables

| Path | Purpose |
| --- | --- |
| `BONZO/tools/market_structure_visualizer.py` | CLI entry point: serve the dashboard or export one HTML chart |
| `BONZO/src/bonzo/visualization/data.py` | Read-only PyArrow query layer (`MarketStructureStore`, `ChartWindow`) |
| `BONZO/src/bonzo/visualization/figures.py` | Plotly figure and table builders |
| `BONZO/src/bonzo/visualization/app.py` | Dash dashboard and callbacks |
| `BONZO/scripts/generate_visualization_examples.py` | Deterministic curated/random example exporter |
| `BONZO/reports/visualization_examples/` | 11 offline interactive HTML examples + `manifest.json` |
| `BONZO/tests/test_visualization.py` | 29 extraction, marker, chronology, trend, overlay, callback and integrity tests |

The visualization package is intentionally separate from
`bonzo.market_structure`. It only imports the processed Parquet outputs and the
validation tables; it never imports or runs the calculation engine.

## 2. Inputs

| Input | Use |
| --- | --- |
| `BONZO/data/processed/market_structure/xauusd_m5_market_structure.parquet` | Original per-bar OHLCV, ATR(14), trend, stored swing columns |
| `BONZO/data/processed/market_structure/swings.parquet` | 188,743 confirmed swing events |
| `xauusd_dataset/validation/gaps.csv` | Timestamp gap intervals |
| `xauusd_dataset/validation/flagged_rows.parquet` | Flagged candles (`jump`, `range`, `jump;range`) |
| `xauusd_dataset/validation/abnormal_ranges.csv` | Abnormal-range candles |
| `BONZO/data/processed/market_structure/metadata.json` | Dataset bounds and authoritative hashes |
| `BONZO/reports/full_history_processing_report.md` | Processing report and validation context |

Dataset fingerprint used for these examples:

- rows: `1,700,699`
- coverage: `2003-05-05 00:00` → `2026-12-03 20:25` UTC
- enriched SHA-256: `346a2a40e18c1989639e9d85d738cb37437a641c6be54081bc1ec057c9f7cbb8`
- swings SHA-256: `bc8657a6d1f2e256d0d5b5bb326cf842eceadc3fa3d9d9e87b96c1bd6032c607`

`manifest.json` records the same hashes at generation time, together with every
window range, selection reason and output file checksum.

## 3. Environment

The visualizer needs `pyarrow`, `plotly` and (for the dashboard) `dash`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e "BONZO[viz]"
```

Already installed in this workspace: Dash 4.5.2, Plotly 7.2.0, pandas 3.1.2.
No `kaleido` or browser-driver dependency is required; exports are interactive
offline HTML files.

## 4. Running

From the repository root
(`C:\Users\LordSK\Desktop\AI Trading\dukas`):

```powershell
# Dashboard, default last 500 candles, http://127.0.0.1:8050
.\.venv\Scripts\python.exe BONZO\tools\market_structure_visualizer.py

# Dashboard starting on an explicit UTC range
.\.venv\Scripts\python.exe BONZO\tools\market_structure_visualizer.py `
    --start "2024-10-08 08:00" --end "2024-10-10 20:00"

# One standalone HTML chart, no server
.\.venv\Scripts\python.exe BONZO\tools\market_structure_visualizer.py `
    --export reports/my_chart.html --last 500
```

Regenerate the checked-in example set:

```powershell
.\.venv\Scripts\python.exe BONZO\scripts\generate_visualization_examples.py
```

The exporter writes `*.html`, `plotly.min.js`, `README.md` and `manifest.json`
into `BONZO/reports/visualization_examples/`. Keep the folder together; the HTML
files load Plotly from the local `plotly.min.js`.

## 5. Dashboard controls

- **Window mode** — last *N* candles, or an explicit UTC start/end range.
- **Candle count** — 250 / 500 / 1,000 / 2,000 / 5,000; default 500,
  hard maximum 10,000 bars per view.
- **Start / End (UTC)** — naive timestamps are interpreted as UTC.
- **Apply / Reset to 500** — apply the form, or return to the default view.
- **Overlays** — independently toggle candles, swing markers, confirmation
  markers, swing path, trend strip, ATR panel, reversal trigger, gaps and
  flagged/abnormal candles.
- **Swing classes** — filter HH / HL / LH / LL / EQH / EQL / UNCLASSIFIED.
  Filters affect markers, labels and the table; the swing path stays complete
  so the overall structure is not silently rewritten.
- **Zoom/pan** — drag to zoom, wheel to zoom, double-click to reset. Zooming
  only changes the viewport; it does not re-query or resample data.
- **Swing table** — every confirmed event whose confirmation time is inside the
  window: class, price, extreme time, confirmation time, delay in bars and
  minutes, stored trend, session, ATR at confirmation and quality flags.

## 6. What is drawn

| Element | Position / meaning |
| --- | --- |
| Candlesticks | Every original M5 bar in the window, unchanged OHLC |
| Swing marker | On the **extreme candle**, at its actual high (HIGH) or low (LOW) |
| Class label | The stored `classification` at the extreme (HH, HL, LH, LL, EQH, EQL or UNCLASSIFIED) |
| Confirmation diamond | At the **confirmation candle**, using that candle's close |
| Dotted connector | Extreme price/time → confirmation candle close |
| Swing path | Chronological zigzag through extreme times and prices |
| Trend strip | A square per candle coloured with that candle's stored `trend` |
| ATR panel | Stored `atr_14` and `1.5 × atr_14` |
| Reversal trigger | Stored `next_reversal_trigger`, when enabled |
| Gap shading | Validation gap interval, plus a marker on the first bar after the gap |
| Flag markers | Flagged candles above the bar, abnormal-range candles below it |

Hover content includes timestamp, OHLC, volume, ATR(14), stored trend, swing
class, extreme timestamp, confirmation timestamp, delay, confirmation session,
ATR at confirmation and quality flags. Swing and confirmation hovers show the
extreme and confirmation separately so a delayed confirmation is never mistaken
for a marker at the confirmation price.

### Window and look-ahead rules

- The x range is fixed to the requested window; no future bars are loaded into
  the view.
- Confirmed events are included only when `confirm_time` lies inside the
  window. A swing whose extreme occurred before the window but which was
  confirmed inside it is drawn (the marker may be clipped by the x range, and
  the status line reports how many).
- Exactly **one already-confirmed swing from before the window** is included as
  zigzag context. No event confirmed after the window end is drawn.
- Windows are contiguous slices of the source index. Nothing is resampled,
  forward-filled or synthesised; weekends remain gaps.
- A single view is capped at 10,000 bars. The full 1.7M-row dataset is never
  rendered at once.

## 7. Example charts

Open any file in `BONZO/reports/visualization_examples/` directly in a browser.
All use 500 candles and the full overlay set.

| Chart | Start (UTC) | End (UTC) | Candles | Confirmed swings | Why this window |
| --- | --- | --- | --- | --- | --- |
| `01_strong_bullish.html` | 2005-12-30 14:20 | 2006-01-03 10:15 | 500 | 11 | Longest contiguous BULLISH run (441 bars) |
| `02_strong_bearish.html` | 2005-08-05 17:40 | 2005-08-09 10:30 | 500 | 11 | Longest contiguous BEARISH run (397 bars) |
| `03_sideways_consolidation.html` | 2005-08-31 01:10 | 2005-09-01 19:20 | 500 | 8 | Longest contiguous TRANSITIONAL run (227 bars) |
| `04_sharp_reversal.html` | 2021-08-05 23:10 | 2021-08-09 17:45 | 500 | 51 | Largest 4-hour displacement around a published trend change (−58.38 USD, 39.55× 100-bar median ATR) |
| `05_high_volatility.html` | 2026-01-30 05:20 | 2026-02-03 01:00 | 500 | 66 | Highest 100-bar mean ATR/close (0.804%) |
| `06_low_volatility.html` | 2023-09-18 14:10 | 2023-09-20 09:45 | 500 | 63 | Quietest complete Tue–Thu session after 2010 (median ATR/close 0.0266%) |
| `07_historical_gap.html` | 2015-12-24 06:05 | 2015-12-29 05:05 | 500 | 62 | Largest timestamp gap (76.5 h weekend) |
| `08_abnormal_candle.html` | 2015-07-17 03:35 | 2015-07-20 23:10 | 500 | 63 | Largest range/close in the validation table (5.50%) |
| `09_random_2011.html` | 2011-12-16 17:40 | 2011-12-20 10:55 | 500 | 71 | Deterministic random window, seed 20261203 |
| `10_random_2018.html` | 2018-10-30 07:00 | 2018-11-01 02:35 | 500 | 63 | Deterministic random window, seed 20261203 |
| `11_random_2024.html` | 2024-10-08 23:55 | 2024-10-10 19:30 | 500 | 75 | Deterministic random window, seed 20261203 |

Selection reasons are descriptive. A high ATR/close or a large displacement
makes a window interesting to inspect; it is not evidence of a good signal.

## 8. Verification performed

`BONZO/tests/test_visualization.py` uses the real dataset and checks:

1. **Source fidelity** — each window equals the corresponding source slice;
   no synthetic, dropped or duplicated candles; timestamps are chronological.
2. **Marker correctness** — every plotted HIGH price equals that candle's high,
   every LOW equals its low, and the marker uses the extreme timestamp.
3. **Publication semantics** — confirmation never precedes the extreme,
   `bars_extreme_to_confirm` equals `confirm_index − extreme_index`, and the
   confirmation marker uses the confirmation candle's close.
4. **Class fidelity** — marker class, swing type and price match the stored
   `swing_class`, `swing_type` and `swing_price` on the confirmation candle;
   blanks normalise to UNCLASSIFIED.
5. **No look-ahead** — all drawn events are confirmed inside the window; only
   one prior confirmed swing is added as context.
6. **Chronology** — swing extremes and confirmations are ordered, swing types
   alternate, and the zigzag trace follows that order.
7. **Trend fidelity** — every trend-strip value and colour comes from the stored
   per-candle `trend`; trend runs cover the window exactly once.
8. **Filters and overlays** — class filters constrain markers/table, every
   overlay can be disabled, and the trigger overlay reads the stored column.
9. **Gaps and quality flags** — the known largest gap and the validation flag
   tables produce the expected shading/markers.
10. **Read-only integrity** — enriched and swing SHA-256 values are unchanged
    after querying, plotting, filtering and source-candle lookups.
11. **App smoke test** — the Dash layout and its single callback are created.
12. **Callback behavior** — an explicit range and class filter produce the
    requested window, and Reset restores the last-500 view plus every control
    (mode, count, overlays and classes), not just the chart.

Result at the time of writing: **82 passed** for the full `BONZO/tests` suite
(53 existing processing tests + 29 visualization tests). Three upstream
`dash_table` deprecation warnings remain; they do not affect results.

Reproduce with:

```powershell
.\.venv\Scripts\python.exe -m pytest BONZO\tests -q
```

## 9. Manual review checklist

Use the examples or a custom window and ask:

- Is each marker on the bar that visibly forms the local extreme?
- For HH/LH, is the marker at the high; for HL/LL, at the low?
- Does the extreme-to-confirmation connector stay chronological?
- Do delay values look plausible for the visible bars?
- Around a sharp reversal, are old-structure swings confirmed before the turn
  and new-structure swings after it?
- During consolidation, are EQH/EQL (if present) treated sensibly rather than
  forced into HH/LL?
- On gap windows, are bars left unsynthesised and is the first post-gap bar
  clearly marked?
- On abnormal candles, does the flag correspond to a visibly unusual range or
  jump?
- Does the trend strip match the per-candle stored value, including transitional
  bars, without retroactive recolouring?
- Do class filters hide the selected classes consistently in both markers and
  table while leaving the swing path readable?

Record findings as observations (for example, “confirmation at bar X appears
late relative to the visible turn”), not as accuracy claims.

## 10. Limitations

- The inspector cannot tell whether a swing is economically meaningful; it can
  only show what was computed and when it was confirmed.
- Hover and table values are formatted for readability (3–4 decimals); the
  underlying Parquet remains authoritative.
- Very wide ranges are refused above 10,000 bars. Use a narrower range or fewer
  last-N candles.
- Offline HTML files require the adjacent `plotly.min.js`; do not move a single
  HTML file away from the folder.
- The export uses `include_plotlyjs="directory"`, so static image export is not
  part of this workflow.
- The dashboard is a local research tool. It has no authentication and should
  not be exposed publicly.

## 11. Integrity statement

The visualizer opens the enriched Parquet through PyArrow and reads the swing
and validation tables. It never writes to them, never imports the calculation
engine, and never reruns ATR or confirmation logic. Dataset SHA-256 values are
checked before and after queries in the test suite and recorded in the example
manifest.
