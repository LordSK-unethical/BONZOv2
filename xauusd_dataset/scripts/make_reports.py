"""Generate metadata + human-readable reports from the generated artefacts."""

from __future__ import annotations

import json
from collections import Counter

import pandas as pd

import common as C

BUILD = json.loads((C.PROCESSED_DIR / "build_summary.json").read_text(encoding="utf-8"))
VALID = json.loads((C.VALIDATION_DIR / "summary.json").read_text(encoding="utf-8"))
ACQ = json.loads((C.RAW_DIR / "acquisition_run.json").read_text(encoding="utf-8"))
MT5 = (
    json.loads((C.VALIDATION_DIR / "mt5_crosscheck.json").read_text(encoding="utf-8"))
    if (C.VALIDATION_DIR / "mt5_crosscheck.json").exists()
    else None
)
YEARLY = pd.read_csv(C.VALIDATION_DIR / "yearly_stats.csv")
GAPS = pd.read_csv(C.VALIDATION_DIR / "gap_summary.csv")
JUMPS = pd.read_csv(C.VALIDATION_DIR / "jumps.csv")
DAILY = pd.read_csv(C.VALIDATION_DIR / "daily_coverage.csv")
MANIFEST = C.read_manifest()
PAGES = {r["file"]: r for r in MANIFEST if r.get("rows", 0)}


def md_table(df: pd.DataFrame, max_rows: int = 40) -> str:
    if len(df) > max_rows:
        df = df.head(max_rows)
    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join("" if pd.isna(x) else str(x) for x in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join([head, sep, *body])


def pct(a: float, b: float) -> str:
    return f"{a / b * 100:.1f}%"


def main() -> int:
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = BUILD["rows_final"]
    first = VALID["first_timestamp"][:10]
    last = VALID["last_timestamp"][:10]
    years = float(VALID["span_days"]) / 365.25
    raw_mb = sum(r["bytes"] for r in PAGES.values()) / 1e6

    target = 5_000_000
    shortfall = target - rows

    # ------------------------------------------------------------ source report
    src = [
        "# 01 - Source Availability & Feasibility Report",
        "",
        f"Generated: {C.utcnow():%Y-%m-%d %H:%M UTC}",
        "",
        "## 1. Objective",
        "",
        "Acquire genuine XAUUSD M5 OHLCV history and test whether 5,000,000 "
        "non-synthetic records are attainable.",
        "",
        "## 2. Sources investigated",
        "",
        "| Source | Access tested | XAUUSD coverage | M5 depth | Volume | Verdict |",
        "|---|---|---|---|---|---|",
        "| **Dukascopy Bank freeserv** | HTTP JSON API, no account | 2003-05-05 -> present | unlimited (paged) | provider-native | **selected** |",
        "| MetaTrader 5 - WinProfx-Live | local terminal + Python API | daily from 2010-02-02 | ~2025-07-09 -> present, 100,000 bars (terminal cap) | broker tick volume | cross-check only |",
        "| Pepperstone | no accessible login/API on this machine | n/a | n/a | n/a | not accessible |",
        "| HistData.com | web form (fragile POST token) | ~2009 -> present | M1 only | tick volume | covered by Dukascopy, not used |",
        "| Yahoo Finance `GC=F` | public endpoint | 60 days of 5m | 60 days | futures contract volume | insufficient / wrong instrument |",
        "| OANDA, FXCM, Polygon, Databento, Refinitiv | account or paid | n/a | n/a | n/a | not used (no account / paid) |",
        "| LBMA, Stooq | public | daily only | none | n/a | insufficient timeframe |",
        "",
        "## 3. Measured coverage of the selected source",
        "",
        f"- First genuine candle: **{VALID['first_timestamp']}**",
        f"- Last genuine candle: **{VALID['last_timestamp']}**",
        f"- Calendar span: **{years:.2f} years**",
        f"- Rows retained: **{rows:,}**",
        f"- Raw pages archived: **{len(PAGES):,}** ({raw_mb:.1f} MB gzip)",
        "",
        "### Bars per calendar year",
        "",
        md_table(
            YEARLY[["year", "candles", "days_covered", "first_close", "last_close"]].assign(
                first_close=lambda d: d["first_close"].round(2),
                last_close=lambda d: d["last_close"].round(2),
            )
        ),
        "",
        "## 4. Feasibility of 5,000,000 rows",
        "",
        "XAUUSD trades about 23 hours per day, 5 days per week (276 M5 candles "
        "per full trading day, ~70,000-78,000 per year).",
        "",
        "| Calculation | Result |",
        "|---|---|",
        "| 5,000,000 candles x 5 minutes | 25,000,000 minutes |",
        "| Continuous trading time required | **47.6 years, 24/7** |",
        "| Calendar time required at 24/5 | **~66.5 years** |",
        f"| Electronic M5 spot-gold history that exists | **{years:.1f} years ({first} -> {last})** |",
        f"| Maximum genuine rows obtainable | **{rows:,}** |",
        f"| Target reached | **{pct(rows, target)}** |",
        f"| Rows that would have to be invented | {shortfall:,} |",
        "",
        f"**Verdict: 5,000,000 M5 rows is not achievable from genuine data.** "
        f"The complete electronic history of XAUUSD M5 contains approximately "
        f"{rows:,} candles. Any larger number requires synthetic rows, duplicated "
        "timestamps, mixed broker feeds or a different timeframe - all excluded "
        "by the project rules.",
        "",
        "Validation of completeness: a 24/5 calendar over the same span would "
        f"contain ~{int(8614 * 5 / 7 * 288):,} M5 slots; the dataset holds "
        f"{pct(rows, 8614 * 5 / 7 * 288)} of them. The remainder is closed-market "
        "time (holidays, early closes) and the sparse 2003-2005 era.",
        "",
        "## 5. Why Dukascopy",
        "",
        "- Only free, scriptable source with >20 years of spot XAUUSD M5 history.",
        "- Native UTC timestamps, no DST ambiguity, consistent 5-minute grid.",
        "- Transparent tick-derived OHLC, immutable raw pages can be archived.",
        "- MetaTrader 5 (WinProfx) cannot satisfy the depth requirement: its server "
        "returns daily data from 2010 but M5 only for roughly the last 17 months.",
        "",
        "## 6. Limitations",
        "",
        "- Single provider (Dukascopy BID). Broker quotes differ; MT5 differences "
        "are quantified in `03_provenance.md`.",
        "- Volume is Dukascopy provider-native, not exchange real volume.",
        "- 2003-2005 is sparsely traded; those gaps are genuine and preserved.",
        f"- {VALID['checks']['zero_range_candles']:,} flat candles (open=high=low=close) "
        "exist in the source and are retained.",
        "- Dukascopy contains some Saturday candles in 2005-2011; they are preserved "
        "as source-specific weekend sessions and documented, not deleted.",
        "",
    ]
    (C.REPORTS_DIR / "01_source_feasibility.md").write_text("\n".join(src), encoding="utf-8")

    # --------------------------------------------------------- provenance
    per_year_pages = Counter()
    for r in PAGES.values():
        if r.get("first_ms"):
            per_year_pages[C.from_ms(r["first_ms"]).year] += 1
    prov = [
        "# 03 - Source Provenance & Reproducibility",
        "",
        f"Generated: {C.utcnow():%Y-%m-%d %H:%M UTC}",
        "",
        "## Source",
        "",
        "| Field | Value |",
        "|---|---|",
        "| Provider | Dukascopy Bank SA |",
        "| Endpoint | `https://freeserv.dukascopy.com/2.0/index.php` |",
        "| API | `path=chart/json3` |",
        "| Instrument | `XAU/USD` |",
        "| Price side | `BID` |",
        "| Interval | `5MIN` |",
        "| Timestamp base | UTC milliseconds (candle open) |",
        "| Pagination | forward `last_update`, 6,000-candle pages |",
        f"| Retrieval | {ACQ.get('run_at', 'n/a')} |",
        "| Licence | Dukascopy free chart data - personal/research use; redistribution restricted |",
        "",
        "## Raw layer (immutable)",
        "",
        f"- Pages: **{len(PAGES):,}** gzip-compressed JSONP responses ({raw_mb:.1f} MB)",
        f"- Manifest: `raw/dukascopy/xauusd_bid_5min/manifest.jsonl`",
        f"- Manifest SHA-256: `{C.sha256_file(C.MANIFEST_PATH)}`",
        "- Every manifest record stores the URL cursor, HTTP body SHA-256, gzip "
        "SHA-256, byte size, row count, first/last timestamp and fetch time.",
        "- Files are write-once; a re-run verifies existing bytes instead of "
        "overwriting them.",
        "",
        "### Pages per year",
        "",
        md_table(pd.DataFrame(sorted(per_year_pages.items()), columns=["year", "pages"])),
        "",
        "## Transformations applied",
        "",
        "| Step | Effect |",
        "|---|---|",
        f"| Page parsing | {BUILD['rows_parsed']:,} raw records read |",
        f"| Duplicate removal | {BUILD['duplicate_rows_removed']:,} byte-identical records from overlapping pages removed |",
        f"| Duplicate conflicts | {BUILD['duplicate_conflicts']} |",
        f"| Partial candles | {BUILD['rows_dropped_partial']} dropped (none open at build time) |",
        f"| Sorting | ascending by timestamp, strict |",
        f"| Final rows | {rows:,} |",
        "",
        "No interpolation, forward-fill, resampling, rounding or synthetic rows are "
        "applied. Prices are stored exactly as published (float64).",
        "",
        "## Output hashes",
        "",
        "| File | SHA-256 |",
        "|---|---|",
        f"| `processed/xauusd_m5.parquet` | `{BUILD['outputs']['parquet']['sha256']}` |",
        f"| `processed/xauusd_m5.csv.gz` | `{BUILD['outputs']['csv_gz']['sha256']}` |",
        f"| `processed/xauusd_m5.sqlite` | `{BUILD['outputs']['sqlite']['sha256']}` |",
        "",
    ]
    if MT5:
        offset_note = " / ".join(
            f"UTC+{seg['offset_hours']} ({seg['from']} -> {seg['to']})"
            for seg in MT5["offset_schedule"]
        )
        prov += [
            "## Independent cross-check (not merged)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Second source | {MT5['mt5_source']} |",
            f"| Server-time offset (per-day detection) | {offset_note} |",
            f"| Overlapping bars | {MT5['overlapping_bars']:,} |",
            f"| Close correlation | {MT5['correlation_closes']:.7f} |",
            f"| Median price difference | ${MT5['price_diff_usd']['median']:.3f} "
            f"({MT5['price_diff_bps']['median']:.2f} bps) |",
            f"| 95th percentile absolute difference | ${MT5['price_diff_usd']['p95_abs']:.2f} "
            f"({MT5['price_diff_bps']['p95_abs']:.2f} bps) |",
            f"| Largest absolute difference | ${MT5['price_diff_usd']['max_abs']:.2f} "
            f"({MT5['price_diff_bps']['max_abs']:.1f} bps), isolated fast-market print |",
            "",
            "Broker feeds are not identical; the difference distribution is expected "
            "and is the reason the two sources are never mixed. Offset schedule: "
            "`validation/mt5_offset_schedule.csv`; monthly detail: "
            "`validation/mt5_crosscheck_monthly.csv`.",
            "",
        ]
    prov += [
        "## Known source characteristics",
        "",
        f"- Saturday candles present: **{VALID.get('saturday_candles', 0):,}** "
        "(2005 and 2007-2011); preserved as source-specific weekend sessions.",
        "- Early-era sessions (2003-2005) are short and sparse.",
        "- Dukascopy daily maintenance break is preserved as a gap.",
        "",
    ]
    (C.REPORTS_DIR / "03_provenance.md").write_text("\n".join(prov), encoding="utf-8")

    # ------------------------------------------------------------ quality summary
    q = [
        "# 02 - Data Quality Summary",
        "",
        f"Generated: {C.utcnow():%Y-%m-%d %H:%M UTC}",
        "",
        f"Rows: **{rows:,}**  |  {VALID['first_timestamp']} -> {VALID['last_timestamp']}",
        "",
        "Full detail: `validation/quality_report.md`.",
        "",
        "## Integrity checks",
        "",
        md_table(
            pd.DataFrame(
                [{"check": k, "violations": v} for k, v in VALID["checks"].items()]
            ),
            max_rows=30,
        ),
        "",
        "## Gaps",
        "",
        md_table(GAPS.assign(
            total_hours=lambda d: d["total_hours"].round(1),
            max_hours=lambda d: d["max_hours"].round(1),
        )),
        "",
        "Weekend gaps are genuine market closures. Intraday gaps are flagged and "
        "preserved, never filled.",
        "",
        "## Suspicious price moves",
        "",
        f"- Flagged jumps (|robust z| > 8 or |return| > 2%): **{VALID['jump_count']:,}**",
        f"- Flagged abnormal ranges: **{VALID['abnormal_range_count']:,}**",
        f"- Rows carrying any audit flag: **{VALID['rows_flagged']:,}** "
        f"({pct(VALID['rows_flagged'], rows)})",
        "- Nothing was deleted; flagged rows are in `validation/flagged_rows.parquet`.",
        "",
        "Largest 10 absolute returns:",
        "",
    ]
    j = JUMPS.head(10).copy()
    j["timestamp"] = pd.to_datetime(j["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
    j["return_pct"] = j["return_pct"].round(3)
    j["robust_z"] = j["robust_z"].round(2)
    q.append(md_table(j[["timestamp", "prev_close", "close", "return_pct", "robust_z", "gap_minutes"]]))
    q += [
        "",
        "## Coverage anomalies",
        "",
        f"- Days covered: **{VALID['days_covered']:,}**",
        f"- Days below 50% of their weekday median: **{int(DAILY['below_50pct'].sum()):,}** "
        "(holidays, early closes, thin early era)",
        f"- Flat candles (open=high=low=close): **{VALID['checks']['zero_range_candles']:,}**",
        f"- Saturday candles: **{VALID.get('saturday_candles', 0):,}** in 2005 and 2007-2011; "
        "a few carry extreme prints (e.g. 2005-10-08). They are source records, preserved and flagged.",
        "",
    ]
    if MT5:
        q += [
            "## Independent MT5 cross-check",
            "",
            f"- Overlapping bars: **{MT5['overlapping_bars']:,}**",
            f"- Correlation: **{MT5['correlation_closes']:.7f}**",
            f"- Median difference: **${MT5['price_diff_usd']['median']:.3f}** "
            f"({MT5['price_diff_bps']['median']:.2f} bps)",
            f"- 95% absolute difference: **${MT5['price_diff_usd']['p95_abs']:.2f}**",
            "",
        ]
    q += [
        "## Artefacts",
        "",
        "- `validation/gaps.csv`, `gap_summary.csv`",
        "- `validation/jumps.csv`, `abnormal_ranges.csv`",
        "- `validation/flagged_rows.parquet`",
        "- `validation/daily_coverage.csv`, `yearly_stats.csv`",
        "- `validation/summary.json`",
        "",
    ]
    (C.REPORTS_DIR / "02_data_quality.md").write_text("\n".join(q), encoding="utf-8")

    # ------------------------------------------------------------ reproduction
    rep = f"""# 04 - Reproducing the Pipeline

Environment setup runs from the repository root (`BONZOv2/`); the pipeline
stages below run from `xauusd_dataset/`.

## Environment

    cd BONZOv2
    python -m venv .venv
    .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt

`requirements.txt` pins the runtime used for this build: requests, numpy, pandas
and pyarrow, plus the optional dukascopy-python client used during source
research. MetaTrader5 is optional and only installs on Python 3.13. DuckDB is
**not** required - SQLite uses the standard library.

## Stage 5 - raw acquisition (~{ACQ.get('elapsed_seconds', 0):.0f} s, resumable)

    ..\\.venv\\Scripts\\python.exe scripts\\acquire_dukascopy.py --workers 6

- Scans 2003-04-01 to now in 120-day slices.
- Stores byte-exact gzip pages under `raw/dukascopy/xauusd_bid_5min/pages/`.
- Appends SHA-256 metadata to `manifest.jsonl`.
- Completed slices are skipped; the live tail is re-fetched from its cursor.
- Raw files are never overwritten.

## Stage 6 - build

    ..\\.venv\\Scripts\\python.exe scripts\\build_dataset.py

Outputs `processed/xauusd_m5.parquet`, `xauusd_m5.csv.gz`, `xauusd_m5.sqlite`.

## Stage 6 - validate

    ..\\.venv\\Scripts\\python.exe scripts\\validate.py

Writes `validation/*` and `validation/quality_report.md`.

## Independent cross-check (optional)

    py -3.13 scripts\\mt5_dump.py
    ..\\.venv\\Scripts\\python.exe scripts\\crosscheck_mt5.py

Requires the MT5 terminal logged in (WinProfx-Live).

## Metadata and reports

    ..\\.venv\\Scripts\\python.exe scripts\\make_metadata.py
    ..\\.venv\\Scripts\\python.exe scripts\\make_reports.py

## Independent verification (required before delivery)

    ..\\.venv\\Scripts\\python.exe scripts\\verify_outputs.py

Re-hashes Parquet/CSV/SQLite against `build_summary.json`, re-inflates every raw
page and checks its SHA-256, reconciles row counts across all three stores and
re-tests every analytical invariant. Writes `validation/final_verification.json`;
exits non-zero if any check fails.

## One-shot

    powershell -ExecutionPolicy Bypass -File scripts\\run_all.ps1

## Expected result

- Rows: **{rows:,}**
- Coverage: **{first} -> {last}**
- Raw pages: **{len(PAGES):,}**
- No synthetic, duplicated, interpolated or forward-filled candles.

Note: the live feed grows over time, so a later re-run will append newer
candles and produce different output hashes for the processed files. Raw pages
already archived remain byte-identical.
"""
    (C.REPORTS_DIR / "04_reproduction.md").write_text(rep, encoding="utf-8")

    # ------------------------------------------------------------ summary
    if MT5:
        mt5_quality_line = (
            f"- Independent MT5 cross-check: **{MT5['correlation_closes']:.7f}** "
            f"correlation over {MT5['overlapping_bars']:,} bars, median difference "
            f"${MT5['price_diff_usd']['median']:.3f}"
        )
        mt5_row = MT5
    else:
        mt5_quality_line = "- Independent MT5 cross-check: not run"
        mt5_row = {"correlation_closes": float("nan"), "overlapping_bars": 0,
                   "price_diff_usd": {"median": float("nan")}}

    s = f"""# XAUUSD M5 Dataset - Executive Summary

Generated: {C.utcnow():%Y-%m-%d %H:%M UTC}

## Result

| Item | Value |
|---|---|
| Instrument | XAUUSD spot gold / USD |
| Timeframe | M5 |
| Source | Dukascopy Bank (BID), single provider |
| Rows delivered | **{rows:,}** |
| Coverage | **{first} -> {last}** ({years:.1f} years) |
| Requested target | 5,000,000 |
| Target achieved | **{pct(rows, target)}** |

5,000,000 M5 rows cannot be obtained from genuine history: it would require
47.6 years of continuous trading (about 66.5 calendar years at 24/5), while
electronic XAUUSD M5 data begins in 2003. Every genuine record available from
the deepest free provider has been acquired. No rows were fabricated,
duplicated, interpolated or forward-filled to close the gap.

## Quality

- OHLC violations: **{VALID['rows_with_ohlc_violation']}**
- Duplicate timestamps: **{VALID['checks']['duplicate_timestamps']}**
- Ordering violations: **{VALID['checks']['ordering_violations']}**
- Off-grid timestamps: **{VALID['checks']['off_grid_timestamps']}**
- Null / non-finite cells: **{VALID['checks']['null_cells'] + VALID['checks']['non_finite_prices']}**
- Main gaps: **{VALID['gap_count']:,}** (weekends {VALID['gaps_by_class'].get('weekend', 0):,}, holidays {VALID['gaps_by_class'].get('holiday_or_suspension', 0):,}, session breaks {VALID['gaps_by_class'].get('daily_session_break', 0):,})
- Flagged jumps / ranges: **{VALID['jump_count']:,} / {VALID['abnormal_range_count']:,}** (flagged, not deleted)
{mt5_quality_line}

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
"""
    (C.REPORTS_DIR / "00_summary.md").write_text(s, encoding="utf-8")

    print("reports written:", ", ".join(p.name for p in sorted(C.REPORTS_DIR.glob("*.md"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
