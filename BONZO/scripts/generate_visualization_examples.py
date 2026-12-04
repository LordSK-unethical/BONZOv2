#!/usr/bin/env python
"""Generate a deterministic set of representative inspection charts.

The selections are descriptive, not claims of algorithmic accuracy.  Each
window is chosen to exercise a different market condition so a human can look
for obvious structural errors before feature engineering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "BONZO" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bonzo.visualization.data import MarketStructureStore, to_utc  # noqa: E402
from bonzo.visualization.figures import (  # noqa: E402
    PLOTLY_CONFIG,
    FigureOptions,
    build_figure,
)

DEFAULT_OUTPUT = REPO_ROOT / "BONZO" / "reports" / "visualization_examples"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _trend_runs(values: np.ndarray) -> list[tuple[int, int, str]]:
    array = np.asarray(values, dtype=object)
    change = np.r_[True, array[1:] != array[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:] - 1, len(array) - 1]
    return [
        (int(start), int(end), str(array[start])) for start, end in zip(starts, ends)
    ]


def _bounds(center: int, total: int, bars: int) -> tuple[int, int]:
    half = bars // 2
    start = min(max(0, center - half), max(0, total - bars))
    end = min(total - 1, start + bars - 1)
    return start, end


def _window_summary(window) -> dict[str, object]:
    class_counts = (
        window.events["classification"].value_counts().sort_index().to_dict()
        if not window.events.empty
        else {}
    )
    trend_counts = (
        window.candles["trend"].value_counts().to_dict()
        if not window.candles.empty
        else {}
    )
    atr_median = (
        float(window.candles["atr_14"].median())
        if window.candles["atr_14"].notna().any()
        else None
    )
    return {
        "start": window.start.isoformat(),
        "end": window.end.isoformat(),
        "candles": window.bar_count,
        "confirmed_swings": window.event_count,
        "swing_classes": {str(k): int(v) for k, v in class_counts.items()},
        "trend_bars": {str(k): int(v) for k, v in trend_counts.items()},
        "atr_median_usd": atr_median,
        "gaps_in_window": len(window.gaps),
        "flagged_candles": int(window.candles["flagged"].sum()),
        "abnormal_candles": int(window.candles["abnormal"].sum()),
    }


def generate(output_dir: Path = DEFAULT_OUTPUT, bars: int = 500) -> dict[str, object]:
    store = MarketStructureStore()
    full = pd.read_parquet(
        store.paths.enriched,
        columns=["timestamp", "open", "high", "low", "close", "volume", "atr_14", "trend"],
    )
    total = len(full)
    timestamps = pd.to_datetime(full["timestamp"], utc=True)
    trend = full["trend"].astype(object).fillna("UNDETERMINED").astype(str).str.upper().to_numpy()
    close = full["close"].to_numpy(dtype=float)
    atr = full["atr_14"].to_numpy(dtype=float)
    runs = _trend_runs(trend)

    selections: list[dict[str, object]] = []

    for name, trend_name in (
        ("01_strong_bullish", "BULLISH"),
        ("02_strong_bearish", "BEARISH"),
        ("03_sideways_consolidation", "TRANSITIONAL"),
    ):
        candidates = [run for run in runs if run[2] == trend_name]
        start, end, _ = max(candidates, key=lambda run: run[1] - run[0])
        center = (start + end) // 2
        selections.append(
            {
                "id": name,
                "title": name.replace("_", " ").title(),
                "reason": (
                    f"Longest contiguous {trend_name} run in the dataset: "
                    f"{end - start + 1:,} bars ({timestamps.iloc[start]} to "
                    f"{timestamps.iloc[end]} UTC)."
                ),
                "center_index": center,
            }
        )

    # Sharp reversal: largest absolute close displacement over four hours
    # (24 bars on each side of a published trend transition), normalised by the
    # surrounding 100-bar median ATR to avoid holiday-thin ATR distortions.
    median_atr = pd.Series(atr).rolling(100, center=True, min_periods=50).median()
    transitions = np.flatnonzero(trend[1:] != trend[:-1]) + 1
    best_reversal: tuple[float, float, int] | None = None
    for index in transitions:
        index = int(index)
        if index < 24 or index >= total - 24:
            continue
        local_atr = float(median_atr.iloc[index])
        if not np.isfinite(local_atr) or local_atr < 1.0:
            continue
        local_ts = timestamps.iloc[index]
        if local_ts.day_of_week == 6 and local_ts.hour < 3:
            continue  # Sunday re-open gaps are not intraday reversals
        move_usd = float(close[index + 24] - close[index - 24])
        score = abs(move_usd) / local_atr
        if best_reversal is None or score > best_reversal[0]:
            best_reversal = (score, move_usd, index)
    if best_reversal is not None:
        score, move_usd, index = best_reversal
        selections.append(
            {
                "id": "04_sharp_reversal",
                "title": "Sharp Reversal",
                "reason": (
                    f"Largest 4-hour close displacement around a published trend "
                    f"change ({trend[index - 1]} → {trend[index]}): "
                    f"{move_usd:+.2f} USD, {score:.2f}× the 100-bar median ATR."
                ),
                "center_index": index,
            }
        )

    rolling_atr_pct = pd.Series(atr / close).rolling(100, min_periods=100).mean()
    valid = rolling_atr_pct.notna()
    high_index = int(rolling_atr_pct[valid].idxmax())
    selections.append(
        {
            "id": "05_high_volatility",
            "title": "High Volatility",
            "reason": (
                f"Highest 100-bar mean ATR/close: "
                f"{rolling_atr_pct.iloc[high_index] * 100:.3f}%."
            ),
            "center_index": high_index,
        }
    )

    # Low volatility: use a full Tuesday-Thursday session after 2010, so the
    # example is a genuinely quiet trading day rather than a holiday stub.
    relative_atr = pd.Series(atr / close)
    daily = pd.DataFrame(
        {
            "date": timestamps.dt.strftime("%Y-%m-%d"),
            "relative_atr": relative_atr,
            "timestamp": timestamps,
        }
    )
    grouped = daily.groupby("date", sort=True).agg(
        median_relative_atr=("relative_atr", "median"),
        bars=("relative_atr", "size"),
        first_timestamp=("timestamp", "first"),
    )
    weekday = grouped.index.to_series().astype(str).map(
        lambda value: pd.Timestamp(value).day_of_week
    )
    low_candidates = grouped.loc[
        (grouped.index >= "2010-01-01")
        & (grouped["bars"] >= 276)
        & (weekday.isin([1, 2, 3]))
    ]
    low_day = low_candidates.sort_values("median_relative_atr").iloc[0]
    low_date = low_candidates.sort_values("median_relative_atr").index[0]
    low_center = int(
        timestamps.searchsorted(
            pd.Timestamp(f"{low_date} 12:00", tz="UTC")
        )
    )
    selections.append(
        {
            "id": "06_low_volatility",
            "title": "Low Volatility",
            "reason": (
                f"Quietest complete Tuesday-Thursday session after 2010: median "
                f"ATR/close {float(low_day['median_relative_atr']) * 100:.4f}% "
                f"on {low_date} ({int(low_day['bars'])} bars)."
            ),
            "center_index": low_center,
        }
    )

    gaps = pd.read_csv(store.paths.gaps)
    gaps["from"] = pd.to_datetime(gaps["from"], utc=True)
    gaps["to"] = pd.to_datetime(gaps["to"], utc=True)
    biggest_gap = gaps.sort_values("gap_minutes", ascending=False).iloc[0]
    gap_index = int(timestamps.searchsorted(biggest_gap["to"]))
    selections.append(
        {
            "id": "07_historical_gap",
            "title": "Historical Gap",
            "reason": (
                f"Largest timestamp gap: {float(biggest_gap['gap_minutes']) / 60:.1f} "
                f"hours ({biggest_gap['class']}), from "
                f"{biggest_gap['from'].strftime('%Y-%m-%d %H:%M')} to "
                f"{biggest_gap['to'].strftime('%Y-%m-%d %H:%M')} UTC."
            ),
            # Place the gap roughly 40% into the window so both sides are visible.
            "center_index": gap_index + bars // 5,
        }
    )

    abnormal = pd.read_csv(store.paths.abnormal)
    worst = abnormal.sort_values("range_pct", ascending=False).iloc[0]
    abnormal_ts = pd.Timestamp(worst["timestamp"])
    abnormal_index = int(timestamps.searchsorted(abnormal_ts))
    selections.append(
        {
            "id": "08_abnormal_candle",
            "title": "Abnormal Candle",
            "reason": (
                f"Largest range/close in the validation table: "
                f"{float(worst['range_pct']):.2f}% at {abnormal_ts.isoformat()}."
            ),
            "center_index": abnormal_index,
        }
    )

    rng = np.random.default_rng(20261203)
    for offset, year in enumerate((2011, 2018, 2024), start=9):
        year_start = int(timestamps.searchsorted(pd.Timestamp(f"{year}-01-01", tz="UTC")))
        year_end = int(timestamps.searchsorted(pd.Timestamp(f"{year + 1}-01-01", tz="UTC")))
        year_end = min(year_end, total)
        low = year_start + bars // 2
        high = max(low + 1, year_end - bars // 2)
        index = int(rng.integers(low, high))
        selections.append(
            {
                "id": f"{offset:02d}_random_{year}",
                "title": f"Random Window {year}",
                "reason": (
                    f"Deterministically random window from {year} "
                    f"(seed 20261203, draw {offset - 8})."
                ),
                "center_index": index,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "enriched": str(store.paths.enriched),
            "swings": str(store.paths.swings),
            "rows": store.total_rows,
            "available_start": store.available_start.isoformat(),
            "available_end": store.available_end.isoformat(),
            "enriched_sha256": store.file_sha256(store.paths.enriched),
            "swings_sha256": store.file_sha256(store.paths.swings),
        },
        "window_bars": bars,
        "examples": [],
    }

    for item in selections:
        start_index, end_index = _bounds(int(item["center_index"]), total, bars)
        window = store.query_window(
            timestamps.iloc[start_index], timestamps.iloc[end_index]
        )
        title = f"{item['title']} · {window.start:%Y-%m-%d %H:%M} UTC"
        subtitle = str(item["reason"])
        figure = build_figure(
            window,
            FigureOptions(),
            title=f"{title}<br><sup>{subtitle}</sup>",
        )
        html_path = output_dir / f"{item['id']}.html"
        figure.write_html(
            str(html_path),
            include_plotlyjs="directory",
            config=PLOTLY_CONFIG,
            full_html=True,
        )
        summary = _window_summary(window)
        entry = {
            **item,
            **summary,
            "html": html_path.name,
            "sha256": _sha256(html_path),
        }
        manifest["examples"].append(entry)
        print(
            f"{html_path.name}: {summary['candles']:,} candles, "
            f"{summary['confirmed_swings']:,} swings, {subtitle}"
        )

    plotly_js = output_dir / "plotly.min.js"
    if not plotly_js.is_file():
        from plotly.offline import get_plotlyjs

        plotly_js.write_text(get_plotlyjs(), encoding="utf-8")

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    readme = output_dir / "README.md"
    readme.write_text(
        "# BONZO visualization examples\n\n"
        "Open any `*.html` file in a browser. The files are offline and use the "
        "`plotly.min.js` copy in this folder, so keep the folder together.\n\n"
        "`manifest.json` records the exact selection reason, UTC range, candle "
        "count, swing/trend summary and SHA-256 for every chart.\n\n"
        "These windows are inspection aids, not a claim that the algorithm is "
        "correct. See `BONZO/reports/market_structure_visualization_guide.md`.\n",
        encoding="utf-8",
    )
    print(f"Wrote {manifest_path} and {len(manifest['examples'])} chart files")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT),
        help="directory for HTML charts and manifest",
    )
    parser.add_argument("--bars", type=int, default=500, help="candles per example")
    args = parser.parse_args(argv)
    if args.bars < 50:
        parser.error("--bars must be at least 50")
    generate(Path(args.output_dir), args.bars)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
