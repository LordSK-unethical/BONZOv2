"""Stage 6b - validation, gap analysis and audit artefacts.

Reads processed/xauusd_m5.parquet and performs batch vectorised checks. Nothing
is deleted: violations, jumps, abnormal ranges and gaps are written to
validation/ and summarised in validation/quality_report.md.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import common as C

PARQUET = C.PROCESSED_DIR / "xauusd_m5.parquet"
OUT = C.VALIDATION_DIR
BAR_MIN = 5


def md_table(df: pd.DataFrame, cols: list[str] | None = None, max_rows: int = 15) -> str:
    df = df if cols is None else df[cols]
    if len(df) > max_rows:
        df = df.head(max_rows)
    header = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = [
        "| " + " | ".join("" if pd.isna(x) else str(x) for x in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join([header, sep, *body])


def classify_gap(prev: pd.Timestamp, nxt: pd.Timestamp, gap_min: float) -> str:
    # A Saturday between the two candles means the Friday-close/Sunday-open break.
    d = prev.date() + timedelta(days=1)
    crosses_saturday = False
    while d < nxt.date():
        if d.weekday() == 5:
            crosses_saturday = True
            break
        d += timedelta(days=1)
    if crosses_saturday or (gap_min >= 20 * 60 and prev.weekday() == 4):
        return "weekend"
    if gap_min >= 3 * 60:
        return "holiday_or_suspension"
    if gap_min >= 55:
        return "daily_session_break"
    if gap_min >= 30:
        return "unexpected_gap"
    return "intraday_thin"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(PARQUET)
    ts = table["timestamp"].cast(pa.int64()).to_numpy()
    o = table["open"].to_numpy()
    h = table["high"].to_numpy()
    l = table["low"].to_numpy()
    c = table["close"].to_numpy()
    v = table["volume"].to_numpy()
    n = len(ts)
    ts_dt = pd.to_datetime(ts, unit="ms", utc=True)

    tol = 1e-9
    checks = {
        "null_cells": int(sum(table[name].null_count for name in table.column_names)),
        "non_finite_prices": int((~np.isfinite(o) | ~np.isfinite(h) | ~np.isfinite(l) | ~np.isfinite(c)).sum()),
        "non_finite_volume": int((~np.isfinite(v)).sum()),
        "non_positive_prices": int(((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)).sum()),
        "negative_volume": int((v < 0).sum()),
        "high_below_open": int((h < o - tol).sum()),
        "high_below_close": int((h < c - tol).sum()),
        "low_above_open": int((l > o + tol).sum()),
        "low_above_close": int((l > c + tol).sum()),
        "high_below_low": int((h < l - tol).sum()),
        "off_grid_timestamps": int((ts % C.BAR_MS != 0).sum()),
        "duplicate_timestamps": int(len(ts) - len(np.unique(ts))),
        "ordering_violations": int((np.diff(ts) <= 0).sum()),
        "zero_range_candles": int(((h == l) & (o == c) & (h == o)).sum()),
    }

    ohlc_bad = (
        (h < np.maximum(o, c) - tol)
        | (l > np.minimum(o, c) + tol)
        | (h < l - tol)
        | (o <= 0)
        | (h <= 0)
        | (l <= 0)
        | (c <= 0)
        | (v < 0)
        | (~np.isfinite(o))
        | (~np.isfinite(h))
        | (~np.isfinite(l))
        | (~np.isfinite(c))
        | (~np.isfinite(v))
    )

    # ---------------------------------------------------------------- gaps
    gap_mask = np.diff(ts) > C.BAR_MS
    gap_pos = np.flatnonzero(gap_mask)
    gaps = pd.DataFrame(
        {
            "from": ts_dt[gap_pos],
            "to": ts_dt[gap_pos + 1],
            "gap_minutes": (ts[gap_pos + 1] - ts[gap_pos]) / 60000.0,
            "prev_close": c[gap_pos],
            "next_open": o[gap_pos + 1],
        }
    )
    if len(gaps):
        gaps["class"] = [
            classify_gap(r["from"], r["to"], r["gap_minutes"])
            for _, r in gaps.iterrows()
        ]
        gaps["weekday_from"] = gaps["from"].dt.day_name()
    gaps.to_csv(OUT / "gaps.csv", index=False)

    if len(gaps):
        gap_summary = (
            gaps.groupby("class")
            .agg(gaps=("gap_minutes", "size"), total_hours=("gap_minutes", lambda s: s.sum() / 60), max_hours=("gap_minutes", lambda s: s.max() / 60))
            .reset_index()
            .sort_values("total_hours", ascending=False)
        )
    else:
        gap_summary = pd.DataFrame(columns=["class", "gaps", "total_hours", "max_hours"])
    gap_summary.to_csv(OUT / "gap_summary.csv", index=False)

    # ------------------------------------------------------------- jumps
    consec = np.diff(ts) == C.BAR_MS
    ret = np.full(n, np.nan)
    idx = np.flatnonzero(consec) + 1
    ret[idx] = np.log(c[idx] / c[idx - 1])
    valid = np.isfinite(ret)
    med = float(np.nanmedian(ret[valid]))
    mad = float(np.nanmedian(np.abs(ret[valid] - med)))
    sigma = 1.4826 * mad if mad > 0 else float(np.nanstd(ret[valid]))
    z = (ret - med) / sigma
    jump_mask = (np.abs(z) > 8) | (np.abs(ret) > 0.02)
    jump_pos = np.flatnonzero(jump_mask)
    jumps = pd.DataFrame(
        {
            "timestamp": ts_dt[jump_pos],
            "prev_close": c[jump_pos - 1],
            "close": c[jump_pos],
            "return_pct": ret[jump_pos] * 100,
            "robust_z": z[jump_pos],
            "gap_minutes": (ts[jump_pos] - ts[jump_pos - 1]) / 60000.0,
        }
    ).sort_values("return_pct", key=np.abs, ascending=False)
    jumps.to_csv(OUT / "jumps.csv", index=False)

    # ------------------------------------------------- abnormal ranges
    rel_range = (h - l) / c
    p999 = float(np.quantile(rel_range, 0.999))
    range_mask = rel_range > max(p999, 0.01)
    range_pos = np.flatnonzero(range_mask)
    ranges = pd.DataFrame(
        {
            "timestamp": ts_dt[range_pos],
            "open": o[range_pos],
            "high": h[range_pos],
            "low": l[range_pos],
            "close": c[range_pos],
            "range_pct": rel_range[range_pos] * 100,
            "volume": v[range_pos],
        }
    ).sort_values("range_pct", ascending=False)
    ranges.to_csv(OUT / "abnormal_ranges.csv", index=False)

    # -------------------------------------------------- per-day coverage
    daily = pd.DataFrame({"date": ts_dt.date, "ts": ts})
    daily_cov = daily.groupby("date").size().rename("candles").reset_index()
    daily_cov["date"] = pd.to_datetime(daily_cov["date"])
    daily_cov["weekday"] = daily_cov["date"].dt.day_name()
    weekday_median = daily_cov.groupby("weekday")["candles"].median()
    daily_cov["expected_median"] = daily_cov["weekday"].map(weekday_median)
    daily_cov["ratio_to_median"] = daily_cov["candles"] / daily_cov["expected_median"]
    daily_cov["below_50pct"] = daily_cov["ratio_to_median"] < 0.5
    daily_cov.to_csv(OUT / "daily_coverage.csv", index=False)

    # ------------------------------------------------------- per-year stats
    per_year = (
        pd.DataFrame({"year": ts_dt.year, "close": c, "volume": v, "range": rel_range})
        .groupby("year")
        .agg(
            candles=("close", "size"),
            first_close=("close", "first"),
            last_close=("close", "last"),
            min_close=("close", "min"),
            max_close=("close", "max"),
            mean_volume=("volume", "mean"),
            mean_range_pct=("range", lambda s: s.mean() * 100),
        )
        .reset_index()
    )
    days_per_year = (
        pd.DataFrame({"year": ts_dt.year, "date": ts_dt.date})
        .groupby("year")["date"]
        .nunique()
    )
    per_year["days_covered"] = per_year["year"].map(days_per_year)
    per_year.to_csv(OUT / "yearly_stats.csv", index=False)

    # ------------------------------------------------------- flagged rows
    flagged = ohlc_bad | jump_mask | range_mask
    flags = np.full(n, "", dtype=object)
    flags[ohlc_bad] = "ohlc"
    flags[jump_mask & (flags == "")] = "jump"
    flags[range_mask & (flags == "")] = "range"
    flags[jump_mask & (flags != "jump")] += ";jump"
    flags[range_mask & (flags != "range")] += ";range"
    flag_table = pa.table(
        {
            "timestamp": table["timestamp"].filter(pa.array(flagged)),
            "open": pa.array(o[flagged]),
            "high": pa.array(h[flagged]),
            "low": pa.array(l[flagged]),
            "close": pa.array(c[flagged]),
            "volume": pa.array(v[flagged]),
            "flags": pa.array(flags[flagged]),
        }
    )
    pq.write_table(flag_table, OUT / "flagged_rows.parquet", compression="snappy")

    summary = {
        "validated_at": C.utcnow().isoformat(),
        "rows": n,
        "first_timestamp": ts_dt[0].isoformat(),
        "last_timestamp": ts_dt[-1].isoformat(),
        "span_days": round((ts[-1] - ts[0]) / 86400000, 1),
        "checks": checks,
        "rows_with_ohlc_violation": int(ohlc_bad.sum()),
        "gap_count": int(len(gaps)),
        "gaps_by_class": {str(k): int(vv) for k, vv in gap_summary.set_index("class")["gaps"].items()} if len(gap_summary) else {},
        "jump_count": int(jump_mask.sum()),
        "jump_sigma_log_return": sigma,
        "abnormal_range_count": int(range_mask.sum()),
        "range_p999_pct": p999 * 100,
        "rows_flagged": int(flagged.sum()),
        "days_covered": int(daily_cov.shape[0]),
        "saturday_candles": int((ts_dt.day_of_week == 5).sum()),
        "weekday_medians": {str(k): float(vv) for k, vv in weekday_median.items()},
        "price_min": float(c.min()),
        "price_max": float(c.max()),
        "volume_total": float(v.sum()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ----------------------------------------------------------- report
    lines = [
        "# XAUUSD M5 - Data Quality & Integrity Report",
        "",
        f"Generated: {summary['validated_at']}  ",
        f"Dataset: `processed/xauusd_m5.parquet`  ",
        f"Rows: **{n:,}**  |  Coverage: **{ts_dt[0]:%Y-%m-%d} -> {ts_dt[-1]:%Y-%m-%d}** "
        f"({summary['span_days']:,.0f} days)",
        "",
        "## 1. OHLC / field checks",
        "",
        md_table(
            pd.DataFrame(
                [{"check": k, "violations": vv} for k, vv in checks.items()]
            ),
            max_rows=50,
        ),
        "",
        "All violations are exported, never deleted. A zero count means the check passed.",
        "",
        "## 2. Missing intervals (gaps > 1 bar)",
        "",
        f"Total gaps: **{len(gaps):,}**. Weekend gaps are genuine market closures; "
        "intraday gaps are flagged for review and preserved.",
        "",
        md_table(gap_summary, max_rows=20) if len(gap_summary) else "_No gaps._",
        "",
        "Largest intraday gaps (excluding weekend):",
        "",
    ]
    intraday = gaps[gaps["class"] != "weekend"].sort_values("gap_minutes", ascending=False) if len(gaps) else gaps
    if len(intraday):
        lines.append(
            md_table(
                intraday.assign(
                    gap_hours=(intraday["gap_minutes"] / 60).round(2),
                    from_=intraday["from"].dt.strftime("%Y-%m-%d %H:%M"),
                    to_=intraday["to"].dt.strftime("%Y-%m-%d %H:%M"),
                )[["from_", "to_", "gap_hours", "class"]],
                max_rows=15,
            )
        )
    else:
        lines.append("_None._")

    lines += [
        "",
        "## 3. Suspicious price jumps",
        "",
        f"Robust log-return sigma: **{sigma:.6f}**. Flag rule: |robust z| > 8 or |return| > 2%. "
        f"Flagged: **{jump_mask.sum():,}**.",
        "",
    ]
    if len(jumps):
        lines.append(
            md_table(
                jumps.assign(
                    timestamp_=jumps["timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
                    return_pct=jumps["return_pct"].round(3),
                    robust_z=jumps["robust_z"].round(2),
                )[["timestamp_", "prev_close", "close", "return_pct", "robust_z"]],
                max_rows=15,
            )
        )
    else:
        lines.append("_None._")

    lines += [
        "",
        "## 4. Abnormal candle ranges",
        "",
        f"99.9th percentile range: **{p999 * 100:.3f}%** of close. Flagged: **{range_mask.sum():,}**.",
        "",
    ]
    if len(ranges):
        lines.append(
            md_table(
                ranges.assign(
                    timestamp_=ranges["timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
                    range_pct=ranges["range_pct"].round(3),
                )[["timestamp_", "open", "high", "low", "close", "range_pct"]],
                max_rows=15,
            )
        )

    lines += [
        "",
        "## 5. Per-year coverage",
        "",
        md_table(
            per_year.assign(
                first_close=per_year["first_close"].round(2),
                last_close=per_year["last_close"].round(2),
                min_close=per_year["min_close"].round(2),
                max_close=per_year["max_close"].round(2),
                mean_volume=per_year["mean_volume"].round(4),
                mean_range_pct=per_year["mean_range_pct"].round(3),
            ),
            max_rows=40,
        ),
        "",
        "## 6. Daily coverage anomalies",
        "",
        f"Days with < 50% of the median candle count for that weekday: "
        f"**{int(daily_cov['below_50pct'].sum()):,}** of {len(daily_cov):,}. "
        "These are holidays, early closes or thin early-era sessions; all rows are preserved.",
        "",
        md_table(
            daily_cov[daily_cov["below_50pct"]]
            .assign(date_=daily_cov["date"].dt.strftime("%Y-%m-%d"), ratio=daily_cov["ratio_to_median"].round(2))
            [["date_", "weekday", "candles", "expected_median", "ratio"]],
            max_rows=20,
        ),
        "",
        "## 7. Artefacts",
        "",
        "- `validation/gaps.csv` - every gap > 5 minutes with class",
        "- `validation/jumps.csv` - every flagged return",
        "- `validation/abnormal_ranges.csv` - every flagged wide candle",
        "- `validation/flagged_rows.parquet` - row-level flags",
        "- `validation/daily_coverage.csv`, `validation/yearly_stats.csv`",
        "",
    ]
    (OUT / "quality_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
