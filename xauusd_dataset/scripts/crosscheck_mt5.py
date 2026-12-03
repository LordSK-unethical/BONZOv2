"""Cross-validate Dukascopy XAUUSD M5 against the WinProfx MT5 feed.

The two feeds are never merged. This script resolves the MT5 server-time offset
per day (broker server time follows DST: UTC+3 summer, UTC+2 winter) and
quantifies price differences on matching timestamps, documenting that broker
feeds differ.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import common as C

MT5_CSV = C.ROOT / "raw" / "mt5" / "xauusd_m5_winprofx.csv.gz"
OUT_JSON = C.VALIDATION_DIR / "mt5_crosscheck.json"
OUT_MONTHLY = C.VALIDATION_DIR / "mt5_crosscheck_monthly.csv"
OUT_OFFSETS = C.VALIDATION_DIR / "mt5_offset_schedule.csv"

CANDIDATE_OFFSETS = range(0, 6)
MIN_DAY_MATCHES = 50
MAX_GOOD_MEDIAN = 1.0  # USD; above this a day is treated as ambiguous


def lookup(ts_query: np.ndarray, ts_ref: np.ndarray, close_ref: np.ndarray):
    """Exact timestamp join via binary search."""
    idx = np.searchsorted(ts_ref, ts_query)
    idx_clipped = np.clip(idx, 0, len(ts_ref) - 1)
    valid = (idx < len(ts_ref)) & (ts_ref[idx_clipped] == ts_query)
    return idx_clipped, valid


def main() -> int:
    table = pq.read_table(C.PROCESSED_DIR / "xauusd_m5.parquet", columns=["timestamp", "close"])
    ts_ref = table["timestamp"].cast(pa.int64()).to_numpy()
    close_ref = table["close"].to_numpy()

    mt5 = pd.read_csv(MT5_CSV, compression="gzip")
    mt5["ts_ms"] = pd.to_datetime(mt5["server_time"], utc=True).map(
        lambda x: int(x.timestamp() * 1000)
    )
    mt5["date"] = pd.to_datetime(mt5["ts_ms"], unit="ms", utc=True).dt.date

    ts0 = mt5["ts_ms"].to_numpy()
    close_m = mt5["close"].to_numpy()
    day_code, _ = pd.factorize(mt5["date"])

    # Per-day best offset: minimises median absolute close difference.
    day_offsets: dict[int, int] = {}
    day_stats: list[dict] = []
    for code in range(day_code.max() + 1):
        mask = day_code == code
        q_ts = ts0[mask]
        q_close = close_m[mask]
        best = None
        for hours in CANDIDATE_OFFSETS:
            idx, valid = lookup(q_ts - hours * 3_600_000, ts_ref, close_ref)
            if valid.sum() < MIN_DAY_MATCHES:
                continue
            med = float(np.median(np.abs(q_close[valid] - close_ref[idx[valid]])))
            if best is None or med < best[1]:
                best = (hours, med)
        if best is None:
            continue
        day_offsets[code] = best[0]
        day_stats.append(
            {
                "date": mt5.loc[mask, "date"].iloc[0],
                "offset_hours": best[0],
                "median_abs_diff_usd": round(best[1], 4),
                "bars": int(mask.sum()),
            }
        )

    # Smooth ambiguous days back to the previous established offset.
    ordered_days = sorted({int(c) for c in day_code})
    fallback = max(set(day_offsets.values()), key=list(day_offsets.values()).count)
    resolved: dict[int, int] = {}
    last = fallback
    for code, day in zip(range(day_code.max() + 1), ordered_days):
        off = day_offsets.get(day, last)
        med = next(
            (s["median_abs_diff_usd"] for s in day_stats if s["date"] == mt5.loc[day_code == day, "date"].iloc[0]),
            0.0,
        )
        if off in day_offsets.values() and med <= MAX_GOOD_MEDIAN:
            last = off
        resolved[day] = last

    mt5["offset_hours"] = day_code
    mt5["offset_hours"] = mt5["offset_hours"].map(resolved)
    ts_aligned = mt5["ts_ms"].to_numpy() - mt5["offset_hours"].to_numpy() * 3_600_000

    idx, valid = lookup(ts_aligned, ts_ref, close_ref)
    merged = pd.DataFrame(
        {
            "ts": ts_aligned[valid],
            "mt5_close": close_m[valid],
            "duka_close": close_ref[idx[valid]],
            "offset_hours": mt5["offset_hours"].to_numpy()[valid],
        }
    ).sort_values("ts")

    diff = merged["mt5_close"] - merged["duka_close"]
    bps = diff / merged["duka_close"] * 10_000
    ts_dt = pd.to_datetime(merged["ts"], unit="ms", utc=True)

    monthly = (
        pd.DataFrame(
            {"month": ts_dt.dt.strftime("%Y-%m"), "diff_usd": diff, "diff_bps": bps}
        )
        .groupby("month")
        .agg(
            bars=("diff_bps", "size"),
            mean_diff_usd=("diff_usd", "mean"),
            mean_diff_bps=("diff_bps", "mean"),
            p95_abs_bps=("diff_bps", lambda s: np.percentile(np.abs(s), 95)),
        )
        .reset_index()
    )
    monthly.to_csv(OUT_MONTHLY, index=False)

    # Compress the per-day offset schedule into contiguous segments.
    sched = pd.DataFrame(day_stats).sort_values("date")
    sched["offset_hours"] = sched["date"].map(
        {mt5.loc[day_code == code, "date"].iloc[0]: off for code, off in resolved.items()}
    )
    segments = []
    for _, row in sched.iterrows():
        if segments and segments[-1]["offset_hours"] == row["offset_hours"]:
            segments[-1]["to"] = row["date"]
            segments[-1]["days"] += 1
        else:
            segments.append(
                {
                    "from": row["date"],
                    "to": row["date"],
                    "offset_hours": int(row["offset_hours"]),
                    "days": 1,
                }
            )
    pd.DataFrame(segments).to_csv(OUT_OFFSETS, index=False)

    mode_offset = int(merged["offset_hours"].mode().iloc[0])
    result = {
        "mt5_source": "WinProfx-Live / MetaTrader 5",
        "dukascopy_source": "Dukascopy Bank freeserv (BID)",
        "server_time_offset_hours_mode": mode_offset,
        "offset_schedule": [
            {**s, "from": str(s["from"]), "to": str(s["to"])} for s in segments
        ],
        "mt5_bars_total": int(len(mt5)),
        "overlapping_bars": int(len(merged)),
        "overlap_first": ts_dt.iloc[0].isoformat(),
        "overlap_last": ts_dt.iloc[-1].isoformat(),
        "price_diff_usd": {
            "mean": float(diff.mean()),
            "median": float(diff.median()),
            "std": float(diff.std()),
            "p95_abs": float(np.percentile(np.abs(diff), 95)),
            "max_abs": float(np.abs(diff).max()),
        },
        "price_diff_bps": {
            "mean": float(bps.mean()),
            "median": float(bps.median()),
            "p95_abs": float(np.percentile(np.abs(bps), 95)),
            "max_abs": float(np.abs(bps).max()),
        },
        "correlation_closes": float(merged["mt5_close"].corr(merged["duka_close"])),
        "note": (
            "Broker feeds are not identical. Differences come from liquidity "
            "providers, markup and server timestamps. The MT5 feed is used only "
            "for cross-validation and is not merged into the dataset."
        ),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
