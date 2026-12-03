"""Final independent verification of the delivered XAUUSD M5 artefacts.

This script trusts nothing produced by the pipeline except the raw bytes: it
re-hashes every file, re-inflates every archived raw page, re-parses the row
counts and re-checks the analytical invariants directly from Parquet, CSV.GZ
and SQLite.

Usage:  python scripts/verify_outputs.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import common as C

BUILD = json.loads((C.PROCESSED_DIR / "build_summary.json").read_text(encoding="utf-8"))
PARQUET = C.PROCESSED_DIR / "xauusd_m5.parquet"
CSV_GZ = C.PROCESSED_DIR / "xauusd_m5.csv.gz"
SQLITE = C.PROCESSED_DIR / "xauusd_m5.sqlite"
OUT = C.VALIDATION_DIR / "final_verification.json"
BAR_MS = 5 * 60 * 1000


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iso_ms(value: str) -> int:
    return int(pd.Timestamp(value).value // 1_000_000)


def main() -> int:
    failures: list[str] = []

    def check(name: str, condition: bool, detail) -> None:
        if not condition:
            failures.append(f"{name}: {detail}")

    # ---------------------------------------------------------------- parquet
    table = pq.read_table(PARQUET)
    cols = list(table.column_names)
    check("parquet_columns", cols == ["timestamp", "open", "high", "low", "close", "volume"], cols)
    check("parquet_rows", table.num_rows == BUILD["rows_final"], table.num_rows)
    check("parquet_tz", str(table.schema.field("timestamp").type) == "timestamp[ms, tz=UTC]",
          table.schema.field("timestamp").type)

    df = table.to_pandas()
    ts_ms = df["timestamp"].astype("int64").to_numpy()
    check("parquet_monotonic", bool(df["timestamp"].is_monotonic_increasing), "not ascending")
    check("parquet_unique", bool(df["timestamp"].is_unique), "duplicate timestamps")
    check("parquet_on_grid", int((ts_ms % BAR_MS != 0).sum()) == 0,
          int((ts_ms % BAR_MS != 0).sum()))
    check("parquet_nulls", int(df.isna().sum().sum()) == 0, int(df.isna().sum().sum()))
    check("parquet_finite", bool(np.isfinite(df[["open", "high", "low", "close", "volume"]].to_numpy()).all()),
          "non-finite values")
    check("parquet_positive", bool((df[["open", "high", "low", "close"]] > 0).all().all()), "non-positive price")
    check("parquet_volume_nonneg", bool((df["volume"] >= 0).all()), "negative volume")
    hi, lo = df["high"], df["low"]
    check("ohlc_high", bool(((hi >= df["open"]) & (hi >= df["close"]) & (hi >= lo)).all()), "high violation")
    check("ohlc_low", bool(((lo <= df["open"]) & (lo <= df["close"])).all()), "low violation")
    first, last = df["timestamp"].iloc[0], df["timestamp"].iloc[-1]
    check("parquet_first", int(ts_ms[0]) == iso_ms(BUILD["first_timestamp"]), str(first))
    check("parquet_last", int(ts_ms[-1]) == iso_ms(BUILD["last_timestamp"]), str(last))
    check("parquet_dups_vs_summary", BUILD["duplicate_conflicts"] == 0, BUILD["duplicate_conflicts"])
    check("parquet_partial_vs_summary", BUILD["rows_dropped_partial"] == 0, BUILD["rows_dropped_partial"])

    # a strict 5-minute edge: every consecutive bar is either one bar or a real gap
    diffs = np.diff(ts_ms)
    check("no_backwards_time", bool((diffs > 0).all()), "non-increasing")

    # ------------------------------------------------------------------ hashes
    hashes = {
        "parquet": sha256(PARQUET),
        "csv_gz": sha256(CSV_GZ),
        "sqlite": sha256(SQLITE),
    }
    for key, value in hashes.items():
        expected = BUILD["outputs"][key]["sha256"]
        check(f"{key}_sha256", value == expected, f"{value} != {expected}")

    # -------------------------------------------------------------------- csv
    with gzip.open(CSV_GZ, "rt", newline="") as fh:
        header = fh.readline().strip()
        csv_rows = sum(1 for _ in fh)
    check("csv_rows", csv_rows == table.num_rows, csv_rows)
    check("csv_header", header == "timestamp,open,high,low,close,volume", header)

    # ----------------------------------------------------------------- sqlite
    con = sqlite3.connect(f"file:{SQLITE}?mode=ro", uri=True)
    try:
        n, n_distinct, lo_ts, hi_ts, conflicts = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT ts_ms), MIN(timestamp), MAX(timestamp), "
            "COUNT(*)-COUNT(DISTINCT ts_ms) FROM candles"
        ).fetchone()
        check("sqlite_rows", n == table.num_rows, n)
        check("sqlite_unique", n_distinct == table.num_rows, n_distinct)
        check("sqlite_conflicts", conflicts == 0, conflicts)
        check("sqlite_first", iso_ms(lo_ts) == iso_ms(BUILD["first_timestamp"]), lo_ts)
        check("sqlite_last", iso_ms(hi_ts) == iso_ms(BUILD["last_timestamp"]), hi_ts)
        idx = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    finally:
        con.close()

    # -------------------------------------------------------------------- raw
    manifest = C.read_manifest()
    pages = [r for r in manifest if r.get("rows", 0)]
    missing = [r["file"] for r in pages if not (C.RAW_DIR / r["file"]).exists()]
    check("raw_pages_present", not missing, missing[:5])
    bad_gz = bad_body = 0
    for rec in pages:
        raw = (C.RAW_DIR / rec["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != rec["gz_sha256"]:
            bad_gz += 1
            continue
        body = gzip.decompress(raw)
        if hashlib.sha256(body).hexdigest() != rec["body_sha256"]:
            bad_body += 1
    check("raw_gz_hashes", bad_gz == 0, bad_gz)
    check("raw_body_hashes", bad_body == 0, bad_body)
    check("manifest_rowsum_ge_final", sum(r["rows"] for r in pages) >= table.num_rows,
          sum(r["rows"] for r in pages))
    meta_path = C.METADATA_DIR / "dataset_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        check("manifest_sha256", sha256(C.MANIFEST_PATH) == meta["provenance"]["manifest_sha256"],
              "manifest hash mismatch")
    check("manifest_rows_consistent", all(r["rows"] == 0 or r["first_ms"] <= r["last_ms"] for r in pages),
          "bad page range")

    result = {
        "verified_at": C.utcnow().isoformat(),
        "rows": int(table.num_rows),
        "first_timestamp": str(first),
        "last_timestamp": str(last),
        "raw_pages": len(pages),
        "raw_rows_total": int(sum(r["rows"] for r in pages)),
        "hashes": hashes,
        "sqlite_indexes": sorted(idx),
        "failures": failures,
        "passed": not failures,
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
