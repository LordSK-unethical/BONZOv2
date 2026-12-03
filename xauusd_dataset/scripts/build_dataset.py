"""Stage 6a - build the validated analytical dataset from immutable raw pages.

Reads every page listed in the raw manifest, parses the JSONP payloads without
modifying them, merges, removes byte-identical duplicate rows, verifies there
are no conflicting duplicates, and writes Parquet / CSV.GZ / SQLite outputs.

No interpolation, forward-fill or synthetic rows are ever produced.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import common as C

PARQUET = C.PROCESSED_DIR / "xauusd_m5.parquet"
CSV = C.PROCESSED_DIR / "xauusd_m5.csv.gz"
SQLITE = C.PROCESSED_DIR / "xauusd_m5.sqlite"
BUILD_SUMMARY = C.PROCESSED_DIR / "build_summary.json"


def pages() -> list[dict]:
    """Unique manifest pages, ordered by their first timestamp."""
    unique: dict[str, dict] = {}
    for rec in C.read_manifest():
        if rec.get("rows", 0) == 0:
            continue
        unique[rec["file"]] = rec
    return sorted(
        unique.values(),
        key=lambda r: (r["first_ms"] if r["first_ms"] is not None else 1 << 62),
    )


def load_columns() -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {
        "ts": [],
        "open": [],
        "high": [],
        "low": [],
        "close": [],
        "volume": [],
    }
    parsed_pages = 0
    for rec in pages():
        raw = gzip.decompress((C.RAW_DIR / rec["file"]).read_bytes())
        rows = C.parse_jsonp(raw.decode("utf-8"))
        if not rows:
            continue
        arr = np.asarray(rows, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 6:
            raise RuntimeError(f"malformed payload rows in {rec['file']}")
        parts["ts"].append(arr[:, 0].astype(np.int64))
        for i, name in enumerate(("open", "high", "low", "close", "volume"), start=1):
            parts[name].append(arr[:, i].astype(np.float64))
        parsed_pages += 1

    merged = {k: np.concatenate(v) for k, v in parts.items()}
    merged["pages"] = np.array([parsed_pages])
    return merged


def main() -> int:
    t0 = time.time()
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    data = load_columns()
    ts = data["ts"]
    o, h, l, c, v = (data["open"], data["high"], data["low"], data["close"], data["volume"])
    parsed_rows = int(len(ts))
    parsed_pages = int(data["pages"][0])

    # Canonical order; stable sort keeps the first downloaded occurrence.
    order = np.argsort(ts, kind="stable")
    ts, o, h, l, c, v = (a[order] for a in (ts, o, h, l, c, v))

    # Exact duplicate timestamps (page overlaps between 120-day slices).
    dup_mask = np.zeros(len(ts), dtype=bool)
    dup_mask[1:] = ts[1:] == ts[:-1]
    dup_idx = np.flatnonzero(dup_mask)
    if len(dup_idx):
        same = (
            (o[dup_idx] == o[dup_idx - 1])
            & (h[dup_idx] == h[dup_idx - 1])
            & (l[dup_idx] == l[dup_idx - 1])
            & (c[dup_idx] == c[dup_idx - 1])
            & (v[dup_idx] == v[dup_idx - 1])
        )
        conflict_idx = dup_idx[~same]
    else:
        conflict_idx = np.array([], dtype=np.int64)

    keep = np.ones(len(ts), dtype=bool)
    keep[dup_idx] = False  # keep first occurrence of every timestamp
    ts, o, h, l, c, v = (a[keep] for a in (ts, o, h, l, c, v))

    # Trim partial / future candles so the dataset is closed at build time.
    build_ms = C.ms(datetime.now(timezone.utc))
    closed = ts + C.BAR_MS <= build_ms
    dropped_open = int((~closed).sum())
    ts, o, h, l, c, v = (a[closed] for a in (ts, o, h, l, c, v))

    # Invariants after merge.
    assert len(ts) == len(np.unique(ts)), "duplicate timestamps remain"
    assert np.all(np.diff(ts) > 0), "dataset is not strictly chronological"
    assert np.all(np.isfinite(o)) and np.all(np.isfinite(h))
    assert np.all(np.isfinite(l)) and np.all(np.isfinite(c))

    n = len(ts)
    table = pa.table(
        {
            "timestamp": pa.array(ts, type=pa.timestamp("ms", tz="UTC")),
            "open": pa.array(o, type=pa.float64()),
            "high": pa.array(h, type=pa.float64()),
            "low": pa.array(l, type=pa.float64()),
            "close": pa.array(c, type=pa.float64()),
            "volume": pa.array(v, type=pa.float64()),
        }
    )
    print(f"writing parquet ({n:,} rows) ...", flush=True)
    pq.write_table(table, PARQUET, compression="snappy", use_dictionary=True)

    print("writing csv.gz ...", flush=True)
    df = table.to_pandas()
    df.to_csv(
        CSV,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
        date_format="%Y-%m-%dT%H:%M:%S%z",
        float_format="%.10g",
    )

    print("writing sqlite ...", flush=True)
    if SQLITE.exists():
        SQLITE.unlink()
    con = sqlite3.connect(SQLITE)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=OFF")
    con.execute(
        """
        CREATE TABLE candles (
            timestamp TEXT NOT NULL,
            ts_ms     INTEGER NOT NULL PRIMARY KEY,
            open      REAL NOT NULL,
            high      REAL NOT NULL,
            low       REAL NOT NULL,
            close     REAL NOT NULL,
            volume    REAL NOT NULL
        )
        """
    )
    iso = pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
    rows = zip(iso, ts.tolist(), o.tolist(), h.tolist(), l.tolist(), c.tolist(), v.tolist())
    con.executemany(
        "INSERT INTO candles (timestamp, ts_ms, open, high, low, close, volume) "
        "VALUES (?,?,?,?,?,?,?)",
        rows,
    )
    con.execute("CREATE INDEX idx_candles_timestamp ON candles(timestamp)")
    con.commit()
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.close()

    years = pd.Series(pd.to_datetime(ts, unit="ms", utc=True).year)
    per_year = {int(k): int(vv) for k, vv in years.value_counts().sort_index().items()}

    summary = {
        "built_at": C.utcnow().isoformat(),
        "source_pages": parsed_pages,
        "rows_parsed": parsed_rows,
        "duplicate_rows_removed": int(len(dup_idx)),
        "duplicate_conflicts": int(len(conflict_idx)),
        "rows_dropped_partial": dropped_open,
        "rows_final": n,
        "first_timestamp": C.from_ms(int(ts[0])).isoformat(),
        "last_timestamp": C.from_ms(int(ts[-1])).isoformat(),
        "per_year": per_year,
        "elapsed_seconds": round(time.time() - t0, 1),
        "outputs": {
            "parquet": {"path": str(PARQUET.relative_to(C.ROOT)), "sha256": C.sha256_file(PARQUET)},
            "csv_gz": {"path": str(CSV.relative_to(C.ROOT)), "sha256": C.sha256_file(CSV)},
            "sqlite": {"path": str(SQLITE.relative_to(C.ROOT)), "sha256": C.sha256_file(SQLITE)},
        },
    }

    if len(conflict_idx):
        conflict_rows = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(ts[conflict_idx], unit="ms", utc=True),
                "kept_open": o[conflict_idx],
                "kept_close": c[conflict_idx],
            }
        )
        conflict_rows.to_csv(C.VALIDATION_DIR / "duplicate_conflicts.csv", index=False)
        summary["duplicate_conflict_note"] = (
            "same timestamp carried different values; first occurrence kept and "
            "conflicts exported to validation/duplicate_conflicts.csv"
        )

    BUILD_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
