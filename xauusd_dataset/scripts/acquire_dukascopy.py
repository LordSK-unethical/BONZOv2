"""Stage 4/5 - acquire immutable raw Dukascopy XAU/USD M5 pages.

Downloads every candle from the first available date (2003-05-05) to the run
time, paging the public Dukascopy chart API. Each HTTP response body is stored
byte-for-byte (gzip) and recorded with SHA-256 hashes in manifest.jsonl.

The run is resumable: completed pages are never overwritten and slices are
skipped when the manifest says they are terminal.

Usage:
    python scripts/acquire_dukascopy.py [--workers 6] [--start 2003-04-01]
                                        [--end 2026-12-04T02:00:00]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import common as C

_print_lock = threading.Lock()
_counters = {"pages": 0, "rows": 0, "bytes": 0, "errors": 0}
_errors: list[str] = []


def log(message: str) -> None:
    with _print_lock:
        print(message, flush=True)


def existing_progress() -> dict[str, dict]:
    """Summarise manifest progress per slice (resume support)."""
    progress: dict[str, dict] = {}
    for rec in C.read_manifest():
        sid = rec["slice_id"]
        entry = progress.setdefault(
            sid, {"next_cursor_ms": rec["slice_start_ms"], "done": False}
        )
        if rec.get("terminal"):
            entry["done"] = True
        if rec["cursor_ms"] >= entry["next_cursor_ms"]:
            entry["next_cursor_ms"] = rec["next_cursor_ms"]
    return progress


def acquire_slice(
    sid: str,
    start: datetime,
    end: datetime,
    resume_cursor: int,
    done: bool,
) -> None:
    if done:
        log(f"[skip] {sid} already complete")
        return

    session = C.make_session()
    cursor = max(resume_cursor, C.ms(start))
    end_ms = C.ms(end)
    page_index = 0

    while cursor < end_ms:
        body, rows = C.fetch_page(session, cursor)
        rows = [r for r in rows if isinstance(r, list) and len(r) >= 6]

        if rows:
            last_ms = int(rows[-1][0])
            first_ms = int(rows[0][0])
        else:
            last_ms = first_ms = None

        rel_path = f"pages/{start.year}/{cursor}.jsonp.gz"
        target = C.RAW_DIR / rel_path
        gz = gzip.compress(body, compresslevel=9, mtime=0)

        if target.exists():
            existing = target.read_bytes()
            if existing != gz:
                raise RuntimeError(
                    f"immutable raw conflict for {rel_path}: existing file differs"
                )
        else:
            C.write_atomic(target, gz)

        next_cursor = (last_ms + 1) if last_ms is not None else cursor
        reached_end = last_ms is not None and last_ms >= end_ms - 1
        terminal = (
            not rows
            or last_ms is None
            or last_ms <= cursor
            or len(rows) < C.PAGE_LIMIT
            or reached_end
        )

        C.append_manifest(
            {
                "slice_id": sid,
                "slice_start_ms": C.ms(start),
                "slice_end_ms": end_ms,
                "page_index": page_index,
                "cursor_ms": cursor,
                "next_cursor_ms": next_cursor,
                "file": rel_path,
                "body_sha256": C.sha256_bytes(body),
                "gz_sha256": C.sha256_bytes(gz),
                "bytes": len(gz),
                "rows": len(rows),
                "first_ms": first_ms,
                "last_ms": last_ms,
                "fetched_at": C.utcnow().isoformat(),
                "terminal": terminal,
            }
        )

        with _print_lock:
            _counters["pages"] += 1
            _counters["rows"] += len(rows)
            _counters["bytes"] += len(gz)

        if terminal:
            break

        page_index += 1
        cursor = next_cursor
        time.sleep(0.02)  # be polite to the public endpoint

    log(
        f"[done] {sid} pages={page_index + 1} "
        f"rows={_counters['rows']:,} ({C.from_ms(max(cursor, C.ms(start))):%Y-%m-%d})"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--start", default=C.SCAN_START.date().isoformat())
    parser.add_argument("--end", default=None, help="ISO timestamp, default = now")
    parser.add_argument("--limit-slices", type=int, default=0)
    args = parser.parse_args()

    start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    end = (
        datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
        if args.end
        else C.utcnow()
    )

    C.PAGES_DIR.mkdir(parents=True, exist_ok=True)
    slices = C.build_slices(start, end)
    if args.limit_slices:
        slices = slices[: args.limit_slices]

    progress = existing_progress()
    # Completed slices are skipped, except the tail of the series: its data is
    # still growing, so it is re-fetched from the recorded cursor on every run.
    tail_cutoff = C.ms(end - timedelta(days=3))
    pending = [
        s
        for s in slices
        if not (
            progress.get(s[0], {}).get("done", False) and C.ms(s[2]) < tail_cutoff
        )
    ]

    print(
        f"{len(slices)} slices ({start:%Y-%m-%d} -> {end:%Y-%m-%d}), "
        f"{len(pending)} pending, workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for sid, s, e in pending:
            resume = progress.get(sid, {}).get("next_cursor_ms", C.ms(s))
            futures[pool.submit(acquire_slice, sid, s, e, resume, False)] = sid
        for fut in as_completed(futures):
            sid = futures[fut]
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                _errors.append(f"{sid}: {exc}")
                with _print_lock:
                    _counters["errors"] += 1
                log(f"[FAIL] {sid}: {exc}")

    elapsed = time.time() - t0
    summary = {
        "run_at": C.utcnow().isoformat(),
        "range": [start.isoformat(), end.isoformat()],
        "slices_total": len(slices),
        "slices_pending_at_start": len(pending),
        "pages_written_this_run": _counters["pages"],
        "rows_downloaded_this_run": _counters["rows"],
        "compressed_bytes_this_run": _counters["bytes"],
        "errors": _errors,
        "elapsed_seconds": round(elapsed, 1),
    }
    (C.RAW_DIR / "acquisition_run.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)

    return 1 if _errors else 0


if __name__ == "__main__":
    sys.exit(main())
