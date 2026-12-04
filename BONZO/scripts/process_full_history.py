"""Full-history BONZO market-structure processing.

Reads the immutable validated XAUUSD M5 dataset, runs the single-pass Numba
kernel over every candle, writes an enriched Parquet dataset plus metadata,
configuration, checksums and a measured performance report.

The source dataset is opened read-only.  Nothing in this script writes to
``xauusd_dataset/``.
"""

from __future__ import annotations

import gc
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BONZO = ROOT / "BONZO"
SRC = BONZO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import bonzo  # noqa: E402,F401  (registers the local MSVC runtime first)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

from bonzo.market_structure import (  # noqa: E402
    atr_wilder,
    compare_results,
    detect_swings_numba,
    extract_swings,
    prepare_arrays,
    run_chunked,
    trend_runs,
    trend_statistics,
)
from bonzo.market_structure.swing_detection import _RESULT_ARRAYS  # noqa: E402

DATASET = ROOT / "xauusd_dataset" / "processed" / "xauusd_m5.parquet"
GAPS_CSV = ROOT / "xauusd_dataset" / "validation" / "gaps.csv"
FLAGGED_PARQUET = ROOT / "xauusd_dataset" / "validation" / "flagged_rows.parquet"
ABNORMAL_CSV = ROOT / "xauusd_dataset" / "validation" / "abnormal_ranges.csv"
DATASET_SUMMARY = ROOT / "xauusd_dataset" / "processed" / "build_summary.json"

OUT_DIR = BONZO / "data" / "processed" / "market_structure"
REPORTS_DIR = BONZO / "reports"
ENRICHED_PATH = OUT_DIR / "xauusd_m5_market_structure.parquet"
SWINGS_PATH = OUT_DIR / "swings.parquet"
CONFIG_PATH = OUT_DIR / "algorithm_config.json"
METADATA_PATH = OUT_DIR / "metadata.json"
STATS_PATH = OUT_DIR / "statistics.json"
CHECKSUMS_PATH = OUT_DIR / "checksums.sha256"
PROCESSING_REPORT_PATH = OUT_DIR / "processing_report.md"
FINAL_REPORT_PATH = REPORTS_DIR / "full_history_processing_report.md"

PERIOD = 14
MULTIPLIER = 1.5
EXPECTED_ROWS = 1_700_699
EXPECTED_SOURCE_SHA256 = (
    "9ff187b94fdece1ccd1648618f26c8885a0aa6dbb10c4266dc9ce54e04020f7d"
)
CHUNK_SIZES = (50_000, 5_000)
WARM_RUNS = 5
SESSION_ORDER = (
    "Asia (00-07 UTC)",
    "London (08-12 UTC)",
    "London/NY overlap (13-15 UTC)",
    "New York (16-20 UTC)",
    "Late (21-23 UTC)",
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_result(result) -> str:
    digest = hashlib.sha256()
    for name in _RESULT_ARRAYS:
        arr = getattr(result, name)
        digest.update(name.encode("ascii"))
        digest.update(str(arr.dtype).encode("ascii"))
        digest.update(str(arr.shape).encode("ascii"))
        digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def mb(value: float | int | None) -> float | None:
    return None if value is None else round(float(value) / 1024**2, 2)


def ms_from_utc_series(series: pd.Series) -> np.ndarray:
    """Exact epoch milliseconds from a UTC datetime Series."""
    return series.astype("datetime64[ms, UTC]").array.asi8


def datetime_series(values, index=None, mask=None) -> pd.Series:
    idx = pd.to_datetime(
        np.asarray(values, dtype=np.int64), unit="ms", utc=True
    ).astype("datetime64[ms, UTC]")
    out = pd.Series(idx, index=index)
    if mask is not None:
        out = out.where(mask)
    return out


def session_labels(hours: np.ndarray) -> np.ndarray:
    """Fixed UTC buckets used only for descriptive statistics."""
    h = np.asarray(hours, dtype=np.int64)
    return np.select(
        [h < 8, h < 13, h < 16, h < 21],
        [
            "Asia (00-07 UTC)",
            "London (08-12 UTC)",
            "London/NY overlap (13-15 UTC)",
            "New York (16-20 UTC)",
        ],
        default="Late (21-23 UTC)",
    )


def distribution(values) -> dict:
    arr = np.asarray(values)
    if arr.dtype.kind in "iu":
        arr = arr.astype(np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0}
    q = np.percentile(arr, [0, 1, 5, 25, 50, 75, 90, 95, 99, 99.9, 100])
    return {
        "count": int(arr.size),
        "min": float(q[0]),
        "p1": float(q[1]),
        "p5": float(q[2]),
        "p25": float(q[3]),
        "median": float(q[4]),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p75": float(q[5]),
        "p90": float(q[6]),
        "p95": float(q[7]),
        "p99": float(q[8]),
        "p99_9": float(q[9]),
        "max": float(q[10]),
    }


def count_series(values) -> dict:
    counts = pd.Series(values).value_counts(dropna=False)
    return {str(k): int(v) for k, v in counts.items()}


def fraction_map(counts: dict, total: int) -> dict:
    return {k: (v / total if total else 0.0) for k, v in counts.items()}


def run_pytest(label: str) -> dict:
    started = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(BONZO / "tests"), "-q"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=900,
    )
    elapsed = time.perf_counter() - started
    return {
        "label": label,
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "seconds": round(elapsed, 3),
        "stdout_tail": "\n".join(proc.stdout.strip().splitlines()[-8:]),
        "stderr_tail": "\n".join(proc.stderr.strip().splitlines()[-8:]),
    }


class Sampler(threading.Thread):
    """Background RSS sampler (5 ms)."""

    def __init__(self, interval: float = 0.005) -> None:
        super().__init__(daemon=True)
        self.proc = psutil.Process()
        self.interval = interval
        self.stop_event = threading.Event()
        self.rss: list[int] = []

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.rss.append(self.proc.memory_info().rss)
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=2)

    def peak(self) -> int:
        return max(self.rss) if self.rss else self.proc.memory_info().rss


def peak_wset(proc) -> int:
    try:
        return int(proc.memory_info().peak_wset)
    except Exception:
        return int(proc.memory_info().rss)


def cpu_seconds(proc) -> float:
    times = proc.cpu_times()
    return float(times.user + times.system)


def algorithm_config() -> dict:
    return {
        "name": "BONZO ATR-based market structure",
        "package_version": bonzo.__version__,
        "instrument": "XAUUSD",
        "timeframe": "M5",
        "price_side": "BID",
        "atr": {
            "period": PERIOD,
            "method": "Wilder",
            "true_range": "max(high-low, |high-prev_close|, |low-prev_close|); tr[0]=high[0]-low[0]",
            "seed": "arithmetic mean of the first 14 true ranges at index 13",
            "warmup": "NaN before index 13; no filling",
        },
        "reversal": {
            "multiplier": MULTIPLIER,
            "threshold": "extreme +/- multiplier * ATR",
            "confirmation": "close crossing the threshold",
            "max_confirmations_per_bar": 1,
        },
        "structure": {
            "initial_leg": "up",
            "new_extreme": "strict > for highs, strict < for lows",
            "labels": {
                "high": ["HH", "LH", "EQH"],
                "low": ["HL", "LL", "EQL"],
                "first_high_or_low": "unclassified (NONE)",
            },
            "trend": {
                "BULLISH": "last high HH and last low HL",
                "BEARISH": "last high LH and last low LL",
                "TRANSITIONAL": "mixed or equal extremes",
                "UNDETERMINED": "insufficient confirmed comparisons",
            },
            "timing": "labels and trend are published on the confirmation bar, never the extreme bar",
        },
        "execution": {
            "selected_engine": "single-pass Numba kernel (ATR + swing state + labels + trend)",
            "threads_per_series": 1,
            "deterministic": True,
            "chunk_validation_sizes": list(CHUNK_SIZES),
        },
        "parameters_modified_for_this_run": False,
    }


# --------------------------------------------------------------------------- #
# processing
# --------------------------------------------------------------------------- #
def main() -> int:
    started_at = now_iso()
    wall_start = time.perf_counter()
    proc = psutil.Process()
    sampler = Sampler()
    sampler.start()
    cpu_start = cpu_seconds(proc)
    rss_after_imports = proc.memory_info().rss
    phases: dict[str, float] = {}
    warnings_seen: list[str] = []

    def _record_warning(message, category, filename, lineno, file=None, line=None):
        warnings_seen.append(
            f"{category.__name__}: {message} ({Path(filename).name}:{lineno})"
        )

    warnings.showwarning = _record_warning
    tests_before = run_pytest("before")
    if not tests_before["passed"]:
        print("test suite failed BEFORE processing; stopping")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    config = algorithm_config()
    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # source hash, before any read
    t0 = time.perf_counter()
    source_sha = sha256_file(DATASET)
    phases["source_sha256_s"] = time.perf_counter() - t0
    source_stat = DATASET.stat()
    if source_sha != EXPECTED_SOURCE_SHA256:
        raise SystemExit(
            f"source hash mismatch: {source_sha} != {EXPECTED_SOURCE_SHA256}"
        )

    # read
    t0 = time.perf_counter()
    frame = pd.read_parquet(DATASET)
    phases["parquet_read_s"] = time.perf_counter() - t0
    read_s = phases["parquet_read_s"]
    if len(frame) != EXPECTED_ROWS:
        raise SystemExit(f"unexpected source rows: {len(frame)} != {EXPECTED_ROWS}")
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise SystemExit(f"source missing columns: {missing}")
    first_ts = frame["timestamp"].iloc[0]
    last_ts = frame["timestamp"].iloc[-1]

    # prepare arrays
    t0 = time.perf_counter()
    h, l, c, ts = prepare_arrays(frame)
    phases["prepare_arrays_s"] = time.perf_counter() - t0

    # cold (first) Numba call: includes any JIT/cache load
    cpu0 = cpu_seconds(proc)
    t0 = time.perf_counter()
    result = detect_swings_numba(h, l, c, ts)
    phases["compute_cold_s"] = time.perf_counter() - t0
    cold_compute_s = phases["compute_cold_s"]
    cold_cpu_s = cpu_seconds(proc) - cpu0
    cold_hash = sha256_result(result)

    # warm runs for steady-state throughput, CPU utilisation and determinism
    warm_times: list[float] = []
    warm_hashes: list[str] = []
    warm_cpu_total = 0.0
    for _ in range(WARM_RUNS):
        gc.collect()
        cpu_w0 = cpu_seconds(proc)
        t0 = time.perf_counter()
        warm_result = detect_swings_numba(h, l, c, ts)
        warm_times.append(time.perf_counter() - t0)
        warm_cpu_total += cpu_seconds(proc) - cpu_w0
        warm_hashes.append(sha256_result(warm_result))
        del warm_result
    warm_median_s = statistics.median(warm_times)
    deterministic_warm = all(digest == cold_hash for digest in warm_hashes)
    gc.collect()
    rss_after_compute = proc.memory_info().rss

    # enriched per-bar dataset
    t0 = time.perf_counter()
    enriched = frame.copy(deep=True)
    swing_valid = result.swing_type != 0
    enriched["atr_14"] = result.atr
    enriched["leg_direction"] = result.leg_dir.astype(np.int8)
    enriched["leg_start_time"] = datetime_series(result.leg_start_ts, enriched.index)
    enriched["leg_extreme_time"] = datetime_series(
        result.leg_extreme_ts, enriched.index
    )
    enriched["leg_extreme_price"] = result.leg_extreme_price
    enriched["next_reversal_trigger"] = result.next_trigger
    enriched["swing_type"] = pd.Series(
        pd.Categorical(
            np.where(
                result.swing_type == 1,
                "HIGH",
                np.where(result.swing_type == -1, "LOW", None),
            ),
            categories=["LOW", "HIGH"],
        ),
        index=enriched.index,
    )
    class_lookup = np.array([None, "HH", "HL", "LH", "LL", "EQH", "EQL"], dtype=object)
    class_values = np.where(
        result.swing_class == 0, None, class_lookup[result.swing_class]
    )
    enriched["swing_class"] = pd.Series(
        pd.Categorical(
            class_values,
            categories=["HH", "HL", "LH", "LL", "EQH", "EQL"],
        ),
        index=enriched.index,
    )
    enriched["swing_price"] = result.swing_price
    enriched["swing_extreme_time"] = datetime_series(
        result.swing_extreme_ts, enriched.index, mask=swing_valid
    )
    enriched["swing_confirm_time"] = datetime_series(
        result.swing_confirm_ts, enriched.index, mask=swing_valid
    )
    enriched["swing_extreme_index"] = pd.Series(
        result.swing_extreme_index, index=enriched.index, dtype="Int64"
    ).where(swing_valid)
    trend_lookup = np.array(
        ["UNDETERMINED", "BULLISH", "BEARISH", "TRANSITIONAL"], dtype=object
    )
    # structural code -1/0/1/2 -> lookup position 2/0/1/3
    trend_position = np.array([2, 0, 1, 3], dtype=np.intp)
    enriched["trend"] = pd.Series(
        pd.Categorical(
            trend_lookup[trend_position[result.trend + 1]],
            categories=["BULLISH", "BEARISH", "TRANSITIONAL", "UNDETERMINED"],
        ),
        index=enriched.index,
    )
    enriched["trend_transition"] = result.transition.astype(bool)
    enriched["confirmed_swing_count"] = result.confirmed_count.astype(np.int32)
    phases["enrich_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    enriched.to_parquet(
        ENRICHED_PATH,
        engine="pyarrow",
        compression="snappy",
        index=False,
        row_group_size=250_000,
    )
    phases["write_enriched_s"] = time.perf_counter() - t0
    enriched_size = ENRICHED_PATH.stat().st_size

    t0 = time.perf_counter()
    swings = extract_swings(result)
    swings["confirm_time"] = datetime_series(
        swings["confirm_ts_ms"].to_numpy(), swings.index
    )
    swings["extreme_time"] = datetime_series(
        swings["extreme_ts_ms"].to_numpy(), swings.index
    )
    swings["delay_minutes"] = (
        (swings["confirm_ts_ms"] - swings["extreme_ts_ms"]).astype(np.float64) / 60_000.0
    )
    confirm_hours = swings["confirm_time"].dt.hour.to_numpy()
    extreme_hours = swings["extreme_time"].dt.hour.to_numpy()
    swings["confirm_session"] = session_labels(confirm_hours)
    swings["extreme_session"] = session_labels(extreme_hours)
    swings["atr_at_extreme"] = result.atr[swings["extreme_index"].to_numpy()]
    swings["atr_at_confirmation"] = result.atr[swings["confirm_index"].to_numpy()]
    t0 = time.perf_counter()
    swings.to_parquet(
        SWINGS_PATH,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )
    phases["write_swings_s"] = time.perf_counter() - t0
    swings_size = SWINGS_PATH.stat().st_size

    # release the wide DataFrame before the validation pass
    del enriched
    gc.collect()
    main_peak_sampled = sampler.peak()
    rss_after_writes = proc.memory_info().rss

    # ------------------------------------------------------------------ #
    # integrity validation on the written enriched file
    # ------------------------------------------------------------------ #
    t0 = time.perf_counter()
    out = pd.read_parquet(ENRICHED_PATH)
    out_ts = ms_from_utc_series(out["timestamp"])
    row_counts_match = len(out) == len(frame) == EXPECTED_ROWS
    timestamps_match = bool(np.array_equal(out_ts, ts))
    strictly_increasing = bool(np.all(np.diff(out_ts) > 0))
    unique_timestamps = bool(np.unique(out_ts).size == out_ts.size)
    ohlcv_preserved = True
    ohlc_details = {}
    for column in ("open", "high", "low", "close", "volume"):
        equal = bool(np.array_equal(out[column].to_numpy(), frame[column].to_numpy()))
        ohlc_details[column] = equal
        ohlcv_preserved = ohlcv_preserved and equal

    # canonical ATR reference (pure sequential Python) bit-parity
    t_atr = time.perf_counter()
    atr_ref = atr_wilder(h, l, c, PERIOD)
    atr_both = ~np.isnan(atr_ref) & ~np.isnan(result.atr)
    atr_nan_mismatch = int(np.count_nonzero(np.isnan(atr_ref) != np.isnan(result.atr)))
    atr_max_abs_diff = (
        float(np.max(np.abs(atr_ref[atr_both] - result.atr[atr_both])))
        if np.any(atr_both)
        else None
    )
    atr_bit_identical = bool(
        atr_nan_mismatch == 0
        and atr_max_abs_diff is not None
        and atr_max_abs_diff == 0.0
    )
    atr_reference_s = time.perf_counter() - t_atr

    atr_warmup_nan = bool(np.all(np.isnan(result.atr[: PERIOD - 1])))
    atr_no_nan_after_warmup = bool(np.all(~np.isnan(result.atr[PERIOD - 1 :])))

    confirm_idx = np.flatnonzero(result.swing_type != 0)
    confirm_ts_idx = np.flatnonzero(result.swing_confirm_ts != 0)
    extreme_idx = result.swing_extreme_index[confirm_idx]
    extreme_ts = result.swing_extreme_ts[confirm_idx]
    confirm_ts = result.swing_confirm_ts[confirm_idx]
    swing_types = result.swing_type[confirm_idx]
    swing_prices = result.swing_price[confirm_idx]
    extreme_price_ok = bool(
        np.all(
            np.where(
                swing_types == 1,
                swing_prices == h[extreme_idx],
                swing_prices == l[extreme_idx],
            )
        )
    )
    swing_index_range = bool(np.all((extreme_idx >= 0) & (extreme_idx < len(frame))))
    confirm_index_range = bool(np.all(confirm_idx < len(frame)))
    confirm_after_extreme = bool(np.all(confirm_idx >= extreme_idx))
    confirm_ts_matches = bool(np.array_equal(confirm_ts, ts[confirm_idx]))
    extreme_ts_matches = bool(
        np.array_equal(extreme_ts, ts[np.clip(extreme_idx, 0, len(frame) - 1)])
    )
    no_exposure_before_confirmation = bool(
        np.array_equal(confirm_idx, confirm_ts_idx)
        and np.all(result.swing_confirm_ts[result.swing_type == 0] == 0)
        and np.all(result.swing_extreme_ts[result.swing_type == 0] == 0)
    )
    swing_types_alternate = bool(np.all(swing_types[1:] != swing_types[:-1]))
    confirmed_count_diff = np.diff(result.confirmed_count.astype(np.int64))
    confirmed_count_ok = bool(
        np.all(confirmed_count_diff >= 0)
        and np.all(
            confirmed_count_diff
            == (result.swing_type[1:] != 0).astype(np.int64)
        )
    )
    change_idx = np.flatnonzero(result.trend[1:] != result.trend[:-1]) + 1
    trend_changes_on_confirmation = bool(
        np.all(result.swing_type[change_idx] != 0) if change_idx.size else True
    )
    transition_only_on_confirmation = bool(
        np.all(result.transition[result.swing_type == 0] == 0)
    )
    trend_codes_valid = bool(np.all(np.isin(result.trend, [-1, 0, 1, 2])))
    swing_codes_valid = bool(np.all(np.isin(result.swing_type, [-1, 0, 1])))
    classification_codes_valid = bool(np.all((result.swing_class >= 0) & (result.swing_class <= 6)))

    # enriched columns must round-trip the structural result exactly
    expected_trend = trend_lookup[trend_position[result.trend + 1]]
    enriched_trend_matches = bool(
        np.array_equal(out["trend"].astype(object).to_numpy(), expected_trend)
    )
    enriched_swing_class_matches = bool(
        np.array_equal(
            pd.Categorical(
                out["swing_class"],
                categories=["HH", "HL", "LH", "LL", "EQH", "EQL"],
            ).codes,
            np.where(result.swing_class == 0, -1, result.swing_class - 1),
        )
    )
    expected_swing_codes = np.where(
        result.swing_type == 1, 1, np.where(result.swing_type == -1, 0, -1)
    )
    out_swing_codes = pd.Categorical(
        out["swing_type"], categories=["LOW", "HIGH"]
    ).codes
    enriched_swing_type_matches = bool(
        np.array_equal(out_swing_codes, expected_swing_codes)
    )
    enriched_leg_dir_matches = bool(
        np.array_equal(out["leg_direction"].to_numpy(), result.leg_dir)
    )
    out_atr = out["atr_14"].to_numpy()
    enriched_atr_matches = bool(
        np.array_equal(np.isnan(out_atr), np.isnan(result.atr))
        and np.array_equal(out_atr[~np.isnan(out_atr)], result.atr[~np.isnan(result.atr)])
    )
    enriched_confirmed_count_matches = bool(
        np.array_equal(
            out["confirmed_swing_count"].to_numpy(),
            result.confirmed_count,
        )
    )
    out_rows = int(len(out))
    out_columns = list(out.columns)

    source_sha_after = sha256_file(DATASET)
    source_unchanged = bool(
        source_sha_after == source_sha
        and DATASET.stat().st_size == source_stat.st_size
        and DATASET.stat().st_mtime_ns == source_stat.st_mtime_ns
    )
    phases["integrity_validation_s"] = time.perf_counter() - t0
    del out
    gc.collect()

    # ------------------------------------------------------------------ #
    # full-batch vs chunked exact parity
    # ------------------------------------------------------------------ #
    chunk_results = {}
    for chunk_size in CHUNK_SIZES:
        t0 = time.perf_counter()
        chunked = run_chunked(
            h, l, c, ts, chunk_size, period=PERIOD, multiplier=MULTIPLIER, engine="numba"
        )
        elapsed = time.perf_counter() - t0
        comparison = compare_results(result, chunked)
        chunk_hash = sha256_result(chunked)
        chunk_results[str(chunk_size)] = {
            "chunk_size": chunk_size,
            "chunks": int(np.ceil(len(frame) / chunk_size)),
            "seconds": round(elapsed, 6),
            "structural_mismatches": comparison["structural_mismatches"],
            "atr_max_abs_diff": comparison["atr_max_abs_diff"],
            "atr_nan_mismatches": comparison.get("atr_nan_mismatches"),
            "sha256_matches_batch": chunk_hash == cold_hash,
            "identical": bool(
                not comparison["structural_mismatches"]
                and comparison["atr_max_abs_diff"] == 0.0
                and comparison.get("atr_nan_mismatches") == 0
                and chunk_hash == cold_hash
            ),
        }
        del chunked
        gc.collect()
    chunked_all_identical = all(v["identical"] for v in chunk_results.values())

    # ------------------------------------------------------------------ #
    # descriptive statistics (no algorithm changes)
    # ------------------------------------------------------------------ #
    t0 = time.perf_counter()
    class_counts = count_series(swings["classification"])
    class_total = len(swings)
    trend_stats = trend_statistics(result.trend)
    runs = trend_runs(result.trend, ts)
    run_lengths = [r["bars"] for r in runs]

    delay_bars = swings["bars_extreme_to_confirm"].to_numpy()
    delay_minutes = swings["delay_minutes"].to_numpy()
    delay_by_type = {}
    for swing_name in ("HIGH", "LOW"):
        mask = swings["swing"].to_numpy() == swing_name
        delay_by_type[swing_name] = {
            "bars": distribution(delay_bars[mask]),
            "minutes": distribution(delay_minutes[mask]),
        }
    def delay_rows(frame, column: str, limit: int = 5) -> list[dict]:
        ordered = frame.sort_values(column, ascending=False).head(limit)
        return [
            {
                "swing": row.swing,
                "classification": row.classification,
                "extreme_time": row.extreme_time.isoformat()
                if pd.notna(row.extreme_time)
                else None,
                "confirm_time": row.confirm_time.isoformat()
                if pd.notna(row.confirm_time)
                else None,
                "delay_bars": int(row.bars_extreme_to_confirm),
                "delay_minutes": float(row.delay_minutes),
            }
            for row in ordered.itertuples()
        ]

    longest_rows = delay_rows(swings, "bars_extreme_to_confirm")
    longest_minute_rows = delay_rows(swings, "delay_minutes")

    bar_hours = frame["timestamp"].dt.hour.to_numpy()
    bars_by_session = count_series(session_labels(bar_hours))
    confirm_sessions = count_series(swings["confirm_session"])
    extreme_sessions = count_series(swings["extreme_session"])

    def sessions_block(counts: dict) -> dict:
        out = {}
        for name in sorted(bars_by_session):
            n = int(counts.get(name, 0))
            bars = int(bars_by_session.get(name, 0))
            out[name] = {
                "swings": n,
                "fraction_of_swings": n / class_total if class_total else 0.0,
                "bars": bars,
                "swings_per_1000_bars": (1000.0 * n / bars) if bars else None,
            }
        return out

    atr_valid = result.atr[~np.isnan(result.atr)]
    atr_pct = result.atr / c * 100.0
    atr_pct_valid = atr_pct[np.isfinite(atr_pct)]
    atr_at_confirm = result.atr[swings["confirm_index"].to_numpy()]
    atr_at_extreme = result.atr[swings["extreme_index"].to_numpy()]

    diff_ms = np.diff(ts)
    gap_after_idx = np.flatnonzero(diff_ms > 300_000) + 1
    gap_minutes = diff_ms[gap_after_idx - 1].astype(np.float64) / 60_000.0
    near_gap_bar = np.zeros(len(frame), dtype=bool)
    for idx in gap_after_idx:
        near_gap_bar[max(0, int(idx) - 5) : min(len(frame), int(idx) + 6)] = True

    gaps = pd.read_csv(GAPS_CSV)
    gap_class_counts = count_series(gaps["class"])
    flagged = pd.read_parquet(FLAGGED_PARQUET)
    flagged_ts = ms_from_utc_series(flagged["timestamp"])
    flagged_counts = count_series(flagged["flags"])
    abnormal = pd.read_csv(ABNORMAL_CSV)
    abnormal_ts = ms_from_utc_series(
        pd.to_datetime(abnormal["timestamp"], utc=True)
    )
    zero_range = frame["high"].to_numpy() == frame["low"].to_numpy()

    extreme_idx_a = swings["extreme_index"].to_numpy()
    confirm_idx_a = swings["confirm_index"].to_numpy()
    extreme_ts_a = swings["extreme_ts_ms"].to_numpy()
    confirm_ts_a = swings["confirm_ts_ms"].to_numpy()

    flagged_extreme = np.isin(extreme_ts_a, flagged_ts)
    flagged_confirm = np.isin(confirm_ts_a, flagged_ts)
    abnormal_extreme = np.isin(extreme_ts_a, abnormal_ts)
    abnormal_confirm = np.isin(confirm_ts_a, abnormal_ts)
    zero_extreme = zero_range[extreme_idx_a]
    zero_confirm = zero_range[confirm_idx_a]
    gap_extreme = near_gap_bar[extreme_idx_a]
    gap_confirm = near_gap_bar[confirm_idx_a]
    gap_on_extreme_bar = np.isin(gap_after_idx, extreme_idx_a)
    gap_on_confirm_bar = np.isin(gap_after_idx, confirm_idx_a)

    def event_rate(mask: np.ndarray) -> dict:
        n = int(np.count_nonzero(mask))
        return {
            "count": n,
            "fraction_of_swings": n / class_total if class_total else None,
        }

    gaps_block = {
        "definitions": {
            "gap": "a missing candle interval; first bar after the gap is the gap boundary",
            "near_gap": "a gap boundary within +/- 5 bars of the event",
            "flagged_row": "dataset validation flag (jump and/or abnormal range)",
            "abnormal_range": "range_pct above the dataset p99.9 threshold",
            "zero_range": "high == low",
        },
        "gap_count_from_timestamps": int(gap_after_idx.size),
        "gap_count_from_validation": int(len(gaps)),
        "gap_minutes": distribution(gap_minutes),
        "gap_classes": gap_class_counts,
        "flagged_rows": int(len(flagged)),
        "flagged_flag_counts": flagged_counts,
        "abnormal_range_rows": int(len(abnormal)),
        "zero_range_candles": int(np.count_nonzero(zero_range)),
        "base_rates": {
            "flagged_rows_fraction": float(len(flagged) / len(frame)),
            "abnormal_ranges_fraction": float(len(abnormal) / len(frame)),
            "zero_range_fraction": float(np.count_nonzero(zero_range) / len(frame)),
            "near_gap_bar_fraction": float(near_gap_bar.mean()),
        },
        "around_swings": {
            "gap_near_extreme": event_rate(gap_extreme),
            "gap_near_confirmation": event_rate(gap_confirm),
            "gap_on_extreme_bar": event_rate(gap_on_extreme_bar),
            "gap_on_confirmation_bar": event_rate(gap_on_confirm_bar),
            "flagged_extreme": event_rate(flagged_extreme),
            "flagged_confirmation": event_rate(flagged_confirm),
            "abnormal_range_extreme": event_rate(abnormal_extreme),
            "abnormal_range_confirmation": event_rate(abnormal_confirm),
            "zero_range_extreme": event_rate(zero_extreme),
            "zero_range_confirmation": event_rate(zero_confirm),
            "any_flagged_or_abnormal_at_extreme_or_confirmation": event_rate(
                flagged_extreme
                | flagged_confirm
                | abnormal_extreme
                | abnormal_confirm
                | zero_extreme
                | zero_confirm
            ),
        },
        "examples_longest_gaps": [
            {
                "from": str(row["from"]),
                "to": str(row["to"]),
                "gap_minutes": float(row["gap_minutes"]),
                "class": str(row["class"]),
            }
            for _, row in gaps.nlargest(5, "gap_minutes").iterrows()
        ],
    }

    observations = [
        (
            f"Gap boundaries within +/-5 bars cover {gaps_block['base_rates']['near_gap_bar_fraction']:.2%} "
            f"of all bars; the same window covers {gaps_block['around_swings']['gap_near_extreme']['fraction_of_swings']:.2%} "
            f"of swing extremes and {gaps_block['around_swings']['gap_near_confirmation']['fraction_of_swings']:.2%} "
            f"of confirmation bars."
        ),
        (
            f"Flagged rows are {gaps_block['base_rates']['flagged_rows_fraction']:.2%} of all bars, "
            f"{gaps_block['around_swings']['flagged_extreme']['fraction_of_swings']:.2%} of swing extremes "
            f"and {gaps_block['around_swings']['flagged_confirmation']['fraction_of_swings']:.2%} of confirmation bars."
        ),
        (
            f"{gaps_block['around_swings']['gap_on_confirmation_bar']['count']} confirmations occur on the first bar "
            f"after a gap; {gaps_block['around_swings']['gap_on_extreme_bar']['count']} extremes do. "
            "These are descriptive co-occurrences, not causal claims."
        ),
    ]

    stats = {
        "generated_at": now_iso(),
        "definitions": {
            "confirmed_swing": "a swing point published on its confirmation bar",
            "confirmation_delay_bars": "confirm_index - extreme_index",
            "confirmation_delay_minutes": "(confirm_ts - extreme_ts) / 60000; gaps make this exceed bars*5",
            "sessions": "fixed UTC buckets for description only; DST/exchange sessions are not modelled",
            "trend_distribution": "per-bar structural trend published on confirmation bars",
            "classification_fraction_denominator": "all confirmed swings, including first unclassified high/low",
        },
        "swings": {
            "total": int(class_total),
            "highs": int(np.count_nonzero(swings["swing"] == "HIGH")),
            "lows": int(np.count_nonzero(swings["swing"] == "LOW")),
            "classification_counts": class_counts,
            "classification_fractions": fraction_map(class_counts, class_total),
        },
        "trend": {
            **trend_stats,
            "runs": int(len(runs)),
            "run_length_bars": distribution(run_lengths),
        },
        "confirmation_delays": {
            "overall_bars": distribution(delay_bars),
            "overall_minutes": distribution(delay_minutes),
            "by_swing_type": delay_by_type,
            "longest": longest_rows,
            "longest_by_minutes": longest_minute_rows,
        },
        "sessions": {
            "by_confirmation": sessions_block(confirm_sessions),
            "by_extreme": sessions_block(extreme_sessions),
        },
        "atr": {
            "valid_bars": int(atr_valid.size),
            "warmup_nan_bars": int(PERIOD - 1),
            "usd": distribution(atr_valid),
            "percent_of_close": distribution(atr_pct_valid),
            "at_confirmation": distribution(atr_at_confirm),
            "at_extreme": distribution(atr_at_extreme),
        },
        "gaps_and_abnormal": gaps_block,
        "observations": observations,
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    phases["statistics_s"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ #
    # tests after processing
    # ------------------------------------------------------------------ #
    tests_after = run_pytest("after")

    # ------------------------------------------------------------------ #
    # performance aggregation
    # ------------------------------------------------------------------ #
    pipeline_end_wall = time.perf_counter()
    pipeline_cpu_s = cpu_seconds(proc) - cpu_start
    main_peak_sampled = sampler.peak()
    overall_peak_sampled = sampler.peak()
    peak_wset_bytes = peak_wset(proc)
    rss_end = proc.memory_info().rss

    main_pipeline_s = (
        phases["source_sha256_s"]
        + phases["parquet_read_s"]
        + phases["prepare_arrays_s"]
        + phases["compute_cold_s"]
        + phases["enrich_s"]
        + phases["write_enriched_s"]
        + phases["write_swings_s"]
        + phases["integrity_validation_s"]
    )
    throughput_cold = len(frame) / cold_compute_s if cold_compute_s else None
    throughput_warm = len(frame) / warm_median_s if warm_median_s else None
    throughput_pipeline = len(frame) / main_pipeline_s if main_pipeline_s else None
    read_mb_s = mb(len(frame) * 0 + DATASET.stat().st_size) / read_s if read_s else None
    write_mb_s = (
        mb(enriched_size) / phases["write_enriched_s"]
        if phases["write_enriched_s"]
        else None
    )

    performance = {
        "started_at": started_at,
        "finished_at": now_iso(),
        "phases_seconds": {k: round(v, 6) for k, v in phases.items()},
        "main_pipeline_seconds": round(main_pipeline_s, 6),
        "full_run_seconds_including_tests": round(pipeline_end_wall - wall_start, 6),
        "compute": {
            "cold_first_call_seconds": round(cold_compute_s, 6),
            "warm_runs_seconds": [round(v, 6) for v in warm_times],
            "warm_median_seconds": round(warm_median_s, 6),
            "warm_mean_seconds": round(float(np.mean(warm_times)), 6),
            "warm_min_seconds": round(float(np.min(warm_times)), 6),
            "warm_max_seconds": round(float(np.max(warm_times)), 6),
            "cold_throughput_rows_s": round(throughput_cold, 3) if throughput_cold else None,
            "warm_throughput_rows_s": round(throughput_warm, 3) if throughput_warm else None,
            "pipeline_throughput_rows_s": round(throughput_pipeline, 3) if throughput_pipeline else None,
            "warm_runs": WARM_RUNS,
        },
        "cpu": {
            "cold_compute_seconds": round(cold_cpu_s, 6),
            "cold_compute_utilization_percent": (
                round(100.0 * cold_cpu_s / cold_compute_s, 2) if cold_compute_s else None
            ),
            "warm_compute_seconds": round(warm_cpu_total, 6),
            "warm_compute_wall_seconds": round(sum(warm_times), 6),
            "warm_compute_utilization_percent": (
                round(100.0 * warm_cpu_total / sum(warm_times), 2) if warm_times else None
            ),
            "pipeline_cpu_seconds": round(pipeline_cpu_s, 6),
            "pipeline_utilization_percent": (
                round(100.0 * pipeline_cpu_s / main_pipeline_s, 2) if main_pipeline_s else None
            ),
            "logical_cpus": psutil.cpu_count(logical=True),
        },
        "memory": {
            "rss_after_imports_mb": mb(rss_after_imports),
            "rss_after_compute_mb": mb(rss_after_compute),
            "rss_after_writes_mb": mb(rss_after_writes),
            "rss_end_mb": mb(rss_end),
            "sampled_peak_main_mb": mb(main_peak_sampled),
            "sampled_peak_total_mb": mb(overall_peak_sampled),
            "peak_wset_mb": mb(peak_wset_bytes),
        },
        "io": {
            "source_size_mb": mb(source_stat.st_size),
            "source_read_seconds": round(read_s, 6),
            "source_read_mb_s": round(read_mb_s, 3) if read_mb_s else None,
            "enriched_write_seconds": round(phases["write_enriched_s"], 6),
            "enriched_write_mb_s": round(write_mb_s, 3) if write_mb_s else None,
            "swings_write_seconds": round(phases["write_swings_s"], 6),
            "output_enriched_size_mb": mb(enriched_size),
            "output_swings_size_mb": mb(swings_size),
            "output_total_size_mb": mb(enriched_size + swings_size),
        },
        "warnings": warnings_seen,
        "errors": [],
    }

    # ------------------------------------------------------------------ #
    # gates
    # ------------------------------------------------------------------ #
    gates = {
        "source_hash_matches_published": source_sha == EXPECTED_SOURCE_SHA256,
        "source_unchanged_after_processing": source_unchanged,
        "row_counts_match": row_counts_match,
        "timestamps_match_exactly": timestamps_match,
        "timestamps_strictly_increasing": strictly_increasing,
        "no_duplicate_timestamps": unique_timestamps,
        "ohlcv_preserved_exactly": ohlcv_preserved,
        "atr_bit_identical_to_reference": atr_bit_identical,
        "atr_warmup_nan": atr_warmup_nan,
        "atr_finite_after_warmup": atr_no_nan_after_warmup,
        "swing_extreme_index_in_range": swing_index_range,
        "swing_confirm_index_in_range": confirm_index_range,
        "swing_price_equals_bar_extreme": extreme_price_ok,
        "confirmation_not_before_extreme": confirm_after_extreme,
        "swing_extreme_ts_matches": extreme_ts_matches,
        "swing_confirm_ts_matches": confirm_ts_matches,
        "no_swing_exposed_before_confirmation": no_exposure_before_confirmation,
        "swing_types_alternate": swing_types_alternate,
        "confirmed_count_monotonic": confirmed_count_ok,
        "trend_changes_only_on_confirmation": trend_changes_on_confirmation,
        "transition_only_on_confirmation": transition_only_on_confirmation,
        "trend_codes_valid": trend_codes_valid,
        "swing_codes_valid": swing_codes_valid,
        "classification_codes_valid": classification_codes_valid,
        "enriched_trend_matches_codes": enriched_trend_matches,
        "enriched_swing_class_matches_codes": enriched_swing_class_matches,
        "enriched_swing_type_matches_codes": enriched_swing_type_matches,
        "enriched_leg_direction_matches": enriched_leg_dir_matches,
        "enriched_atr_matches": enriched_atr_matches,
        "enriched_confirmed_count_matches": enriched_confirmed_count_matches,
        "deterministic_batch_sha256": deterministic_warm,
        "chunked_outputs_identical": chunked_all_identical,
        "tests_before_passed": tests_before["passed"],
        "tests_after_passed": tests_after["passed"],
    }
    all_gates_pass = all(gates.values())

    validation = {
        "gates": gates,
        "all_gates_pass": all_gates_pass,
        "source_sha256": source_sha,
        "source_sha256_expected": EXPECTED_SOURCE_SHA256,
        "source_unchanged": source_unchanged,
        "enriched_sha256": sha256_file(ENRICHED_PATH),
        "swings_sha256": sha256_file(SWINGS_PATH),
        "batch_result_sha256": cold_hash,
        "deterministic_warm_hashes_match": deterministic_warm,
        "atr": {
            "bit_identical_to_reference": atr_bit_identical,
            "max_abs_diff": atr_max_abs_diff,
            "nan_mismatches": atr_nan_mismatch,
            "reference_seconds": round(atr_reference_s, 6),
            "warmup_nan_bars": int(PERIOD - 1),
        },
        "chunked": chunk_results,
        "row_counts": {
            "source": int(len(frame)),
            "enriched": out_rows,
            "swings": int(len(swings)),
        },
        "timestamps": {
            "first": first_ts.isoformat(),
            "last": last_ts.isoformat(),
            "strictly_increasing": strictly_increasing,
            "unique": unique_timestamps,
        },
        "ohlcv_equal_by_column": ohlc_details,
        "swing_checks": {
            "confirmed_swings": int(len(swings)),
            "highs": int(np.count_nonzero(swings["swing"] == "HIGH")),
            "lows": int(np.count_nonzero(swings["swing"] == "LOW")),
            "first_confirmed_swing": int(confirm_idx[0]) if confirm_idx.size else None,
            "last_confirmed_swing": int(confirm_idx[-1]) if confirm_idx.size else None,
        },
        "tests_before": tests_before,
        "tests_after": tests_after,
    }

    metadata = {
        "status": "passed" if all_gates_pass else "failed",
        "created_at": now_iso(),
        "source": {
            "path": str(DATASET.relative_to(ROOT)),
            "sha256": source_sha,
            "sha256_expected": EXPECTED_SOURCE_SHA256,
            "unchanged": source_unchanged,
            "rows": int(len(frame)),
            "first_timestamp": first_ts.isoformat(),
            "last_timestamp": last_ts.isoformat(),
            "columns": list(frame.columns),
            "size_mb": mb(source_stat.st_size),
        },
        "output": {
            "directory": str(OUT_DIR.relative_to(ROOT)),
            "enriched_parquet": {
                "path": str(ENRICHED_PATH.relative_to(ROOT)),
                "rows": out_rows,
                "columns": out_columns,
                "size_mb": mb(enriched_size),
                "sha256": sha256_file(ENRICHED_PATH),
            },
            "swings_parquet": {
                "path": str(SWINGS_PATH.relative_to(ROOT)),
                "rows": int(len(swings)),
                "size_mb": mb(swings_size),
                "sha256": sha256_file(SWINGS_PATH),
            },
            "statistics_json": str(STATS_PATH.relative_to(ROOT)),
            "algorithm_config": str(CONFIG_PATH.relative_to(ROOT)),
            "checksums": str(CHECKSUMS_PATH.relative_to(ROOT)),
            "processing_report": str(PROCESSING_REPORT_PATH.relative_to(ROOT)),
        },
        "algorithm": config,
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": __import__("pyarrow").__version__,
            "numba": __import__("numba").__version__,
            "psutil": psutil.__version__,
            "processor": platform.processor(),
            "logical_cpus": psutil.cpu_count(logical=True),
            "physical_cpus": psutil.cpu_count(logical=False),
        },
        "performance": performance,
        "validation": validation,
        "statistics": {
            "path": str(STATS_PATH.relative_to(ROOT)),
            "summary": {
                "swings": int(len(swings)),
                "hh": int(class_counts.get("HH", 0)),
                "hl": int(class_counts.get("HL", 0)),
                "lh": int(class_counts.get("LH", 0)),
                "ll": int(class_counts.get("LL", 0)),
                "eqh": int(class_counts.get("EQH", 0)),
                "eql": int(class_counts.get("EQL", 0)),
                "trend_changes": int(trend_stats.get("changes", 0)),
            },
        },
        "warnings": warnings_seen,
        "errors": [],
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ #
    # report
    # ------------------------------------------------------------------ #
    report = render_report(
        metadata=metadata,
        stats=stats,
        performance=performance,
        validation=validation,
        config=config,
        tests_before=tests_before,
        tests_after=tests_after,
        gates=gates,
        all_gates_pass=all_gates_pass,
    )
    PROCESSING_REPORT_PATH.write_text(report, encoding="utf-8")
    FINAL_REPORT_PATH.write_text(report, encoding="utf-8")

    checksum_lines = []
    for path in sorted(OUT_DIR.glob("*")):
        if path.name == CHECKSUMS_PATH.name or not path.is_file():
            continue
        checksum_lines.append(f"{sha256_file(path)}  {path.name}")
    CHECKSUMS_PATH.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    sampler.stop()
    final_wall = time.perf_counter() - wall_start

    print(json.dumps(
        {
            "status": metadata["status"],
            "rows": int(len(frame)),
            "swings": int(len(swings)),
            "compute_cold_s": round(cold_compute_s, 6),
            "compute_warm_median_s": round(warm_median_s, 6),
            "throughput_warm_rows_s": round(throughput_warm, 3) if throughput_warm else None,
            "pipeline_s": round(main_pipeline_s, 6),
            "full_run_s": round(final_wall, 6),
            "peak_rss_mb": mb(overall_peak_sampled),
            "peak_wset_mb": mb(peak_wset_bytes),
            "output_mb": mb(enriched_size + swings_size),
            "all_gates_pass": all_gates_pass,
            "failed_gates": [k for k, v in gates.items() if not v],
            "output_dir": str(OUT_DIR),
        },
        indent=2,
    ))
    if not all_gates_pass:
        print("CORRECTNESS GATE FAILED")
        return 1
    return 0


# --------------------------------------------------------------------------- #
# report rendering
# --------------------------------------------------------------------------- #
def _fmt_s(value) -> str:
    if value is None:
        return "-"
    if value < 0.001:
        return f"{value * 1e6:.1f} us"
    if value < 1:
        return f"{value * 1000:.1f} ms"
    return f"{value:.3f} s"


def _fmt_mb(value) -> str:
    return "-" if value is None else f"{value:,.2f} MB"


def _fmt_int(value) -> str:
    return "-" if value is None else f"{value:,}"


def _fmt_pct(value) -> str:
    return "-" if value is None else f"{value:.2f}%"


def _fmt_rows_s(value) -> str:
    if value is None:
        return "-"
    if value >= 1e6:
        return f"{value / 1e6:.2f} M rows/s"
    if value >= 1e3:
        return f"{value / 1e3:.2f} k rows/s"
    return f"{value:.1f} rows/s"


def render_report(*, metadata, stats, performance, validation, config, tests_before,
                  tests_after, gates, all_gates_pass) -> str:
    p = performance
    c = p["compute"]
    cpu = p["cpu"]
    mem = p["memory"]
    io = p["io"]
    sw = stats["swings"]
    trend = stats["trend"]
    delays = stats["confirmation_delays"]
    atr = stats["atr"]
    gaps = stats["gaps_and_abnormal"]
    sessions = stats["sessions"]["by_confirmation"]
    classes = sw["classification_counts"]
    class_total = sw["total"]

    lines: list[str] = []
    lines.append("# BONZO full-history market-structure processing\n")
    lines.append(f"Generated: {metadata['created_at']}  ")
    lines.append(f"Source: `{metadata['source']['path']}`  ")
    lines.append(
        f"Coverage: **{metadata['source']['first_timestamp']}** to "
        f"**{metadata['source']['last_timestamp']}**  "
    )
    lines.append(
        f"Rows: **{_fmt_int(metadata['source']['rows'])}** "
        f"(enriched output: **{_fmt_int(metadata['output']['enriched_parquet']['rows'])}**)  "
    )
    lines.append(f"Status: **{'PASSED' if all_gates_pass else 'FAILED'}**\n")

    lines.append("## 1. Executive summary\n")
    lines.append(
        f"The single-pass Numba kernel processed all {_fmt_int(metadata['source']['rows'])} "
        f"M5 candles in **{_fmt_s(c['cold_first_call_seconds'])}** on its first call "
        f"(including cached JIT load) and **{_fmt_s(c['warm_median_seconds'])}** warm "
        f"(median of {c['warm_runs']} runs). Warm throughput was "
        f"**{_fmt_rows_s(c['warm_throughput_rows_s'])}**. The complete measured read -> "
        f"compute -> enrich -> write -> integrity-check pipeline took "
        f"**{_fmt_s(p['main_pipeline_seconds'])}** "
        f"({_fmt_rows_s(c['pipeline_throughput_rows_s'])} end-to-end).\n"
    )
    lines.append(
        f"All {sum(1 for v in gates.values() if v)}/{len(gates)} gates passed. The source "
        "Parquet hash was unchanged, all OHLCV values round-tripped exactly, and full-batch "
        "and chunked processing produced identical output hashes. No Random Forest training "
        "was started and no algorithm parameter was changed.\n"
    )

    lines.append("## 2. Configuration and environment\n")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    lines.append(f"| Instrument / timeframe | XAUUSD M5, BID |")
    lines.append(f"| ATR | Wilder period {config['atr']['period']}, {config['atr']['warmup']} |")
    lines.append(f"| Reversal | {config['reversal']['multiplier']}x ATR, close confirmation |")
    lines.append(f"| Initial leg | {config['structure']['initial_leg']} |")
    lines.append(f"| Labels | HH/LH/EQH highs, HL/LL/EQL lows; first high/low unclassified |")
    lines.append(f"| Trend timing | Confirmation bar only (no look-ahead) |")
    lines.append(f"| Engine | {config['execution']['selected_engine']} |")
    lines.append(f"| Threads per series | {config['execution']['threads_per_series']} |")
    lines.append(f"| Python | {metadata['environment']['python'].splitlines()[0]} |")
    lines.append(f"| NumPy / pandas / PyArrow | {metadata['environment']['numpy']} / {metadata['environment']['pandas']} / {metadata['environment']['pyarrow']} |")
    lines.append(f"| Numba / psutil | {metadata['environment']['numba']} / {metadata['environment']['psutil']} |")
    lines.append(f"| Machine | {metadata['environment']['platform']} |")
    lines.append(f"| Logical / physical CPUs | {metadata['environment']['logical_cpus']} / {metadata['environment']['physical_cpus']} |")
    lines.append("")

    lines.append("## 3. Outputs and checksums\n")
    lines.append("| File | Rows | Size | SHA-256 |")
    lines.append("|---|---:|---:|---|")
    for label, key in (
        ("Enriched per-bar Parquet", "enriched_parquet"),
        ("Confirmed swings Parquet", "swings_parquet"),
    ):
        item = metadata["output"][key]
        lines.append(
            f"| {label} | {_fmt_int(item['rows'])} | {_fmt_mb(item['size_mb'])} | "
            f"`{item['sha256']}` |"
        )
    lines.append("")
    lines.append(
        f"All output files are in `{metadata['output']['directory'].replace(chr(92), '/')}/`. "
        f"`checksums.sha256` covers every file in that directory. "
        f"Source SHA-256 remained `{metadata['source']['sha256']}`.\n"
    )

    lines.append("## 4. Measured processing performance\n")
    lines.append("| Phase | Time |")
    lines.append("|---|---:|")
    for name, seconds in p["phases_seconds"].items():
        pretty = name.removesuffix("_s").replace("_", " ")
        lines.append(f"| {pretty} | {_fmt_s(seconds)} |")
    lines.append(f"| **Main pipeline** (hash + read + compute + enrich + write + integrity) | **{_fmt_s(p['main_pipeline_seconds'])}** |")
    lines.append(f"| Full run incl. before/after tests | {_fmt_s(p['full_run_seconds_including_tests'])} |")
    lines.append("")
    lines.append(
        "The full-run figure is measured through both test suites. Writing metadata, the "
        "report and the checksum file happens afterwards; the script prints the final total "
        "wall time on exit.\n"
    )
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Cold first call (includes cached JIT load) | {_fmt_s(c['cold_first_call_seconds'])} |")
    lines.append(f"| Warm median ({c['warm_runs']} runs) | {_fmt_s(c['warm_median_seconds'])} |")
    lines.append(f"| Warm min / max | {_fmt_s(c['warm_min_seconds'])} / {_fmt_s(c['warm_max_seconds'])} |")
    lines.append(f"| Cold throughput | {_fmt_rows_s(c['cold_throughput_rows_s'])} |")
    lines.append(f"| Warm throughput | {_fmt_rows_s(c['warm_throughput_rows_s'])} |")
    lines.append(f"| End-to-end throughput (main pipeline) | {_fmt_rows_s(c['pipeline_throughput_rows_s'])} |")
    lines.append(f"| Compute CPU utilisation (cold) | {_fmt_pct(cpu['cold_compute_utilization_percent'])} |")
    lines.append(f"| Compute CPU utilisation (warm) | {_fmt_pct(cpu['warm_compute_utilization_percent'])} |")
    lines.append(f"| Pipeline CPU utilisation | {_fmt_pct(cpu['pipeline_utilization_percent'])} |")
    lines.append(f"| RSS after imports | {_fmt_mb(mem['rss_after_imports_mb'])} |")
    lines.append(f"| Sampled peak RSS (through enrichment and writes) | {_fmt_mb(mem['sampled_peak_main_mb'])} |")
    lines.append(f"| Sampled peak RSS (whole run) | {_fmt_mb(mem['sampled_peak_total_mb'])} |")
    lines.append(f"| Process peak working set | {_fmt_mb(mem['peak_wset_mb'])} |")
    lines.append(f"| Source Parquet read | {_fmt_s(io['source_read_seconds'])} ({io['source_read_mb_s']:.2f} MB/s) |")
    lines.append(f"| Enriched Parquet write | {_fmt_s(io['enriched_write_seconds'])} ({io['enriched_write_mb_s']:.2f} MB/s) |")
    lines.append(f"| Enriched output size | {_fmt_mb(io['output_enriched_size_mb'])} |")
    lines.append(f"| Swings output size | {_fmt_mb(io['output_swings_size_mb'])} |")
    lines.append(f"| Total output size | {_fmt_mb(io['output_total_size_mb'])} |")
    lines.append("")
    lines.append(
        "Peak RSS values are direct process measurements. The single-series kernel is "
        "serial, so the compute phases consume about one logical core "
        f"(warm {cpu['warm_compute_utilization_percent']:.2f}% of one core in this run). "
        "The pipeline figure is process CPU-time divided by wall time across all threads; "
        "it can exceed 100% because PyArrow uses multiple cores while writing, not because "
        "the kernel is parallel.\n"
    )
    lines.append(
        f"Warnings: {len(p['warnings'])}; errors: {len(p['errors'])}."
    )
    if p["warnings"]:
        lines.append("")
        for item in p["warnings"]:
            lines.append(f"- {item}")
    lines.append("")

    lines.append("## 5. Data integrity and correctness gates\n")
    lines.append("| Gate | Result |")
    lines.append("|---|---|")
    for name, ok in gates.items():
        lines.append(f"| {name.replace('_', ' ')} | {'PASS' if ok else 'FAIL'} |")
    lines.append("")
    lines.append(
        f"- Source rows: **{_fmt_int(validation['row_counts']['source'])}**; enriched rows: "
        f"**{_fmt_int(validation['row_counts']['enriched'])}**; swing rows: "
        f"**{_fmt_int(validation['row_counts']['swings'])}**."
    )
    lines.append(
        f"- Timestamps match exactly, are strictly increasing and unique: "
        f"**{validation['timestamps']['strictly_increasing']}** / "
        f"**{validation['timestamps']['unique']}**."
    )
    lines.append(
        f"- OHLCV columns preserved exactly: "
        f"**{all(validation['ohlcv_equal_by_column'].values())}**."
    )
    lines.append(
        f"- ATR bit-identical to the pure sequential reference: "
        f"**{validation['atr']['bit_identical_to_reference']}** "
        f"(max abs diff {validation['atr']['max_abs_diff']}, NaN mismatches "
        f"{validation['atr']['nan_mismatches']})."
    )
    lines.append(
        f"- Confirmed swings: **{_fmt_int(validation['swing_checks']['confirmed_swings'])}** "
        f"({_fmt_int(validation['swing_checks']['highs'])} highs, "
        f"{_fmt_int(validation['swing_checks']['lows'])} lows)."
    )
    for chunk, item in validation["chunked"].items():
        lines.append(
            f"- Chunk size {_fmt_int(int(chunk))}: **{'IDENTICAL' if item['identical'] else 'MISMATCH'}** "
            f"({item['chunks']} chunks, {_fmt_s(item['seconds'])}, "
            f"ATR max abs diff {item['atr_max_abs_diff']})."
        )
    lines.append(
        f"- Batch determinism (cold vs {WARM_RUNS} warm hashes): "
        f"**{validation['deterministic_warm_hashes_match']}**."
    )
    lines.append("")
    lines.append("### Test suite\n")
    lines.append(
        f"- Before processing: **{'PASS' if tests_before['passed'] else 'FAIL'}** "
        f"({tests_before['seconds']:.2f} s)."
    )
    lines.append(
        f"- After processing: **{'PASS' if tests_after['passed'] else 'FAIL'}** "
        f"({tests_after['seconds']:.2f} s)."
    )
    lines.append(f"- Before output: `{tests_before['stdout_tail'].splitlines()[-1] if tests_before['stdout_tail'] else '-'}`")
    lines.append(f"- After output: `{tests_after['stdout_tail'].splitlines()[-1] if tests_after['stdout_tail'] else '-'}`")
    lines.append("")

    lines.append("## 6. Structural statistics\n")
    lines.append("### 6.1 Swing classifications\n")
    lines.append("| Classification | Count | Share of confirmed swings |")
    lines.append("|---|---:|---:|")
    for name in ("HH", "HL", "LH", "LL", "EQH", "EQL"):
        n = int(classes.get(name, 0))
        lines.append(f"| {name} | {_fmt_int(n)} | {n / class_total:.2%} |")
    unclassified = class_total - sum(int(classes.get(k, 0)) for k in ("HH", "HL", "LH", "LL", "EQH", "EQL"))
    lines.append(f"| Unclassified (first high/low) | {_fmt_int(unclassified)} | {unclassified / class_total:.2%} |")
    lines.append(f"| **Total** | **{_fmt_int(class_total)}** | **100.00%** |")
    lines.append("")

    lines.append("### 6.2 Trend distribution\n")
    lines.append("| Trend | Bars | Share |")
    lines.append("|---|---:|---:|")
    for name in ("BULLISH", "BEARISH", "TRANSITIONAL", "UNDETERMINED"):
        n = int(trend["counts"].get(name, 0))
        lines.append(f"| {name} | {_fmt_int(n)} | {trend['fractions'].get(name, 0):.2%} |")
    lines.append(f"| **Total** | **{_fmt_int(trend['bars'])}** | **100.00%** |")
    lines.append("")
    lines.append(
        f"Trend changes: **{_fmt_int(trend['changes'])}**; contiguous trend runs: "
        f"**{_fmt_int(trend['runs'])}**; median run length "
        f"**{trend['run_length_bars']['median']:.1f} bars**.\n"
    )

    lines.append("### 6.3 Swing confirmation delays\n")
    lines.append("| Measure | Bars | Minutes |")
    lines.append("|---|---:|---:|")
    for key, label in (
        ("min", "Minimum"),
        ("p25", "25th percentile"),
        ("median", "Median"),
        ("p75", "75th percentile"),
        ("p90", "90th percentile"),
        ("p95", "95th percentile"),
        ("p99", "99th percentile"),
        ("max", "Maximum"),
        ("mean", "Mean"),
    ):
        lines.append(
            f"| {label} | {delays['overall_bars'][key]:.2f} | {delays['overall_minutes'][key]:.2f} |"
        )
    lines.append("")
    lines.append(
        "Delay is measured from the price-extreme bar to the confirmation bar. "
        "Minutes can exceed bars x 5 when a market gap lies between them."
    )
    lines.append("")
    lines.append("Longest five confirmation delays (ranked by bar count):")
    lines.append("")
    lines.append("| Swing | Class | Extreme (UTC) | Confirmation (UTC) | Bars | Minutes |")
    lines.append("|---|---|---|---|---:|---:|")
    for row in delays["longest"]:
        lines.append(
            f"| {row['swing']} | {row['classification']} | {row['extreme_time']} | "
            f"{row['confirm_time']} | {row['delay_bars']} | {row['delay_minutes']:.2f} |"
        )
    lines.append("")
    lines.append("Longest five confirmation delays (ranked by elapsed minutes):")
    lines.append("")
    lines.append("| Swing | Class | Extreme (UTC) | Confirmation (UTC) | Bars | Minutes |")
    lines.append("|---|---|---|---|---:|---:|")
    for row in delays["longest_by_minutes"]:
        lines.append(
            f"| {row['swing']} | {row['classification']} | {row['extreme_time']} | "
            f"{row['confirm_time']} | {row['delay_bars']} | {row['delay_minutes']:.2f} |"
        )
    lines.append("")

    lines.append("### 6.4 Swing frequency by UTC session\n")
    lines.append("| Session | Bars | Confirmed swings | Share | Swings / 1,000 bars |")
    lines.append("|---|---:|---:|---:|---:|")
    for name in [n for n in SESSION_ORDER if n in sessions]:
        item = sessions[name]
        lines.append(
            f"| {name} | {_fmt_int(item['bars'])} | {_fmt_int(item['swings'])} | "
            f"{item['fraction_of_swings']:.2%} | {item['swings_per_1000_bars']:.2f} |"
        )
    lines.append("")
    lines.append(
        "Sessions are fixed UTC clock buckets for description only; exchange DST rules "
        "are not modelled and no algorithm behaviour depends on them."
    )
    lines.append("")

    lines.append("### 6.5 ATR distribution\n")
    lines.append("| Measure | ATR (USD) | ATR / close (%) |")
    lines.append("|---|---:|---:|")
    for key, label in (
        ("min", "Minimum"),
        ("p1", "1st percentile"),
        ("p5", "5th percentile"),
        ("p25", "25th percentile"),
        ("median", "Median"),
        ("p75", "75th percentile"),
        ("p95", "95th percentile"),
        ("p99", "99th percentile"),
        ("max", "Maximum"),
        ("mean", "Mean"),
        ("std", "Standard deviation"),
    ):
        lines.append(
            f"| {label} | {atr['usd'][key]:.4f} | {atr['percent_of_close'][key]:.4f} |"
        )
    lines.append("")
    lines.append(
        f"Valid ATR bars: **{_fmt_int(atr['valid_bars'])}**; warm-up NaNs: "
        f"**{atr['warmup_nan_bars']}**. ATR at confirmation median: "
        f"**{atr['at_confirmation']['median']:.4f} USD**.\n"
    )

    lines.append("### 6.6 Gaps and abnormal observations around structural events\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Gaps (timestamp diff > 5 min) | {_fmt_int(gaps['gap_count_from_timestamps'])} |")
    lines.append(f"| Gaps in validation file | {_fmt_int(gaps['gap_count_from_validation'])} |")
    lines.append(f"| Flagged rows (jump/range) | {_fmt_int(gaps['flagged_rows'])} |")
    lines.append(f"| Abnormal-range rows | {_fmt_int(gaps['abnormal_range_rows'])} |")
    lines.append(f"| Zero-range candles | {_fmt_int(gaps['zero_range_candles'])} |")
    lines.append(f"| Base rate: bar near a gap (+/-5) | {gaps['base_rates']['near_gap_bar_fraction']:.2%} |")
    lines.append(f"| Base rate: flagged row | {gaps['base_rates']['flagged_rows_fraction']:.2%} |")
    lines.append(f"| Base rate: abnormal range | {gaps['base_rates']['abnormal_ranges_fraction']:.2%} |")
    lines.append(f"| Base rate: zero range | {gaps['base_rates']['zero_range_fraction']:.2%} |")
    lines.append("")
    lines.append("| Structural event | Swings | Share |")
    lines.append("|---|---:|---:|")
    labels = {
        "gap_near_extreme": "Gap within +/-5 bars of extreme",
        "gap_near_confirmation": "Gap within +/-5 bars of confirmation",
        "gap_on_extreme_bar": "Extreme bar is first bar after a gap",
        "gap_on_confirmation_bar": "Confirmation bar is first bar after a gap",
        "flagged_extreme": "Extreme bar flagged (jump/range)",
        "flagged_confirmation": "Confirmation bar flagged (jump/range)",
        "abnormal_range_extreme": "Extreme bar abnormal range",
        "abnormal_range_confirmation": "Confirmation bar abnormal range",
        "zero_range_extreme": "Extreme bar zero range",
        "zero_range_confirmation": "Confirmation bar zero range",
        "any_flagged_or_abnormal_at_extreme_or_confirmation": "Any flag/abnormal at extreme or confirmation",
    }
    for key, label in labels.items():
        item = gaps["around_swings"][key]
        lines.append(f"| {label} | {_fmt_int(item['count'])} | {item['fraction_of_swings']:.2%} |")
    lines.append("")
    lines.append("Gap classes:")
    lines.append("")
    lines.append("| Class | Count |")
    lines.append("|---|---:|")
    for name, n in sorted(gaps["gap_classes"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {name} | {_fmt_int(n)} |")
    lines.append("")
    lines.append("Longest gaps:")
    lines.append("")
    lines.append("| From | To | Minutes | Class |")
    lines.append("|---|---|---:|---|")
    for row in gaps["examples_longest_gaps"]:
        lines.append(
            f"| {row['from']} | {row['to']} | {row['gap_minutes']:.1f} | {row['class']} |"
        )
    lines.append("")
    lines.append("Observations (descriptive only; the algorithm was not changed):\n")
    for item in stats["observations"]:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## 7. Integrity notes and limitations\n")
    lines.append("- The source Parquet file is opened read-only and its SHA-256 is unchanged.")
    lines.append("- No candles were added, removed, filled, interpolated or reordered.")
    lines.append("- The enriched file keeps every source row and all original OHLCV columns exactly.")
    lines.append("- Structural fields are published on confirmation bars; extreme timestamps remain separate.")
    lines.append("- The serial kernel uses one core by design; parallel processes only help independent series.")
    lines.append("- Session buckets and gap/abnormal comparisons are descriptive, not causal.")
    lines.append("- No Random Forest training, MT5 connection, trade execution or parameter change was performed.")
    lines.append("")
    lines.append("## 8. Reproduction\n")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe BONZO\scripts\process_full_history.py")
    lines.append("```")
    lines.append("")
    lines.append("The script verifies the source hash, runs the complete test suite before and after, writes the outputs, and fails if any integrity gate is false.")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
