"""Full-history Fractal / Pivot (2L/2R) market-structure processing.

Independent of the ATR engine.  Reads the immutable XAUUSD M5 dataset and writes
only to ``BONZO/data/processed/market_structure/pivot_2l2r/``.

Run from the repository root:

    .\\.venv\\Scripts\\python.exe BONZO/scripts/process_pivot_history.py
"""

from __future__ import annotations

import gc
import hashlib
import json
import platform
import sys
import threading
import time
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

from bonzo.pivot_structure import (  # noqa: E402
    PivotConfig,
    build_structure,
    build_structural_series,
    detect_raw_pivots,
    process_candles,
)
from bonzo.pivot_structure.classification import (  # noqa: E402
    CLASS_EQH,
    CLASS_EQL,
    CLASS_HH,
    CLASS_HL,
    CLASS_LH,
    CLASS_LL,
    DROP_DUAL,
    DROP_EQUAL_EXTREME,
    DROP_LESS_EXTREME,
    TREND_ORDER,
)
from bonzo.pivot_structure.detector import RAW_COLUMNS  # noqa: E402

DATASET = ROOT / "xauusd_dataset" / "processed" / "xauusd_m5.parquet"
GAPS_CSV = ROOT / "xauusd_dataset" / "validation" / "gaps.csv"
OUT_DIR = BONZO / "data" / "processed" / "market_structure" / "pivot_2l2r"
REPORTS_DIR = BONZO / "reports"

STRUCTURE_PATH = OUT_DIR / "pivot_structure.parquet"
RAW_PATH = OUT_DIR / "raw_pivots.parquet"
CONFIG_PATH = OUT_DIR / "algorithm_config.json"
METADATA_PATH = OUT_DIR / "metadata.json"
STATS_PATH = OUT_DIR / "statistics.json"
CHECKSUMS_PATH = OUT_DIR / "checksums.sha256"
REPORT_PATH = OUT_DIR / "processing_report.md"

EXPECTED_ROWS = 1_700_699
EXPECTED_SOURCE_SHA256 = (
    "9ff187b94fdece1ccd1648618f26c8885a0aa6dbb10c4266dc9ce54e04020f7d"
)
SOURCE_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
PERFORMANCE = {}

try:
    import psutil
except Exception:  # pragma: no cover - optional benchmark helper
    psutil = None


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialise {type(value)!r}")


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def size_mb(path: Path) -> float:
    return round(path.stat().st_size / 1024**2, 3)


def distribution(values) -> dict:
    arr = np.asarray(values, dtype=np.float64)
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


def counts(values) -> dict[str, int]:
    result = pd.Series(values).value_counts(dropna=False)
    return {str(key): int(value) for key, value in result.items()}


def fraction(counts_map: dict[str, int], total: int) -> dict[str, float]:
    if total == 0:
        return {key: 0.0 for key in counts_map}
    return {key: value / total for key, value in counts_map.items()}


class RssSampler(threading.Thread):
    def __init__(self, interval: float = 0.02) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak = 0
        self.proc = psutil.Process() if psutil is not None else None

    def run(self) -> None:
        if self.proc is None:
            return
        while not self.stop_event.is_set():
            try:
                self.peak = max(self.peak, int(self.proc.memory_info().rss))
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> int:
        self.stop_event.set()
        self.join(timeout=2)
        if self.proc is not None:
            try:
                return max(self.peak, int(self.proc.memory_info().rss))
            except Exception:
                pass
        return self.peak


def algorithm_config(config: PivotConfig) -> dict:
    return {
        "name": "BONZO Fractal / Pivot (2L/2R) market structure",
        "package_version": bonzo.__version__,
        "pipeline": "pivot_2l2r",
        "instrument": "XAUUSD",
        "timeframe": "M5",
        "price_side": "BID",
        "input": {
            "path": relative(DATASET),
            "required_columns": list(SOURCE_COLUMNS),
            "rows": EXPECTED_ROWS,
            "timestamp_semantics": "candle open timestamp, UTC",
        },
        "pivot": config.to_dict(),
        "strict_comparisons": {
            "pivot_high": "high[i] > high[i-k] for k in 1..left and high[i] > high[i+k] for k in 1..right",
            "pivot_low": "low[i] < low[i-k] for k in 1..left and low[i] < low[i+k] for k in 1..right",
            "equality_is_not_a_pivot": True,
            "no_greater_or_equal_fallback": True,
        },
        "confirmation": {
            "rule": "candle i+right must be complete before the pivot is emitted",
            "available_at": "close of candle i+right",
            "confirmation_delay_bars": config.right,
            "nominal_minutes": 5 * config.right,
            "note": "wall-clock delay can exceed the nominal value across timestamp gaps",
            "never_emitted_before_confirmation": True,
        },
        "classification": {
            "reference": "previous accepted structural pivot of the same type only",
            "high_labels": ["HH", "LH", "EQH"],
            "low_labels": ["HL", "LL", "EQL"],
            "first_high": "unclassified",
            "first_low": "unclassified",
            "equality_tolerance": config.equality_tolerance,
            "equality_tolerance_units": "price",
            "comparison": "price > previous + tolerance => HH/HL; price < previous - tolerance => LH/LL; otherwise EQH/EQL",
        },
        "structural_sequence": {
            "alternating": True,
            "same_type_policy": "buffer consecutive same-type raw pivots, then retain the most extreme before an opposite pivot",
            "high_tie": "earliest pivot index wins",
            "low_tie": "earliest pivot index wins",
            "dropped_same_type": "retained in raw_pivots.parquet with drop_reason",
            "sequence_number": "1-based on accepted structural points only",
            "publication": "accepted point is attached to its own confirmation candle (i+right)",
        },
        "dual_pivot": {
            "definition": "a candle whose high and low are both strict pivots in the same window",
            "policy": "retained in raw_pivots.parquet, excluded from the alternating structural sequence, flagged as dual_pivot and drop_reason=dual_pivot_ambiguous",
            "reason": "M5 OHLC cannot reveal whether the high or low formed first inside the candle",
        },
        "trend": {
            "labels": list(TREND_ORDER),
            "rule": "HH+HL => BULLISH; LH+LL => BEARISH; both sides classified otherwise => TRANSITIONAL; missing a class => UNDETERMINED",
            "transition_flag": "true when an established trend changes; the initial UNDETERMINED -> classified change is not flagged",
            "publication": "value stored on the confirmation candle and carried forward",
        },
        "timestamp_gaps": {
            "policy": "no resampling, no filling, no synthetic candles",
            "annotation": "gaps.csv is used only to mark candle flags",
            "note": "pivots may span a gap; confirmation is bar-based, not wall-clock based",
        },
        "determinism": {
            "stable_sort_keys": ["confirm_index", "pivot_index", "pivot_type"],
            "tie_break": "earliest pivot index and lowest raw_id",
            "randomness": False,
        },
    }


def chunked_equality(left: np.ndarray, right: np.ndarray, label: str) -> bool:
    if len(left) != len(right):
        raise AssertionError(f"{label}: length mismatch")
    step = 200_000
    for start in range(0, len(left), step):
        end = min(start + step, len(left))
        if not np.array_equal(left[start:end], right[start:end], equal_nan=True):
            raise AssertionError(f"{label}: values differ near rows {start}-{end}")
    return True


def validate_outputs(
    source: pd.DataFrame,
    series: pd.DataFrame,
    raw: pd.DataFrame,
    accepted: pd.DataFrame,
    config: PivotConfig,
) -> dict[str, object]:
    checks: dict[str, object] = {}

    for column in SOURCE_COLUMNS:
        lhs = source[column].to_numpy(copy=False)
        rhs = series[column].to_numpy(copy=False)
        if column == "timestamp":
            if not np.array_equal(
                pd.DatetimeIndex(lhs).asi8, pd.DatetimeIndex(rhs).asi8
            ):
                raise AssertionError("source timestamp values changed")
        else:
            chunked_equality(
                np.asarray(lhs, dtype=np.float64),
                np.asarray(rhs, dtype=np.float64),
                f"source {column}",
            )
    checks["source_ohlcv_preserved_exactly"] = True

    raw_ids = raw["raw_id"].to_numpy(dtype=np.int64)
    if len(np.unique(raw_ids)) != len(raw_ids):
        raise AssertionError("raw_id is not unique")
    checks["raw_ids_unique"] = True

    if raw["accepted"].sum() != len(accepted):
        raise AssertionError("accepted flag and accepted table disagree")
    checks["accepted_count_matches_flag"] = True

    if accepted["dual_pivot"].any():
        raise AssertionError("a dual pivot entered the structural sequence")
    checks["no_dual_pivot_in_structure"] = True

    sequence = accepted["structural_sequence"].to_numpy(dtype=np.int64)
    if not np.array_equal(sequence, np.arange(1, len(sequence) + 1)):
        raise AssertionError("structural sequence is not contiguous from 1")
    checks["structural_sequence_contiguous"] = True

    types = accepted["pivot_type"].to_numpy(dtype=object)
    if len(types) > 1 and np.any(types[1:] == types[:-1]):
        raise AssertionError("structural sequence does not alternate")
    checks["structural_sequence_alternates"] = True

    confirm = accepted["confirm_index"].to_numpy(dtype=np.int64)
    if np.any(np.diff(confirm) < 0):
        raise AssertionError("accepted confirmation indices are not monotonic")
    checks["accepted_confirmations_monotonic"] = True

    if np.any(accepted["confirm_index"] != accepted["pivot_index"] + config.right):
        raise AssertionError("confirmation index is not pivot_index + right")
    checks["confirmation_index_rule"] = True

    source_ts = source["timestamp"].to_numpy(dtype="datetime64[ms]")
    confirm_ts = accepted["confirm_time"].to_numpy(dtype="datetime64[ms]")
    if not np.array_equal(source_ts[confirm], confirm_ts):
        raise AssertionError("confirm_time does not match the confirmation candle")
    checks["confirm_time_matches_candle"] = True

    pivot_index = raw["pivot_index"].to_numpy(dtype=np.int64)
    pivot_price = raw["pivot_price"].to_numpy(dtype=np.float64)
    high = source["high"].to_numpy(dtype=np.float64)
    low = source["low"].to_numpy(dtype=np.float64)
    high_rows = raw["pivot_type"].to_numpy(dtype=object) == "HIGH"
    if not np.array_equal(pivot_price[high_rows], high[pivot_index[high_rows]]):
        raise AssertionError("a high pivot price does not equal the source high")
    if not np.array_equal(pivot_price[~high_rows], low[pivot_index[~high_rows]]):
        raise AssertionError("a low pivot price does not equal the source low")
    checks["pivot_prices_match_source_high_low"] = True

    # Every raw pivot is either accepted or carries an explicit drop reason.
    unexplained = raw.loc[
        (~raw["accepted"]) & (raw["drop_reason"].astype(str) == "")
    ]
    if len(unexplained):
        raise AssertionError(f"{len(unexplained)} raw pivots have no disposition")
    checks["every_raw_pivot_has_disposition"] = True

    known_reasons = {DROP_DUAL, DROP_LESS_EXTREME, DROP_EQUAL_EXTREME}
    unknown = set(raw.loc[~raw["accepted"], "drop_reason"].astype(str)) - known_reasons
    if unknown:
        raise AssertionError(f"unknown drop reasons: {sorted(unknown)}")
    checks["drop_reasons_known"] = True

    # Publication is causal: no structural value before the confirmation bar.
    published = series.loc[series["structural_published"]]
    if not np.array_equal(
        published["confirm_index"].to_numpy(dtype=np.int64),
        np.flatnonzero(series["structural_published"].to_numpy()),
    ):
        raise AssertionError("structural publication index mismatch")
    checks["publication_on_confirmation_bar_only"] = True

    if series["structural_published"].sum() != len(accepted):
        raise AssertionError("publication count differs from accepted points")
    checks["publication_count_matches_accepted"] = True

    if series["timestamp"].duplicated().any():
        raise AssertionError("output timestamps are duplicated")
    checks["timestamps_unique"] = True

    return checks


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = PivotConfig()
    print(f"Output directory: {relative(OUT_DIR)}")

    source_sha_before = sha256_file(DATASET)
    if source_sha_before != EXPECTED_SOURCE_SHA256:
        raise SystemExit(
            "source checksum changed before processing: "
            f"{source_sha_before} != {EXPECTED_SOURCE_SHA256}"
        )

    sampler = RssSampler()
    sampler.start()
    started = time.perf_counter()

    t0 = time.perf_counter()
    source = pd.read_parquet(DATASET)
    PERFORMANCE["read_seconds"] = round(time.perf_counter() - t0, 4)
    if len(source) != EXPECTED_ROWS:
        raise SystemExit(f"unexpected source row count: {len(source):,}")
    if tuple(source.columns) != SOURCE_COLUMNS:
        raise SystemExit(f"unexpected source columns: {tuple(source.columns)}")
    if not pd.DatetimeIndex(source["timestamp"]).is_monotonic_increasing:
        raise SystemExit("source timestamps are not chronological")
    if source["timestamp"].duplicated().any():
        raise SystemExit("source timestamps are duplicated")

    gaps = pd.read_csv(GAPS_CSV)
    for column in ("from", "to"):
        gaps[column] = pd.to_datetime(gaps[column], utc=True)

    print("Detecting raw pivots ...", flush=True)
    t0 = time.perf_counter()
    raw_core = detect_raw_pivots(source, config)
    PERFORMANCE["detection_seconds"] = round(time.perf_counter() - t0, 4)
    print(f"  raw pivots: {len(raw_core):,}", flush=True)

    print("Building structural sequence ...", flush=True)
    t0 = time.perf_counter()
    raw, accepted = build_structure(raw_core, config)
    PERFORMANCE["structure_seconds"] = round(time.perf_counter() - t0, 4)
    print(f"  accepted structural points: {len(accepted):,}", flush=True)

    print("Building per-candle structural output ...", flush=True)
    t0 = time.perf_counter()
    series = build_structural_series(source, raw, accepted, config, gaps)
    PERFORMANCE["series_seconds"] = round(time.perf_counter() - t0, 4)

    # Parity guard: the public pipeline entry point must produce identical rows.
    t0 = time.perf_counter()
    direct = process_candles(source, config, gaps)
    PERFORMANCE["full_pipeline_seconds"] = round(time.perf_counter() - t0, 4)
    if len(direct.series) != len(series):
        raise AssertionError("process_candles parity failed on row count")
    for column in ("pivot_type", "classification", "structural_sequence", "trend"):
        left = direct.series[column].astype(object).fillna("").astype(str)
        right = series[column].astype(object).fillna("").astype(str)
        if not left.equals(right):
            raise AssertionError(f"process_candles parity failed on {column}")
    del direct
    gc.collect()

    print("Validating outputs ...", flush=True)
    t0 = time.perf_counter()
    checks = validate_outputs(source, series, raw, accepted, config)
    PERFORMANCE["validation_seconds"] = round(time.perf_counter() - t0, 4)

    print("Writing Parquet ...", flush=True)
    t0 = time.perf_counter()
    structure_tmp = STRUCTURE_PATH.with_suffix(".parquet.tmp")
    raw_tmp = RAW_PATH.with_suffix(".parquet.tmp")
    series.to_parquet(structure_tmp, index=False, compression="zstd")
    raw.to_parquet(raw_tmp, index=False, compression="zstd")
    structure_tmp.replace(STRUCTURE_PATH)
    raw_tmp.replace(RAW_PATH)
    PERFORMANCE["write_seconds"] = round(time.perf_counter() - t0, 4)

    # Statistics -----------------------------------------------------------
    raw_high = raw.loc[raw["pivot_type"] == "HIGH"]
    raw_low = raw.loc[raw["pivot_type"] == "LOW"]
    accepted_classes = counts(accepted["classification"])
    accepted_class_total = len(accepted)
    accepted_type_counts = counts(accepted["pivot_type"])
    all_classes = {
        "HH": int((accepted["classification"] == CLASS_HH).sum()),
        "HL": int((accepted["classification"] == CLASS_HL).sum()),
        "LH": int((accepted["classification"] == CLASS_LH).sum()),
        "LL": int((accepted["classification"] == CLASS_LL).sum()),
        "EQH": int((accepted["classification"] == CLASS_EQH).sum()),
        "EQL": int((accepted["classification"] == CLASS_EQL).sum()),
        "UNCLASSIFIED": int((accepted["classification"].astype(str) == "").sum()),
    }

    dual_mask = raw["dual_pivot"].to_numpy(dtype=bool)
    dual_events = int(
        raw.loc[dual_mask, "pivot_index"].nunique()
    )
    delay = raw["confirmation_delay_minutes"].to_numpy(dtype=np.float64)
    nominal = 5 * config.right
    delay_across_gaps = int(np.count_nonzero(delay > nominal + 1e-9))

    trend_counts = counts(series["trend"])
    trend_transitions = int(series["trend_transition"].sum())
    gap_before = int(series["timestamp_gap_before"].sum())
    gap_after = int(series["timestamp_gap_after"].sum())
    gap_candles = int((series["timestamp_gap_before"] | series["timestamp_gap_after"]).sum())
    invalid = int(series["invalid_ohlc"].sum())

    accepted_year = pd.DatetimeIndex(accepted["pivot_time"]).year
    raw_year = pd.DatetimeIndex(raw["pivot_time"]).year

    stats = {
        "generated_at": now_iso(),
        "dataset": {
            "rows": int(len(series)),
            "first_timestamp": source["timestamp"].iloc[0].isoformat(),
            "last_timestamp": source["timestamp"].iloc[-1].isoformat(),
            "columns": list(SOURCE_COLUMNS),
            "sha256": source_sha_before,
            "size_mb": size_mb(DATASET),
        },
        "pivots": {
            "raw_total": int(len(raw)),
            "raw_high": int(len(raw_high)),
            "raw_low": int(len(raw_low)),
            "accepted_structural": int(len(accepted)),
            "accepted_high": int(accepted_type_counts.get("HIGH", 0)),
            "accepted_low": int(accepted_type_counts.get("LOW", 0)),
            "dual_pivot_rows": int(dual_mask.sum()),
            "dual_pivot_events": dual_events,
            "invalid_ohlc_candles": invalid,
            "raw_per_year": {str(k): int(v) for k, v in counts(raw_year).items()},
            "accepted_per_year": {
                str(k): int(v) for k, v in counts(accepted_year).items()
            },
        },
        "accepted_class_distribution": accepted_classes,
        "accepted_class_fractions": fraction(
            accepted_classes, accepted_class_total
        ),
        "accepted_class_counts": all_classes,
        "accepted_class_fractions_named": fraction(all_classes, accepted_class_total),
        "eq_counts": {
            "EQH": all_classes["EQH"],
            "EQL": all_classes["EQL"],
            "total": all_classes["EQH"] + all_classes["EQL"],
        },
        "drop_reasons": counts(raw["drop_reason"]),
        "drop_reason_fractions": fraction(counts(raw["drop_reason"]), len(raw)),
        "trend_candle_distribution": trend_counts,
        "trend_candle_fractions": fraction(trend_counts, len(series)),
        "trend_transition_events": trend_transitions,
        "confirmation": {
            "right_bars": config.right,
            "nominal_minutes": nominal,
            "delay_minutes": distribution(delay),
            "delay_bars": distribution(raw["confirmation_delay_bars"]),
            "pivots_delayed_beyond_nominal_by_gap": delay_across_gaps,
            "maximum_delay_minutes": float(np.nanmax(delay)) if len(delay) else None,
        },
        "quality": {
            "timestamp_gaps_in_source": int(len(gaps)),
            "candles_after_a_gap": gap_before,
            "candles_before_a_gap": gap_after,
            "candles_touching_a_gap": gap_candles,
            "invalid_ohlc_candles": invalid,
            "checks": checks,
        },
        "performance": PERFORMANCE,
    }

    # Visualizer query timing ------------------------------------------------
    try:
        from bonzo.pivot_visualization.data import PivotStructureStore

        t0 = time.perf_counter()
        store = PivotStructureStore()
        store_open = time.perf_counter() - t0
        t0 = time.perf_counter()
        window = store.query_last_n(500)
        query_500 = time.perf_counter() - t0
        t0 = time.perf_counter()
        store.query_last_n(2000)
        query_2000 = time.perf_counter() - t0
        t0 = time.perf_counter()
        first_id = int(raw.loc[raw["accepted"], "raw_id"].iloc[0])
        evidence = store.pivot_evidence(first_id)
        evidence_seconds = time.perf_counter() - t0
        stats["visualizer"] = {
            "store_open_seconds": round(store_open, 4),
            "query_500_seconds": round(query_500, 4),
            "query_2000_seconds": round(query_2000, 4),
            "query_500_bars": int(window.bar_count),
            "query_500_pivots": int(len(window.pivots)),
            "evidence_seconds": round(evidence_seconds, 4),
            "evidence_pivot_type": evidence["pivot_type"],
            "max_window_bars": int(store.max_window_bars),
        }
        del store, window, evidence
    except Exception as exc:  # pragma: no cover - reported, not fatal
        stats["visualizer"] = {"error": repr(exc)}

    elapsed = time.perf_counter() - started
    peak_rss = sampler.stop()
    stats["performance"]["total_seconds"] = round(elapsed, 4)
    stats["performance"]["rows_per_second"] = round(len(series) / elapsed, 1)
    stats["performance"]["pivots_per_second"] = round(len(raw) / elapsed, 1)
    stats["performance"]["peak_rss_mb"] = (
        round(peak_rss / 1024**2, 2) if peak_rss else None
    )
    stats["performance"]["python"] = platform.python_version()
    stats["performance"]["platform"] = platform.platform()
    stats["outputs"] = {
        "pivot_structure_parquet": {
            "path": relative(STRUCTURE_PATH),
            "rows": int(len(series)),
            "columns": list(series.columns),
            "size_mb": size_mb(STRUCTURE_PATH),
            "sha256": sha256_file(STRUCTURE_PATH),
        },
        "raw_pivots_parquet": {
            "path": relative(RAW_PATH),
            "rows": int(len(raw)),
            "columns": list(raw.columns),
            "size_mb": size_mb(RAW_PATH),
            "sha256": sha256_file(RAW_PATH),
        },
    }

    config_document = algorithm_config(config)
    CONFIG_PATH.write_text(
        json.dumps(config_document, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    STATS_PATH.write_text(
        json.dumps(stats, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )

    source_sha_after = sha256_file(DATASET)
    if source_sha_after != source_sha_before:
        raise SystemExit("source checksum changed during processing")

    metadata = {
        "status": "passed" if all(checks.values()) else "failed",
        "created_at": now_iso(),
        "pipeline": "pivot_2l2r",
        "source": {
            "path": relative(DATASET),
            "sha256": source_sha_before,
            "sha256_expected": EXPECTED_SOURCE_SHA256,
            "unchanged": source_sha_after == source_sha_before,
            "rows": int(len(source)),
            "first_timestamp": source["timestamp"].iloc[0].isoformat(),
            "last_timestamp": source["timestamp"].iloc[-1].isoformat(),
            "columns": list(SOURCE_COLUMNS),
            "size_mb": size_mb(DATASET),
        },
        "output": stats["outputs"],
        "config": config_document,
        "schema": {
            "pivot_structure": {
                column: str(dtype)
                for column, dtype in series.dtypes.items()
            },
            "raw_pivots": {
                column: str(dtype) for column, dtype in raw.dtypes.items()
            },
        },
        "counts": {
            "rows": int(len(series)),
            "raw_pivots": int(len(raw)),
            "accepted_structural": int(len(accepted)),
            "dual_pivot_events": dual_events,
            "invalid_ohlc_candles": invalid,
        },
        "notes": [
            "The ATR market-structure pipeline and its artefacts were not read, modified or overwritten.",
            "The source OHLCV dataset is opened read-only and its checksum is verified before and after processing.",
            "Pivot confirmation is bar-based; wall-clock delay can exceed right*5 minutes across timestamp gaps.",
            "A dual-pivot candle is recorded in raw_pivots but excluded from the alternating structural sequence.",
            "Same-type candidates superseded before an opposite pivot remain in raw_pivots with a drop reason.",
            "Correct pivot structure does not establish profitability or a trading edge.",
        ],
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )

    report = render_report(
        stats=stats,
        config_document=config_document,
        metadata=metadata,
        source=source,
        accepted=accepted,
        raw=raw,
        series=series,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")

    # checksums covers every artefact except itself
    entries = []
    for path in (
        STRUCTURE_PATH,
        RAW_PATH,
        CONFIG_PATH,
        METADATA_PATH,
        STATS_PATH,
        REPORT_PATH,
    ):
        entries.append(f"{sha256_file(path)}  {path.name}")
    CHECKSUMS_PATH.write_text("\n".join(entries) + "\n", encoding="utf-8")

    print("\nCompleted.")
    for path in (
        STRUCTURE_PATH,
        RAW_PATH,
        CONFIG_PATH,
        METADATA_PATH,
        STATS_PATH,
        CHECKSUMS_PATH,
        REPORT_PATH,
    ):
        print(f"  {path.name:26s} {size_mb(path):9.3f} MB  {path}")
    print(f"\nPeak RSS: {stats['performance']['peak_rss_mb']} MB")
    print(f"Total: {stats['performance']['total_seconds']} s")
    print(f"Checks: {len(checks)} passed")
    print(f"Report: {REPORT_PATH}")
    return 0


def render_report(
    *,
    stats: dict,
    config_document: dict,
    metadata: dict,
    source: pd.DataFrame,
    accepted: pd.DataFrame,
    raw: pd.DataFrame,
    series: pd.DataFrame,
) -> str:
    classes = stats["accepted_class_counts"]
    class_lines = "\n".join(
        f"| {name} | {value:,} | {stats['accepted_class_fractions_named'].get(name, 0):.2%} |"
        for name, value in classes.items()
    )
    drop_lines = "\n".join(
        f"| {name or '(accepted / none)'} | {value:,} | {stats['drop_reason_fractions'].get(name, 0):.2%} |"
        for name, value in stats["drop_reasons"].items()
    )
    perf = stats["performance"]
    outputs = stats["outputs"]
    checks = stats["quality"]["checks"]
    check_lines = "\n".join(
        f"| {name} | {'PASS' if value else 'FAIL'} |" for name, value in checks.items()
    )
    max_delay = stats["confirmation"]["maximum_delay_minutes"]
    vis = stats.get("visualizer", {})

    return f"""# Fractal / Pivot (2L/2R) Processing Report

Generated: {stats['generated_at']}

This report describes an **independent** pivot pipeline. It does not import or
modify the ATR market-structure engine, its artefacts, tests or visualizer.
The source OHLCV dataset was opened read-only and verified before and after the
run. Correct pivot structure does **not** establish profitability.

## 1. Input

| Property | Value |
|---|---|
| Source | `{metadata['source']['path']}` |
| Rows | {stats['dataset']['rows']:,} |
| Coverage | {stats['dataset']['first_timestamp']} to {stats['dataset']['last_timestamp']} |
| Columns | `{', '.join(stats['dataset']['columns'])}` |
| SHA-256 before | `{metadata['source']['sha256']}` |
| SHA-256 expected | `{metadata['source']['sha256_expected']}` |
| Source unchanged | {metadata['source']['unchanged']} |

## 2. Algorithm

- **Pivot high**: `high[i] > high[i-k]` for every `k = 1..{config_document['pivot']['left']}` and
  `high[i] > high[i+k]` for every `k = 1..{config_document['pivot']['right']}`.
- **Pivot low**: symmetric with `low` and strict `<`.
- **No equality fallback**: `>=` and `<=` are never used.
- **Confirmation**: candle `i+{config_document['pivot']['right']}` must be complete. A pivot is never
  exposed earlier. Nominal delay is {config_document['confirmation']['nominal_minutes']} minutes;
  gap-crossing pivots can take longer in wall-clock time.
- **Classification**: each accepted pivot is compared with the previous accepted structural pivot
  of the same type only. Highs become HH/LH/EQH; lows become HL/LL/EQL. The first high and first
  low are unclassified. Equality tolerance is {config_document['classification']['equality_tolerance']}.
- **Sequence**: raw detections alternate through a deterministic sequencer. Consecutive same-type
  candidates are buffered and only the most extreme is retained when an opposite pivot arrives.
  Ties keep the earliest pivot. Superseded candidates stay in `raw_pivots.parquet` with a reason.
- **Dual-pivot candles**: a candle whose high and low are both strict pivots is retained raw but
  excluded from the structural sequence, because M5 OHLC cannot reveal which extreme formed first.
- **Trend**: `HH+HL => BULLISH`, `LH+LL => BEARISH`, both sides classified otherwise =>
  `TRANSITIONAL`, missing a side => `UNDETERMINED`. Values are published on the confirmation
  candle and carried forward without retroactive changes.
- **Gaps**: no resampling, filling or synthetic candles. Gaps are annotated from
  `xauusd_dataset/validation/gaps.csv`; confirmation remains bar-based.

## 3. Outputs

| File | Rows | Columns | Size (MB) | SHA-256 |
|---|---:|---:|---:|---|
| `pivot_structure.parquet` | {outputs['pivot_structure_parquet']['rows']:,} | {len(outputs['pivot_structure_parquet']['columns'])} | {outputs['pivot_structure_parquet']['size_mb']} | `{outputs['pivot_structure_parquet']['sha256']}` |
| `raw_pivots.parquet` | {outputs['raw_pivots_parquet']['rows']:,} | {len(outputs['raw_pivots_parquet']['columns'])} | {outputs['raw_pivots_parquet']['size_mb']} | `{outputs['raw_pivots_parquet']['sha256']}` |

`pivot_structure.parquet` contains the original OHLCV columns unchanged plus
pivot type, class, price, extreme/confirm timestamps and indices, structural
sequence, trend, trend transition, publication flags, raw-pivot markers and
data-quality flags.

`raw_pivots.parquet` contains every raw detection, including dual pivots and
superseded same-type candidates. `accepted` and `drop_reason` make the
disposition of every row explicit.

## 4. Counts and distributions

| Metric | Count |
|---|---:|
| Raw pivots | {stats['pivots']['raw_total']:,} |
| Raw highs | {stats['pivots']['raw_high']:,} |
| Raw lows | {stats['pivots']['raw_low']:,} |
| Accepted structural points | {stats['pivots']['accepted_structural']:,} |
| Accepted highs | {stats['pivots']['accepted_high']:,} |
| Accepted lows | {stats['pivots']['accepted_low']:,} |
| Dual-pivot events | {stats['pivots']['dual_pivot_events']:,} |
| EQH | {classes['EQH']:,} |
| EQL | {classes['EQL']:,} |
| EQH + EQL | {stats['eq_counts']['total']:,} |
| Trend transitions | {stats['trend_transition_events']:,} |

### Accepted class distribution

| Class | Count | Fraction |
|---|---:|---:|
{class_lines}

### Raw disposition

| Drop reason | Count | Fraction of raw |
|---|---:|---:|
{drop_lines}

## 5. Data quality

| Check | Value |
|---|---:|
| Source timestamp gaps | {stats['quality']['timestamp_gaps_in_source']:,} |
| Candles after a gap | {stats['quality']['candles_after_a_gap']:,} |
| Candles before a gap | {stats['quality']['candles_before_a_gap']:,} |
| Invalid OHLC candles | {stats['quality']['invalid_ohlc_candles']:,} |
| Pivots delayed beyond nominal by a gap | {stats['confirmation']['pivots_delayed_beyond_nominal_by_gap']:,} |
| Maximum confirmation delay (minutes) | {max_delay} |

### Validation checks

| Check | Result |
|---|---|
{check_lines}

## 6. Performance

Measured on the full {stats['dataset']['rows']:,}-row history.

| Stage | Seconds |
|---|---:|
| Read source Parquet | {perf['read_seconds']} |
| Raw pivot detection | {perf['detection_seconds']} |
| Structural sequencing | {perf['structure_seconds']} |
| Per-candle publication | {perf['series_seconds']} |
| Validation | {perf['validation_seconds']} |
| Parquet write | {perf['write_seconds']} |
| Full `process_candles` parity run | {perf['full_pipeline_seconds']} |
| Total wall clock | {perf['total_seconds']} |

| Metric | Value |
|---|---:|
| Throughput | {perf['rows_per_second']:,.0f} candles/s |
| Raw pivots per second | {perf['pivots_per_second']:,.0f} |
| Peak RSS | {perf['peak_rss_mb']} MB |
| Python | {perf['python']} |

### Visualizer query timing

| Operation | Seconds |
|---|---:|
| Open store (timestamps + metadata) | {vis.get('store_open_seconds', 'n/a')} |
| Query 500 candles | {vis.get('query_500_seconds', 'n/a')} |
| Query 2,000 candles | {vis.get('query_2000_seconds', 'n/a')} |
| Inspect one pivot's source evidence | {vis.get('evidence_seconds', 'n/a')} |

The dashboard queries only the requested window at full M5 resolution; it never
renders all {stats['dataset']['rows']:,} rows at once.

## 7. Reproduction

```powershell
.\\.venv\\Scripts\\python.exe BONZO/scripts/process_pivot_history.py
```

Expected output directory:

`{relative(OUT_DIR)}`

## 8. Limitations

- A 2L/2R fractal is a local rule; it is not a complete trading system.
- Confirmation is bar-based. Across weekends and data gaps the wall-clock delay
  can be much larger than the nominal delay.
- A dual high/low candle is ambiguous at M5 resolution and is intentionally
  excluded from the alternating structural sequence.
- Same-type candidates are resolved with the next opposite pivot. The retained
  point is attached to its own confirmation candle for alignment, but the
  selection cannot be final until that opposite pivot confirms.
- Classification is descriptive and does not forecast future prices.
- The pipeline makes no claim about profitability, risk or execution quality.
"""


if __name__ == "__main__":
    raise SystemExit(main())
