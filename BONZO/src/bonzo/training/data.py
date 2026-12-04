"""Dataset discovery, read-only loading, schema validation and alignment.

The source OHLCV dataset is never modified.  ATR and pivot artefacts are merged
by exact timestamp so every feature row corresponds to one completed M5 candle.
Both structural artefacts already publish their information on the confirmation
bar and carry it forward; the loader preserves that causal ordering.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

SOURCE_COLUMNS: tuple[str, ...] = ("timestamp", "open", "high", "low", "close", "volume")

ATR_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "atr_14",
    "trend",
    "swing_type",
    "swing_class",
    "swing_price",
    "swing_extreme_time",
    "swing_confirm_time",
    "swing_extreme_index",
    "confirmed_swing_count",
)

PIVOT_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "pivot_type",
    "classification",
    "swing_price",
    "swing_extreme_time",
    "swing_confirm_time",
    "swing_extreme_index",
    "confirm_index",
    "structural_sequence",
    "trend",
    "trend_transition",
    "structural_published",
    "confirmed_structural_count",
    "raw_pivot_count",
    "raw_pivot_high",
    "raw_pivot_low",
    "dual_pivot",
    "invalid_ohlc",
    "timestamp_gap_before",
    "timestamp_gap_after",
    "gap_after_minutes",
)


@dataclass(frozen=True)
class DatasetValidation:
    rows: int
    first_timestamp: pd.Timestamp
    last_timestamp: pd.Timestamp
    duplicate_timestamps: int
    ordering_violations: int
    off_grid_steps: int
    invalid_ohlc: int
    missing_values: int
    gaps: int
    coverage_days: float

    @property
    def passed(self) -> bool:
        return (
            self.rows > 0
            and self.duplicate_timestamps == 0
            and self.ordering_violations == 0
            and self.invalid_ohlc == 0
            and self.missing_values == 0
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "rows": self.rows,
            "first_timestamp": self.first_timestamp.isoformat(),
            "last_timestamp": self.last_timestamp.isoformat(),
            "coverage_days": self.coverage_days,
            "duplicate_timestamps": self.duplicate_timestamps,
            "ordering_violations": self.ordering_violations,
            "off_grid_steps": self.off_grid_steps,
            "invalid_ohlc": self.invalid_ohlc,
            "missing_values": self.missing_values,
            "gaps": self.gaps,
            "passed": self.passed,
        }


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_timestamp(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, utc=True)
    return values.astype("datetime64[ms, UTC]")


def validate_ohlcv_frame(
    frame: pd.DataFrame,
    *,
    expected_bar_minutes: float = 5.0,
    strict: bool = True,
) -> DatasetValidation:
    """Validate a source OHLCV frame without changing it.

    The check is deliberately conservative: duplicate timestamps, ordering
    violations, missing OHLC values and inconsistent high/low relationships are
    hard errors.  Off-grid steps (market gaps) are counted but not treated as
    errors because the source intentionally preserves them.
    """

    missing_columns = [name for name in SOURCE_COLUMNS if name not in frame.columns]
    if missing_columns:
        raise ValueError(
            "source frame is missing required column(s): "
            + ", ".join(missing_columns)
        )
    if frame.empty:
        raise ValueError("source frame is empty")

    timestamp = _normalise_timestamp(frame["timestamp"])
    ordering = int((timestamp.diff().dropna() < pd.Timedelta(0)).sum())
    duplicates = int(timestamp.duplicated().sum())

    numeric = frame[["open", "high", "low", "close", "volume"]].to_numpy(
        dtype=np.float64
    )
    missing = int((~np.isfinite(numeric)).sum())
    open_, high, low, close, volume = (numeric[:, i] for i in range(5))
    with np.errstate(invalid="ignore"):
        invalid = (
            ~np.isfinite(open_)
            | ~np.isfinite(high)
            | ~np.isfinite(low)
            | ~np.isfinite(close)
            | (high < low)
            | (high < open_)
            | (high < close)
            | (low > open_)
            | (low > close)
            | (volume < 0)
        )
    invalid_count = int(invalid.sum())

    step_ms = int(round(expected_bar_minutes * 60_000))
    deltas = timestamp.diff().dropna().to_numpy(dtype="timedelta64[ms]").astype(np.int64)
    off_grid = int(np.count_nonzero(deltas != step_ms))
    gaps = int(np.count_nonzero(deltas > step_ms))
    coverage = (timestamp.iloc[-1] - timestamp.iloc[0]).total_seconds() / 86_400.0

    result = DatasetValidation(
        rows=int(len(frame)),
        first_timestamp=pd.Timestamp(timestamp.iloc[0]),
        last_timestamp=pd.Timestamp(timestamp.iloc[-1]),
        duplicate_timestamps=duplicates,
        ordering_violations=ordering,
        off_grid_steps=off_grid,
        invalid_ohlc=invalid_count,
        missing_values=missing,
        gaps=gaps,
        coverage_days=float(coverage),
    )
    if strict:
        problems: list[str] = []
        if duplicates:
            problems.append(f"{duplicates:,} duplicate timestamps")
        if ordering:
            problems.append(f"{ordering:,} ordering violations")
        if invalid_count:
            problems.append(f"{invalid_count:,} invalid OHLCV rows")
        if missing:
            problems.append(f"{missing:,} non-finite OHLCV values")
        if problems:
            raise ValueError("source validation failed: " + "; ".join(problems))
    return result


def _align_columns(
    base: pd.DataFrame,
    artefact: pd.DataFrame,
    *,
    name: str,
    columns: Sequence[str],
) -> pd.DataFrame:
    missing = [column for column in columns if column not in artefact.columns]
    if missing:
        raise ValueError(
            f"{name} artefact is missing column(s): {', '.join(missing)}"
        )
    if len(artefact) != len(base):
        raise ValueError(
            f"{name} artefact has {len(artefact):,} rows but source has "
            f"{len(base):,}"
        )
    left = _normalise_timestamp(base["timestamp"]).to_numpy(dtype="datetime64[ms]")
    right = _normalise_timestamp(artefact["timestamp"]).to_numpy(
        dtype="datetime64[ms]"
    )
    if not np.array_equal(left, right):
        mismatch = int(np.count_nonzero(left != right))
        raise ValueError(
            f"{name} artefact timestamps are not aligned with the source "
            f"({mismatch:,} mismatching rows)"
        )
    return artefact.loc[:, list(columns)].reset_index(drop=True)


def load_training_frame(paths, *, expected_bar_minutes: float = 5.0) -> pd.DataFrame:
    """Load and align source OHLCV, ATR and pivot artefacts.

    ``paths`` is a :class:`bonzo.training.config.DataPaths` instance.  The
    returned frame contains original OHLCV columns plus prefixed artefact
    columns.  No row is dropped, filled or reordered.
    """

    if not paths.source.is_file():
        raise FileNotFoundError(paths.source)
    source = pd.read_parquet(
        paths.source, columns=list(SOURCE_COLUMNS), engine="pyarrow"
    )
    source["timestamp"] = _normalise_timestamp(source["timestamp"])
    validate_ohlcv_frame(
        source, expected_bar_minutes=expected_bar_minutes, strict=True
    )

    atr = pd.read_parquet(paths.atr, columns=list(ATR_COLUMNS), engine="pyarrow")
    atr = _align_columns(source, atr, name="ATR", columns=ATR_COLUMNS)
    atr = atr.rename(
        columns={
            "trend": "atr_trend",
            "swing_type": "atr_swing_type",
            "swing_class": "atr_swing_class",
            "swing_price": "atr_swing_price",
            "swing_extreme_time": "atr_swing_extreme_time",
            "swing_confirm_time": "atr_swing_confirm_time",
            "swing_extreme_index": "atr_swing_extreme_index",
            "confirmed_swing_count": "atr_confirmed_swing_count",
        }
    )

    pivot = pd.read_parquet(
        paths.pivot, columns=list(PIVOT_COLUMNS), engine="pyarrow"
    )
    pivot = _align_columns(source, pivot, name="pivot", columns=PIVOT_COLUMNS)
    pivot = pivot.rename(
        columns={
            "pivot_type": "struct_pivot_type",
            "classification": "struct_classification",
            "swing_price": "struct_swing_price",
            "swing_extreme_time": "struct_extreme_time",
            "swing_confirm_time": "struct_confirm_time",
            "swing_extreme_index": "struct_extreme_index",
            "confirm_index": "struct_confirm_index",
            "structural_sequence": "struct_sequence",
            "trend": "struct_trend",
            "trend_transition": "struct_trend_transition",
            "structural_published": "struct_published",
            "confirmed_structural_count": "struct_confirmed_count",
            "raw_pivot_count": "struct_raw_pivot_count",
            "raw_pivot_high": "struct_raw_high",
            "raw_pivot_low": "struct_raw_low",
            "dual_pivot": "struct_dual_pivot",
            "invalid_ohlc": "struct_invalid_ohlc",
            "timestamp_gap_before": "struct_gap_before",
            "timestamp_gap_after": "struct_gap_after",
            "gap_after_minutes": "struct_gap_after_minutes",
        }
    )

    for column in ("atr_swing_type", "atr_swing_class", "atr_trend"):
        atr[column] = atr[column].astype(object).where(atr[column].notna(), "")
        atr[column] = atr[column].astype(str)
    for column in ("struct_pivot_type", "struct_classification", "struct_trend"):
        pivot[column] = pivot[column].astype(object).where(pivot[column].notna(), "")
        pivot[column] = pivot[column].astype(str)

    combined = source.copy()
    for column in atr.columns:
        if column != "timestamp":
            combined[column] = atr[column].to_numpy()
    for column in pivot.columns:
        if column != "timestamp":
            combined[column] = pivot[column].to_numpy()
    return combined


def dataset_statistics(frame: pd.DataFrame) -> dict[str, object]:
    """Summarise a loaded training frame for experiment metadata."""

    validation = validate_ohlcv_frame(frame, strict=False)
    stats: dict[str, object] = validation.to_dict()
    stats["columns"] = list(frame.columns)
    stats["memory_mb"] = float(frame.memory_usage(deep=True).sum() / 1_048_576)
    stats["struct_trend_counts"] = {
        str(key): int(value)
        for key, value in frame.get("struct_trend", pd.Series(dtype=str))
        .value_counts(dropna=False)
        .items()
    }
    stats["atr_trend_counts"] = {
        str(key): int(value)
        for key, value in frame.get("atr_trend", pd.Series(dtype=str))
        .value_counts(dropna=False)
        .items()
    }
    atr = pd.to_numeric(frame.get("atr_14", pd.Series(dtype=float)), errors="coerce")
    finite = atr[np.isfinite(atr)]
    stats["atr"] = {
        "finite": int(finite.size),
        "missing": int(len(atr) - finite.size),
        "min": float(finite.min()) if finite.size else None,
        "median": float(finite.median()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
    }
    return stats


def source_fingerprint(path: str | Path) -> dict[str, object]:
    path = Path(path)
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "sha256": file_sha256(path),
    }
