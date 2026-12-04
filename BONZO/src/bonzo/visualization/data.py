"""Read-only query layer for the enriched XAUUSD market-structure dataset.

This module does not import ``bonzo.market_structure`` and never writes to the
source or processed datasets.  Every window is a fresh read through PyArrow,
returning the original full-resolution M5 candles plus the swing events that the
processing pipeline actually published.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

BAR = pd.Timedelta(minutes=5)
MAX_WINDOW_BARS = 10_000

CLASS_ORDER: tuple[str, ...] = ("HH", "HL", "LH", "LL", "EQH", "EQL", "UNCLASSIFIED")
TREND_ORDER: tuple[str, ...] = ("BULLISH", "BEARISH", "TRANSITIONAL", "UNDETERMINED")

CANDLE_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "atr_14",
    "leg_direction",
    "leg_start_time",
    "leg_extreme_time",
    "leg_extreme_price",
    "next_reversal_trigger",
    "swing_type",
    "swing_class",
    "swing_price",
    "swing_extreme_time",
    "swing_confirm_time",
    "swing_extreme_index",
    "trend",
    "trend_transition",
    "confirmed_swing_count",
)


def to_utc(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    """Return a timezone-aware UTC pandas timestamp.

    Naive timestamps are interpreted as UTC, matching the dataset convention.
    """

    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError(f"invalid timestamp: {value!r}") from exc
    if pd.isna(ts):
        raise ValueError("timestamp is missing")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def parse_timestamp(value: str | datetime | pd.Timestamp | None) -> pd.Timestamp:
    """Parse an ISO-like timestamp, interpreting a missing timezone as UTC."""

    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError("a timestamp is required")
    return to_utc(value)


@dataclass(frozen=True)
class StorePaths:
    """Filesystem locations used by the visualizer."""

    enriched: Path
    swings: Path
    gaps: Path | None = None
    abnormal: Path | None = None
    flagged: Path | None = None
    metadata: Path | None = None
    statistics: Path | None = None

    @classmethod
    def default(cls) -> "StorePaths":
        bonzo_dir = Path(__file__).resolve().parents[3]
        repo_root = bonzo_dir.parent
        data_dir = bonzo_dir / "data" / "processed" / "market_structure"
        validation_dir = repo_root / "xauusd_dataset" / "validation"
        return cls(
            enriched=data_dir / "xauusd_m5_market_structure.parquet",
            swings=data_dir / "swings.parquet",
            gaps=validation_dir / "gaps.csv",
            abnormal=validation_dir / "abnormal_ranges.csv",
            flagged=validation_dir / "flagged_rows.parquet",
            metadata=data_dir / "metadata.json",
            statistics=data_dir / "statistics.json",
        )


def _empty_frame(columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype="object") for name in columns})


def _normalise_class(value: object) -> str:
    if value is None or pd.isna(value):
        return "UNCLASSIFIED"
    text = str(value).strip().upper()
    return text if text else "UNCLASSIFIED"


def filter_classes(frame: pd.DataFrame, classes: Iterable[str]) -> pd.DataFrame:
    """Filter a swing frame by classification, treating blanks as unclassified."""

    requested = {str(value).strip().upper() for value in classes}
    if not requested:
        return frame.iloc[0:0].copy()
    normalised = (
        frame["classification"].astype(object).fillna("").astype(str).str.strip().str.upper()
    )
    normalised = normalised.mask(normalised.eq(""), "UNCLASSIFIED")
    return frame.loc[normalised.isin(requested)].copy()


def compute_trend_runs(candles: pd.DataFrame) -> pd.DataFrame:
    """Return contiguous per-candle trend runs for a chart window.

    Each run records the first and last candle timestamps, the inclusive bar
    count and an exclusive end used only for drawing the run.  The trend value is
    always the value stored on that candle by the processing pipeline; nothing is
    inferred retrospectively.
    """

    columns = ("start", "end", "end_exclusive", "trend", "bars")
    if candles.empty:
        return _empty_frame(columns)

    trend = (
        candles["trend"]
        .astype(object)
        .fillna("UNDETERMINED")
        .astype(str)
        .str.upper()
    )
    change = trend.ne(trend.shift())
    groups = change.cumsum()
    work = pd.DataFrame(
        {
            "timestamp": candles["timestamp"].to_numpy(),
            "trend": trend.to_numpy(),
            "group": groups.to_numpy(),
        }
    )
    runs = (
        work.groupby("group", sort=False)
        .agg(
            start=("timestamp", "first"),
            end=("timestamp", "last"),
            trend=("trend", "first"),
            bars=("timestamp", "size"),
        )
        .reset_index(drop=True)
    )
    runs["start"] = pd.to_datetime(runs["start"], utc=True)
    runs["end"] = pd.to_datetime(runs["end"], utc=True)
    runs["end_exclusive"] = runs["start"].shift(-1)
    runs.loc[runs.index[-1], "end_exclusive"] = runs.loc[runs.index[-1], "end"] + BAR
    runs["end_exclusive"] = pd.to_datetime(runs["end_exclusive"], utc=True)
    return runs[list(columns)]


@dataclass(frozen=True)
class ChartWindow:
    """Everything needed to draw and inspect one chart window."""

    start: pd.Timestamp
    end: pd.Timestamp
    available_start: pd.Timestamp
    available_end: pd.Timestamp
    candles: pd.DataFrame
    events: pd.DataFrame
    context: pd.DataFrame
    swings: pd.DataFrame
    gaps: pd.DataFrame
    trend_runs: pd.DataFrame

    @property
    def bar_count(self) -> int:
        return len(self.candles)

    @property
    def event_count(self) -> int:
        return len(self.events)

    def filtered_events(self, classes: Iterable[str]) -> pd.DataFrame:
        return filter_classes(self.events, classes)

    def filtered_swings(self, classes: Iterable[str]) -> pd.DataFrame:
        return filter_classes(self.swings, classes)

    def summary(self) -> dict[str, object]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "bars": self.bar_count,
            "confirmed_swings": self.event_count,
            "context_swings": len(self.context),
            "gaps": len(self.gaps),
            "trend_runs": len(self.trend_runs),
        }


class MarketStructureStore:
    """Read-only access to the enriched Parquet and validation artefacts."""

    def __init__(self, paths: StorePaths | None = None) -> None:
        self.paths = paths or StorePaths.default()
        if not self.paths.enriched.is_file():
            raise FileNotFoundError(self.paths.enriched)
        if not self.paths.swings.is_file():
            raise FileNotFoundError(self.paths.swings)

        self._dataset = ds.dataset(self.paths.enriched.as_posix(), format="parquet")
        self._swings = self._load_swings(self.paths.swings)
        self._gaps = self._load_gaps(self.paths.gaps)
        self._flag_by_time, self._abnormal_times = self._load_flags(
            self.paths.flagged, self.paths.abnormal
        )
        self._gap_from = set(self._gaps["from"]) if not self._gaps.empty else set()
        self._gap_to = set(self._gaps["to"]) if not self._gaps.empty else set()
        self._gap_duration = (
            dict(zip(self._gaps["to"], self._gaps["gap_minutes"]))
            if not self._gaps.empty
            else {}
        )

        timestamp_table = self._dataset.to_table(columns=["timestamp"])
        self._timestamps = pd.DatetimeIndex(
            pd.to_datetime(timestamp_table.column("timestamp").to_pandas(), utc=True)
        )
        if len(self._timestamps) == 0:
            raise ValueError("the enriched dataset is empty")
        if not self._timestamps.is_monotonic_increasing:
            raise ValueError("the enriched dataset is not ordered by timestamp")
        if self._timestamps.has_duplicates:
            raise ValueError("the enriched dataset contains duplicate timestamps")

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _load_swings(path: Path) -> pd.DataFrame:
        frame = pd.read_parquet(path)
        required = {
            "confirm_index",
            "extreme_index",
            "confirm_time",
            "extreme_time",
            "swing",
            "price",
            "classification",
            "trend",
            "bars_extreme_to_confirm",
            "delay_minutes",
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"swing table is missing columns: {sorted(missing)}")
        for column in ("confirm_time", "extreme_time"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        classification = (
            frame["classification"].astype(object).fillna("").astype(str).str.strip()
        )
        frame["classification"] = classification.mask(
            classification.eq(""), "UNCLASSIFIED"
        )
        frame["swing"] = frame["swing"].astype(str).str.upper()
        frame["trend"] = frame["trend"].astype(str).str.upper()
        frame = frame.sort_values(
            ["extreme_index", "confirm_index"], kind="stable"
        ).reset_index(drop=True)
        return frame

    @staticmethod
    def _load_gaps(path: Path | None) -> pd.DataFrame:
        columns = ("from", "to", "gap_minutes", "prev_close", "next_open", "class")
        if path is None or not path.is_file():
            return _empty_frame(columns)
        gaps = pd.read_csv(path)
        for column in ("from", "to"):
            gaps[column] = pd.to_datetime(gaps[column], utc=True)
        gaps["gap_minutes"] = pd.to_numeric(gaps["gap_minutes"], errors="coerce")
        return gaps

    @staticmethod
    def _load_flags(
        flagged_path: Path | None, abnormal_path: Path | None
    ) -> tuple[dict[pd.Timestamp, str], set[pd.Timestamp]]:
        flags: dict[pd.Timestamp, str] = {}
        if flagged_path is not None and flagged_path.is_file():
            frame = pd.read_parquet(flagged_path)
            timestamps = pd.to_datetime(frame["timestamp"], utc=True)
            flags = {
                timestamp: str(value)
                for timestamp, value in zip(timestamps, frame["flags"].astype(str))
            }
        abnormal: set[pd.Timestamp] = set()
        if abnormal_path is not None and abnormal_path.is_file():
            frame = pd.read_csv(abnormal_path, usecols=["timestamp"])
            abnormal = set(pd.to_datetime(frame["timestamp"], utc=True))
        return flags, abnormal

    # ---------------------------------------------------------------- metadata
    @property
    def available_start(self) -> pd.Timestamp:
        return self._timestamps[0]

    @property
    def available_end(self) -> pd.Timestamp:
        return self._timestamps[-1]

    @property
    def total_rows(self) -> int:
        return len(self._timestamps)

    @property
    def swings(self) -> pd.DataFrame:
        """A copy of the full confirmed-swing table."""

        return self._swings.copy()

    @property
    def gaps(self) -> pd.DataFrame:
        return self._gaps.copy()

    # ----------------------------------------------------------------- queries
    def query_window(
        self,
        start: str | datetime | pd.Timestamp,
        end: str | datetime | pd.Timestamp,
    ) -> ChartWindow:
        """Read one full-resolution window without resampling or gap filling."""

        requested_start = to_utc(start)
        requested_end = to_utc(end)
        if requested_start > requested_end:
            raise ValueError("start must be earlier than or equal to end")
        if requested_end < self.available_start or requested_start > self.available_end:
            raise ValueError(
                "requested window does not overlap the dataset "
                f"({self.available_start.isoformat()} to {self.available_end.isoformat()})"
            )
        start = max(requested_start, self.available_start)
        end = min(requested_end, self.available_end)

        pyarrow_filter = (ds.field("timestamp") >= start.to_pydatetime()) & (
            ds.field("timestamp") <= end.to_pydatetime()
        )
        table = self._dataset.to_table(columns=list(CANDLE_COLUMNS), filter=pyarrow_filter)
        candles = table.to_pandas().reset_index(drop=True)
        if candles.empty:
            raise ValueError("the requested window contains no candles")
        if len(candles) > MAX_WINDOW_BARS:
            raise ValueError(
                f"window contains {len(candles):,} candles; the visualizer limit is "
                f"{MAX_WINDOW_BARS:,}. Narrow the range or use fewer last-N candles."
            )

        candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
        if not candles["timestamp"].is_monotonic_increasing:
            raise ValueError("queried candles are not chronological")
        if candles["timestamp"].duplicated().any():
            raise ValueError("queried candles contain duplicate timestamps")

        events = self._swings.loc[
            (self._swings["confirm_time"] >= start)
            & (self._swings["confirm_time"] <= end)
        ].copy()
        context = self._swings.loc[self._swings["confirm_time"] < start].copy()
        if not context.empty:
            context = context.sort_values("confirm_index", kind="stable").tail(1)
        context = context.copy()
        context["is_context"] = True
        events["is_context"] = False

        swings = pd.concat([context, events], ignore_index=True, sort=False)
        if not swings.empty:
            swings = swings.sort_values(
                ["extreme_index", "confirm_index"], kind="stable"
            ).reset_index(drop=True)
            swings["in_extreme_window"] = (
                (swings["extreme_time"] >= start) & (swings["extreme_time"] <= end)
            )
            swings["extreme_flags"] = swings["extreme_time"].map(self._flag_by_time)
            swings["confirm_flags"] = swings["confirm_time"].map(self._flag_by_time)
            swings["extreme_abnormal"] = swings["extreme_time"].isin(self._abnormal_times)
            swings["confirm_abnormal"] = swings["confirm_time"].isin(self._abnormal_times)
            swings["extreme_gap_before"] = swings["extreme_time"].isin(self._gap_from)
            swings["extreme_gap_after"] = swings["extreme_time"].isin(self._gap_to)
            swings["confirm_gap_before"] = swings["confirm_time"].isin(self._gap_from)
            swings["confirm_gap_after"] = swings["confirm_time"].isin(self._gap_to)

        close_by_time = candles.set_index("timestamp")["close"]
        if not swings.empty:
            swings["confirm_close"] = swings["confirm_time"].map(close_by_time)
            swings["confirm_close"] = swings["confirm_close"].fillna(swings["price"])

        # Candle-level validation/quality flags.
        candles["flags"] = candles["timestamp"].map(self._flag_by_time)
        candles["flagged"] = candles["flags"].notna()
        candles["abnormal"] = candles["timestamp"].isin(self._abnormal_times)
        candles["gap_before"] = candles["timestamp"].isin(self._gap_from)
        candles["gap_after"] = candles["timestamp"].isin(self._gap_to)
        candles["gap_after_minutes"] = (
            candles["timestamp"].map(self._gap_duration).fillna(0.0)
        )

        # Delay fields are attached only to the bar where the swing was published.
        if not events.empty:
            delay_bars = dict(
                zip(events["confirm_time"], events["bars_extreme_to_confirm"])
            )
            delay_minutes = dict(zip(events["confirm_time"], events["delay_minutes"]))
            candles["swing_delay_bars"] = candles["timestamp"].map(delay_bars)
            candles["swing_delay_minutes"] = candles["timestamp"].map(delay_minutes)
        else:
            candles["swing_delay_bars"] = np.nan
            candles["swing_delay_minutes"] = np.nan

        candle_class = (
            candles["swing_class"].astype(object).fillna("").astype(str).str.strip()
        )
        candles["swing_class_display"] = candle_class.mask(
            candle_class.eq(""), "UNCLASSIFIED"
        )

        gaps = self._gaps.loc[
            (self._gaps["to"] >= start) & (self._gaps["from"] <= end)
        ].copy()

        # Derive the public event and context slices from the enriched frame so
        # both carry the same flag, delay and confirmation-close columns.
        if swings.empty:
            enriched_events = swings.copy()
            enriched_context = swings.copy()
        else:
            enriched_events = swings.loc[~swings["is_context"]].reset_index(drop=True)
            enriched_context = swings.loc[swings["is_context"]].reset_index(drop=True)

        return ChartWindow(
            start=requested_start,
            end=requested_end,
            available_start=self.available_start,
            available_end=self.available_end,
            candles=candles,
            events=enriched_events,
            context=enriched_context,
            swings=swings,
            gaps=gaps.reset_index(drop=True),
            trend_runs=compute_trend_runs(candles),
        )

    def query_last_n(
        self,
        count: int,
        end: str | datetime | pd.Timestamp | None = None,
    ) -> ChartWindow:
        """Return the last ``count`` available candles ending at ``end``."""

        if count < 1:
            raise ValueError("candle count must be positive")
        if count > MAX_WINDOW_BARS:
            raise ValueError(
                f"candle count {count:,} exceeds the visualizer limit "
                f"of {MAX_WINDOW_BARS:,}"
            )
        requested_end = to_utc(end) if end is not None else self.available_end
        requested_end = min(requested_end, self.available_end)
        if requested_end < self.available_start:
            raise ValueError("end is before the first available candle")
        end_position = int(self._timestamps.searchsorted(requested_end, side="right") - 1)
        if end_position < 0:
            raise ValueError("no candle exists at or before the requested end")
        start_position = max(0, end_position - count + 1)
        return self.query_window(
            self._timestamps[start_position], self._timestamps[end_position]
        )

    def source_candle(self, timestamp: str | datetime | pd.Timestamp) -> pd.Series:
        """Fetch exactly one raw enriched candle by timestamp.

        Used by tests and the inspection helpers to verify that a plotted swing
        price is the actual high/low of the source candle.
        """

        ts = to_utc(timestamp)
        table = self._dataset.to_table(
            columns=list(CANDLE_COLUMNS),
            filter=ds.field("timestamp") == ts.to_pydatetime(),
        )
        if table.num_rows != 1:
            raise KeyError(f"expected exactly one candle at {ts.isoformat()}")
        return table.to_pandas().iloc[0]

    def file_sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
