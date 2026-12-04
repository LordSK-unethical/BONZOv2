"""Read-only query layer for the independent 2L/2R pivot dataset.

Every chart window is a fresh PyArrow read of the original full-resolution M5
candles.  The layer never writes to the source dataset or the pivot artefacts,
and it never renders the complete 1.7M-row history at once.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from bonzo.pivot_structure.classification import TREND_ORDER

BAR = pd.Timedelta(minutes=5)
MAX_WINDOW_BARS = 10_000
DEFAULT_WINDOW_BARS = 500

CANDLE_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "pivot_type",
    "classification",
    "swing_price",
    "swing_extreme_time",
    "swing_confirm_time",
    "swing_extreme_index",
    "confirm_index",
    "bars_extreme_to_confirm",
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

PIVOT_COLUMNS: tuple[str, ...] = (
    "raw_id",
    "pivot_type",
    "pivot_index",
    "pivot_time",
    "pivot_price",
    "pivot_open",
    "pivot_high",
    "pivot_low",
    "pivot_close",
    "pivot_volume",
    "confirm_index",
    "confirm_time",
    "confirm_close",
    "confirmation_delay_bars",
    "confirmation_delay_minutes",
    "dual_pivot",
    "accepted",
    "structural_sequence",
    "classification",
    "trend",
    "trend_transition",
    "drop_reason",
    "strict_conditions_satisfied",
    "window_all_valid",
)


def to_utc(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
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
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError("a timestamp is required")
    return to_utc(value)


@dataclass(frozen=True)
class StorePaths:
    structure: Path
    raw: Path
    metadata: Path | None = None
    statistics: Path | None = None
    gaps: Path | None = None

    @classmethod
    def default(cls) -> "StorePaths":
        bonzo_dir = Path(__file__).resolve().parents[3]
        repo_root = bonzo_dir.parent
        data_dir = bonzo_dir / "data" / "processed" / "market_structure" / "pivot_2l2r"
        return cls(
            structure=data_dir / "pivot_structure.parquet",
            raw=data_dir / "raw_pivots.parquet",
            metadata=data_dir / "metadata.json",
            statistics=data_dir / "statistics.json",
            gaps=repo_root / "xauusd_dataset" / "validation" / "gaps.csv",
        )


def _empty_frame(columns: Iterable[str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype="object") for name in columns})


@dataclass(frozen=True)
class PivotChartWindow:
    start: pd.Timestamp
    end: pd.Timestamp
    available_start: pd.Timestamp
    available_end: pd.Timestamp
    candles: pd.DataFrame
    pivots: pd.DataFrame
    structural: pd.DataFrame
    context: pd.DataFrame
    gaps: pd.DataFrame
    trend_runs: pd.DataFrame

    @property
    def bar_count(self) -> int:
        return len(self.candles)

    @property
    def pivot_count(self) -> int:
        return len(self.pivots)

    @property
    def accepted_count(self) -> int:
        return int(self.pivots["accepted"].sum()) if not self.pivots.empty else 0

    def summary(self) -> dict[str, object]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "bars": self.bar_count,
            "raw_pivots": self.pivot_count,
            "accepted_in_window": self.accepted_count,
            "structural_context": len(self.context),
            "gaps": len(self.gaps),
            "trend_runs": len(self.trend_runs),
        }


def compute_trend_runs(candles: pd.DataFrame) -> pd.DataFrame:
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


class PivotStructureStore:
    """Read-only access to the pivot Parquet artefacts."""

    def __init__(self, paths: StorePaths | None = None) -> None:
        self.paths = paths or StorePaths.default()
        for path in (self.paths.structure, self.paths.raw):
            if not path.is_file():
                raise FileNotFoundError(path)
        self._structure = ds.dataset(self.paths.structure.as_posix(), format="parquet")
        self._raw = ds.dataset(self.paths.raw.as_posix(), format="parquet")
        self._gaps = self._load_gaps(self.paths.gaps)

        timestamps = self._structure.to_table(columns=["timestamp"]).column(
            "timestamp"
        ).to_pandas()
        self._timestamps = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
        if len(self._timestamps) == 0:
            raise ValueError("pivot_structure.parquet is empty")
        if not self._timestamps.is_monotonic_increasing:
            raise ValueError("pivot_structure.parquet is not chronological")
        if self._timestamps.has_duplicates:
            raise ValueError("pivot_structure.parquet has duplicate timestamps")

        self._accepted_index = self._load_accepted_index()
        self._gap_from = set(self._gaps["from"]) if not self._gaps.empty else set()
        self._gap_to = set(self._gaps["to"]) if not self._gaps.empty else set()
        self._gap_duration = (
            dict(zip(self._gaps["from"], self._gaps["gap_minutes"]))
            if not self._gaps.empty
            else {}
        )

    @property
    def max_window_bars(self) -> int:
        return MAX_WINDOW_BARS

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
    def gaps(self) -> pd.DataFrame:
        return self._gaps.copy()

    @property
    def accepted_index(self) -> pd.DataFrame:
        return self._accepted_index.copy()

    @staticmethod
    def _load_gaps(path: Path | None) -> pd.DataFrame:
        columns = ("from", "to", "gap_minutes", "class", "weekday_from")
        if path is None or not path.is_file():
            return _empty_frame(columns)
        gaps = pd.read_csv(path)
        for column in ("from", "to"):
            gaps[column] = pd.to_datetime(gaps[column], utc=True)
        gaps["gap_minutes"] = pd.to_numeric(gaps["gap_minutes"], errors="coerce")
        return gaps

    def _load_accepted_index(self) -> pd.DataFrame:
        table = self._raw.to_table(
            columns=[
                "raw_id",
                "pivot_type",
                "pivot_index",
                "pivot_time",
                "pivot_price",
                "confirm_index",
                "confirm_time",
                "structural_sequence",
                "classification",
                "trend",
            ],
            filter=ds.field("accepted") == True,  # noqa: E712
        )
        frame = table.to_pandas()
        for column in ("pivot_time", "confirm_time"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        return frame.sort_values("structural_sequence", kind="stable").reset_index(
            drop=True
        )

    # ------------------------------------------------------------------ query
    def query_window(
        self,
        start: str | datetime | pd.Timestamp,
        end: str | datetime | pd.Timestamp,
        *,
        max_bars: int = MAX_WINDOW_BARS,
    ) -> PivotChartWindow:
        requested_start = to_utc(start)
        requested_end = to_utc(end)
        if requested_start > requested_end:
            raise ValueError("start must be earlier than or equal to end")
        if requested_end < self.available_start or requested_start > self.available_end:
            raise ValueError(
                "requested window does not overlap the dataset "
                f"({self.available_start.isoformat()} to {self.available_end.isoformat()})"
            )
        if max_bars < 1 or max_bars > MAX_WINDOW_BARS:
            raise ValueError(f"max_bars must be between 1 and {MAX_WINDOW_BARS}")

        start = max(requested_start, self.available_start)
        end = min(requested_end, self.available_end)
        filter_expr = (ds.field("timestamp") >= start.to_pydatetime()) & (
            ds.field("timestamp") <= end.to_pydatetime()
        )
        table = self._structure.to_table(
            columns=list(CANDLE_COLUMNS), filter=filter_expr
        )
        candles = table.to_pandas().reset_index(drop=True)
        if candles.empty:
            raise ValueError("the requested window contains no candles")
        if len(candles) > max_bars:
            raise ValueError(
                f"window contains {len(candles):,} candles; the visualizer limit is "
                f"{max_bars:,}. Narrow the range or use a smaller last-N preset."
            )
        candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
        if not candles["timestamp"].is_monotonic_increasing:
            raise ValueError("queried candles are not chronological")
        if candles["timestamp"].duplicated().any():
            raise ValueError("queried candles contain duplicate timestamps")

        # Only pivots already confirmed by the window end are visible.  This is
        # the visual counterpart of the no-lookahead rule in the detector.
        pivot_filter = (
            ds.field("confirm_time") >= start.to_pydatetime()
        ) & (ds.field("confirm_time") <= end.to_pydatetime())
        pivot_table = self._raw.to_table(
            columns=list(PIVOT_COLUMNS), filter=pivot_filter
        )
        pivots = pivot_table.to_pandas()
        if not pivots.empty:
            for column in ("pivot_time", "confirm_time"):
                pivots[column] = pd.to_datetime(pivots[column], utc=True)
            pivots["classification"] = (
                pivots["classification"].astype(object).fillna("").astype(str)
            )
            pivots["drop_reason"] = (
                pivots["drop_reason"].astype(object).fillna("").astype(str)
            )
            pivots = pivots.sort_values(
                ["confirm_index", "pivot_index", "raw_id"], kind="stable"
            ).reset_index(drop=True)
        else:
            pivots = _empty_frame(PIVOT_COLUMNS)

        accepted = pivots.loc[pivots["accepted"]] if not pivots.empty else pivots
        context = self._context_before(start, end)
        structural = pd.concat(
            [
                context.assign(is_context=True),
                accepted.assign(is_context=False),
            ],
            ignore_index=True,
            sort=False,
        )
        if not structural.empty:
            structural = structural.sort_values(
                ["structural_sequence", "confirm_index"], kind="stable"
            ).reset_index(drop=True)
            structural["extreme_in_window"] = (
                (structural["pivot_time"] >= start)
                & (structural["pivot_time"] <= end)
            )

        candles["flags"] = ""
        flagged = candles["invalid_ohlc"].astype(bool)
        if "dual_pivot" in candles:
            flagged |= candles["dual_pivot"].astype(bool)
        flagged |= candles["timestamp_gap_before"].astype(bool)
        flagged |= candles["timestamp_gap_after"].astype(bool)
        candles["flagged"] = flagged
        candles.loc[candles["invalid_ohlc"].astype(bool), "flags"] += "invalid_ohlc;"
        candles.loc[candles["dual_pivot"].astype(bool), "flags"] += "dual_pivot;"
        candles.loc[
            candles["timestamp_gap_before"].astype(bool), "flags"
        ] += "gap_before;"
        candles.loc[
            candles["timestamp_gap_after"].astype(bool), "flags"
        ] += "gap_after;"

        gaps = self._gaps.loc[
            (self._gaps["to"] >= start) & (self._gaps["from"] <= end)
        ].copy()

        return PivotChartWindow(
            start=requested_start,
            end=requested_end,
            available_start=self.available_start,
            available_end=self.available_end,
            candles=candles,
            pivots=pivots,
            structural=structural,
            context=context,
            gaps=gaps.reset_index(drop=True),
            trend_runs=compute_trend_runs(candles),
        )

    def query_last_n(
        self,
        count: int,
        end: str | datetime | pd.Timestamp | None = None,
    ) -> PivotChartWindow:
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
        end_position = int(
            self._timestamps.searchsorted(requested_end, side="right") - 1
        )
        if end_position < 0:
            raise ValueError("no candle exists at or before the requested end")
        start_position = max(0, end_position - count + 1)
        return self.query_window(
            self._timestamps[start_position], self._timestamps[end_position]
        )

    def _context_before(
        self, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        if self._accepted_index.empty:
            return _empty_frame(PIVOT_COLUMNS)
        before = self._accepted_index.loc[self._accepted_index["confirm_time"] < start]
        if before.empty:
            return _empty_frame(PIVOT_COLUMNS)
        row = before.iloc[-1]
        frame = pd.DataFrame([row])
        for column in PIVOT_COLUMNS:
            if column not in frame.columns:
                frame[column] = np.nan
        frame["dual_pivot"] = False
        frame["accepted"] = True
        frame["trend_transition"] = False
        frame["strict_conditions_satisfied"] = True
        frame["window_all_valid"] = True
        frame["drop_reason"] = ""
        return frame[list(PIVOT_COLUMNS)]

    def source_candle(self, timestamp: str | datetime | pd.Timestamp) -> pd.Series:
        ts = to_utc(timestamp)
        table = self._structure.to_table(
            columns=list(CANDLE_COLUMNS),
            filter=ds.field("timestamp") == ts.to_pydatetime(),
        )
        if table.num_rows != 1:
            raise KeyError(f"expected exactly one candle at {ts.isoformat()}")
        return table.to_pandas().iloc[0]

    def raw_pivot(self, raw_id: int) -> pd.Series:
        table = self._raw.to_table(
            columns=list(PIVOT_COLUMNS), filter=ds.field("raw_id") == int(raw_id)
        )
        if table.num_rows != 1:
            raise KeyError(f"expected exactly one raw pivot with raw_id={raw_id}")
        frame = table.to_pandas()
        for column in ("pivot_time", "confirm_time"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        return frame.iloc[0]

    def pivot_evidence(self, raw_id: int, window_bars: int = 2) -> dict[str, object]:
        """Return everything needed to audit one pivot's detection and timing."""

        pivot = self.raw_pivot(raw_id)
        pivot_index = int(pivot["pivot_index"])
        confirm_index = int(pivot["confirm_index"])
        left = max(0, pivot_index - window_bars)
        right = min(len(self._timestamps) - 1, pivot_index + window_bars)
        needed = list(range(left, right + 1))
        confirm = int(confirm_index)
        if confirm not in needed:
            needed.append(confirm)
        needed = sorted(set(needed))

        timestamps = [self._timestamps[index] for index in needed]
        table = self._structure.to_table(
            columns=list(CANDLE_COLUMNS),
            filter=ds.field("timestamp").isin(
                [timestamp.to_pydatetime() for timestamp in timestamps]
            ),
        )
        candles = table.to_pandas()
        candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
        candles = candles.set_index("timestamp").loc[timestamps].reset_index()
        candles["source_index"] = needed
        candles["offset"] = [index - pivot_index for index in needed]
        candles["valid_ohlc"] = ~candles["invalid_ohlc"].astype(bool)

        extent = candles.loc[
            (candles["source_index"] >= left)
            & (candles["source_index"] <= right)
        ].copy()
        extreme = candles.loc[candles["source_index"] == pivot_index].iloc[0]
        confirm_row = candles.loc[candles["source_index"] == confirm].iloc[0]
        left_rows = extent.loc[extent["source_index"] < pivot_index].copy()
        right_rows = extent.loc[extent["source_index"] > pivot_index].copy()

        checks: list[dict[str, object]] = []
        for side, rows, comparator in (
            ("left", left_rows.iloc[::-1], "high"),
            ("right", right_rows, "high"),
        ):
            for step, row in enumerate(rows.itertuples(index=False), start=1):
                if comparator == "high":
                    passed = float(extreme["high"]) > float(row.high)
                else:
                    passed = float(extreme["low"]) < float(row.low)
                checks.append(
                    {
                        "side": side,
                        "k": step,
                        "relation": f"high[{pivot_index}] > high[{int(row.source_index)}]"
                        if comparator == "high"
                        else f"low[{pivot_index}] < low[{int(row.source_index)}]",
                        "extreme": float(extreme[comparator]),
                        "neighbour": float(getattr(row, comparator)),
                        "passed": bool(passed),
                    }
                )
        high_checks = list(checks)
        low_checks: list[dict[str, object]] = []
        for side, rows, comparator in (
            ("left", left_rows.iloc[::-1], "low"),
            ("right", right_rows, "low"),
        ):
            for step, row in enumerate(rows.itertuples(index=False), start=1):
                low_checks.append(
                    {
                        "side": side,
                        "k": step,
                        "relation": f"low[{pivot_index}] < low[{int(row.source_index)}]",
                        "extreme": float(extreme["low"]),
                        "neighbour": float(row.low),
                        "passed": bool(float(extreme["low"]) < float(row.low)),
                    }
                )

        pivot_type = str(pivot["pivot_type"])
        expected_price = float(extreme["high" if pivot_type == "HIGH" else "low"])
        classification = pivot["classification"]
        classification = "" if pd.isna(classification) else str(classification)
        trend = pivot["trend"]
        trend = "" if pd.isna(trend) else str(trend)
        drop_reason = pivot["drop_reason"]
        drop_reason = "" if pd.isna(drop_reason) else str(drop_reason)
        return {
            "raw_id": int(raw_id),
            "pivot_type": pivot_type,
            "pivot_price": float(pivot["pivot_price"]),
            "pivot_index": pivot_index,
            "pivot_time": pd.Timestamp(pivot["pivot_time"]),
            "classification": classification,
            "structural_sequence": (
                None
                if pd.isna(pivot["structural_sequence"])
                else int(pivot["structural_sequence"])
            ),
            "trend": trend,
            "accepted": bool(pivot["accepted"]),
            "drop_reason": drop_reason,
            "dual_pivot": bool(pivot["dual_pivot"]),
            "confirmation_delay_bars": int(pivot["confirmation_delay_bars"]),
            "confirmation_delay_minutes": float(
                pivot["confirmation_delay_minutes"]
            ),
            "confirm_index": confirm,
            "confirm_time": pd.Timestamp(pivot["confirm_time"]),
            "confirm_close": float(confirm_row["close"]),
            "available_at": pd.Timestamp(pivot["confirm_time"]).isoformat(),
            "available_before_confirmation": False,
            "source_price_matches": bool(
                np.isclose(float(pivot["pivot_price"]), expected_price, rtol=0, atol=0)
            ),
            "strict_conditions_satisfied": bool(
                pivot["strict_conditions_satisfied"]
            ),
            "window_all_valid": bool(pivot["window_all_valid"]),
            "high_checks": high_checks,
            "low_checks": low_checks,
            "candles": candles.to_dict("records"),
            "extreme_candle": extreme.to_dict(),
            "confirmation_candle": confirm_row.to_dict(),
            "left_candles": left_rows.to_dict("records"),
            "right_candles": right_rows.to_dict("records"),
            "strict_high": all(item["passed"] for item in high_checks),
            "strict_low": all(item["passed"] for item in low_checks),
        }

    def file_sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


def trend_colors() -> dict[str, str]:
    return {
        "BULLISH": "rgba(38, 166, 91, 0.09)",
        "BEARISH": "rgba(211, 47, 47, 0.09)",
        "TRANSITIONAL": "rgba(255, 160, 0, 0.08)",
        "UNDETERMINED": "rgba(120, 120, 120, 0.04)",
    }


def trend_order() -> tuple[str, ...]:
    return tuple(TREND_ORDER)
