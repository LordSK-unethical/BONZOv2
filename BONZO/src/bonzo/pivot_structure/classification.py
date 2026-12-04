"""Alternating structural sequence, labels and per-candle publication."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .config import PivotConfig
from .detector import PIVOT_HIGH, PIVOT_LOW, RAW_COLUMNS

CLASS_NONE = ""
CLASS_HH = "HH"
CLASS_HL = "HL"
CLASS_LH = "LH"
CLASS_LL = "LL"
CLASS_EQH = "EQH"
CLASS_EQL = "EQL"

TREND_UNDETERMINED = "UNDETERMINED"
TREND_BULLISH = "BULLISH"
TREND_BEARISH = "BEARISH"
TREND_TRANSITIONAL = "TRANSITIONAL"
TREND_ORDER = (
    TREND_BULLISH,
    TREND_BEARISH,
    TREND_TRANSITIONAL,
    TREND_UNDETERMINED,
)

DROP_DUAL = "dual_pivot_ambiguous"
DROP_LESS_EXTREME = "less_extreme_same_type"
DROP_EQUAL_EXTREME = "equal_extreme_kept_earlier"


def classify_high(price: float, previous: float | None, tolerance: float = 0.0) -> str:
    if previous is None or not np.isfinite(previous):
        return CLASS_NONE
    if price > previous + tolerance:
        return CLASS_HH
    if price < previous - tolerance:
        return CLASS_LH
    return CLASS_EQH


def classify_low(price: float, previous: float | None, tolerance: float = 0.0) -> str:
    if previous is None or not np.isfinite(previous):
        return CLASS_NONE
    if price > previous + tolerance:
        return CLASS_HL
    if price < previous - tolerance:
        return CLASS_LL
    return CLASS_EQL


def trend_from_classes(high_class: str, low_class: str) -> str:
    if not high_class or not low_class:
        return TREND_UNDETERMINED
    if high_class == CLASS_HH and low_class == CLASS_HL:
        return TREND_BULLISH
    if high_class == CLASS_LH and low_class == CLASS_LL:
        return TREND_BEARISH
    return TREND_TRANSITIONAL


@dataclass(frozen=True)
class StructuralPoint:
    raw_id: int
    pivot_type: str
    classification: str
    price: float
    pivot_index: int
    pivot_time: pd.Timestamp
    confirm_index: int
    confirm_time: pd.Timestamp
    structural_sequence: int
    bars_extreme_to_confirm: int
    confirmation_delay_minutes: float
    trend: str
    trend_transition: bool
    same_type_candidates: int
    replaced_candidates: int


@dataclass(frozen=True)
class StructuralDecision:
    """One resolved run of same-type pivots."""

    selected: StructuralPoint | None
    dropped: tuple[tuple[int, str], ...]


class StructuralSequencer:
    """Build a deterministic alternating high/low sequence.

    Consecutive same-type pivots are held as a run.  When an opposite pivot
    arrives the most extreme member of the run enters the structural sequence;
    the rest are retained in the raw output with an explicit ``drop_reason``.
    A dual high/low candle is never allowed into the structural sequence because
    its internal high/low order is unknowable from M5 OHLC data.
    """

    def __init__(self, config: PivotConfig | None = None) -> None:
        self.config = config or PivotConfig()
        self._pending_type: str | None = None
        self._pending: list[dict[str, object]] = []
        self._last_high_price: float | None = None
        self._last_low_price: float | None = None
        self._high_class = CLASS_NONE
        self._low_class = CLASS_NONE
        self._trend = TREND_UNDETERMINED
        self._sequence = 0

    @property
    def sequence(self) -> int:
        return self._sequence

    def add(self, pivot: Mapping[str, object] | pd.Series) -> list[StructuralDecision]:
        row = dict(pivot)
        if bool(row.get("dual_pivot", False)):
            return [
                StructuralDecision(
                    selected=None,
                    dropped=((int(row["raw_id"]), DROP_DUAL),),
                )
            ]

        pivot_type = str(row["pivot_type"])
        if self._pending_type is None:
            self._pending_type = pivot_type
            self._pending = [row]
            return []
        if pivot_type == self._pending_type:
            self._pending.append(row)
            return []
        decision = self._flush()
        self._pending_type = pivot_type
        self._pending = [row]
        return [decision] if decision is not None else []

    def finish(self) -> list[StructuralDecision]:
        decision = self._flush()
        return [decision] if decision is not None else []

    def _pick(self) -> dict[str, object]:
        assert self._pending
        if self._pending_type == PIVOT_HIGH:
            return max(
                self._pending,
                key=lambda row: (
                    float(row["pivot_price"]),
                    -int(row["pivot_index"]),
                    -int(row["raw_id"]),
                ),
            )
        return min(
            self._pending,
            key=lambda row: (
                float(row["pivot_price"]),
                int(row["pivot_index"]),
                int(row["raw_id"]),
            ),
        )

    def _flush(self) -> StructuralDecision | None:
        if not self._pending:
            self._pending_type = None
            return None

        selected = self._pick()
        pivot_type = str(selected["pivot_type"])
        price = float(selected["pivot_price"])
        tolerance = float(self.config.equality_tolerance)
        if pivot_type == PIVOT_HIGH:
            classification = classify_high(price, self._last_high_price, tolerance)
            self._last_high_price = price
            if classification:
                self._high_class = classification
        else:
            classification = classify_low(price, self._last_low_price, tolerance)
            self._last_low_price = price
            if classification:
                self._low_class = classification

        new_trend = trend_from_classes(self._high_class, self._low_class)
        transition = new_trend != self._trend and self._trend != TREND_UNDETERMINED
        self._trend = new_trend
        self._sequence += 1

        dropped: list[tuple[int, str]] = []
        for row in self._pending:
            if int(row["raw_id"]) == int(selected["raw_id"]):
                continue
            reason = (
                DROP_EQUAL_EXTREME
                if abs(float(row["pivot_price"]) - price) <= tolerance
                else DROP_LESS_EXTREME
            )
            dropped.append((int(row["raw_id"]), reason))

        point = StructuralPoint(
            raw_id=int(selected["raw_id"]),
            pivot_type=pivot_type,
            classification=classification,
            price=price,
            pivot_index=int(selected["pivot_index"]),
            pivot_time=pd.Timestamp(selected["pivot_time"]),
            confirm_index=int(selected["confirm_index"]),
            confirm_time=pd.Timestamp(selected["confirm_time"]),
            structural_sequence=self._sequence,
            bars_extreme_to_confirm=int(selected["confirmation_delay_bars"]),
            confirmation_delay_minutes=float(
                selected["confirmation_delay_minutes"]
            ),
            trend=new_trend,
            trend_transition=bool(transition),
            same_type_candidates=len(self._pending),
            replaced_candidates=len(dropped),
        )
        self._pending = []
        self._pending_type = None
        return StructuralDecision(selected=point, dropped=tuple(dropped))


def build_structure(
    raw_pivots: pd.DataFrame,
    config: PivotConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(raw_enriched, accepted_structural)``.

    Every raw row receives an explicit accepted flag and, when rejected, a
    reason.  The accepted table is sorted by structural sequence.
    """

    cfg = config or PivotConfig()
    if raw_pivots.empty:
        enriched = raw_pivots.copy()
        for name in RAW_COLUMNS:
            if name not in enriched.columns:
                if name in {"accepted", "trend_transition"}:
                    enriched[name] = pd.Series(dtype="bool")
                elif name == "structural_sequence":
                    enriched[name] = pd.Series(dtype="Int64")
                else:
                    enriched[name] = pd.Series(dtype="object")
        accepted = enriched.loc[enriched["accepted"]].copy()
        return enriched[list(RAW_COLUMNS)], accepted.reset_index(drop=True)

    enriched = raw_pivots.copy().reset_index(drop=True)
    count = len(enriched)
    accepted = np.zeros(count, dtype=bool)
    sequence = np.full(count, -1, dtype=np.int64)
    classification = np.full(count, "", dtype=object)
    trend = np.full(count, "", dtype=object)
    transition = np.zeros(count, dtype=bool)
    drop_reason = np.full(count, "", dtype=object)

    sequencer = StructuralSequencer(cfg)
    decisions: list[StructuralDecision] = []
    ordered = enriched.sort_values(
        ["confirm_index", "raw_id"], kind="stable"
    )
    for row in ordered.to_dict("records"):
        decisions.extend(sequencer.add(row))
    decisions.extend(sequencer.finish())

    raw_ids = enriched["raw_id"].to_numpy(dtype=np.int64)
    max_id = int(raw_ids.max()) if raw_ids.size else -1
    position = np.full(max_id + 1, -1, dtype=np.int64)
    position[raw_ids] = np.arange(count, dtype=np.int64)

    for decision in decisions:
        for raw_id, reason in decision.dropped:
            pos = position[raw_id]
            if pos >= 0:
                drop_reason[pos] = reason
        point = decision.selected
        if point is None:
            continue
        pos = position[point.raw_id]
        accepted[pos] = True
        sequence[pos] = point.structural_sequence
        classification[pos] = point.classification
        trend[pos] = point.trend
        transition[pos] = point.trend_transition

    enriched["accepted"] = accepted
    seq_series = pd.Series(sequence, dtype="Int64")
    enriched["structural_sequence"] = seq_series.mask(seq_series < 0)
    enriched["classification"] = classification
    enriched["trend"] = trend
    enriched["trend_transition"] = transition
    enriched["drop_reason"] = drop_reason
    accepted_frame = (
        enriched.loc[enriched["accepted"]]
        .sort_values("structural_sequence", kind="stable")
        .reset_index(drop=True)
    )
    return enriched[list(RAW_COLUMNS)], accepted_frame


def _ms_to_utc_series(values: np.ndarray, missing: int) -> pd.Series:
    """Convert epoch-millisecond integers to a tz-aware series, keeping NaT."""

    raw = values.astype(np.int64, copy=True)
    mask = raw == missing
    series = pd.Series(pd.to_datetime(raw, unit="ms", utc=True))
    if mask.any():
        series = series.mask(mask, pd.NaT)
    return series.astype("datetime64[ms, UTC]")


def build_structural_series(
    candles: pd.DataFrame,
    raw_enriched: pd.DataFrame,
    structural: pd.DataFrame,
    config: PivotConfig | None = None,
    gaps: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach causal per-candle structure fields to the original candles.

    The result contains one row per source candle with unmodified OHLCV.  Fields
    are published on the confirmation bar of an accepted structural point; the
    trend and confirmed count then carry forward without retroactive changes.
    """

    cfg = config or PivotConfig()
    out = candles.reset_index(drop=True).copy()
    n = len(out)
    if n == 0:
        return out

    pivot_type = np.full(n, "", dtype=object)
    classification = np.full(n, "", dtype=object)
    swing_price = np.full(n, np.nan, dtype=np.float64)
    missing_ms = np.iinfo(np.int64).min
    swing_extreme_ms = np.full(n, missing_ms, dtype=np.int64)
    swing_confirm_ms = np.full(n, missing_ms, dtype=np.int64)
    swing_extreme_index = np.full(n, -1, dtype=np.int64)
    event_confirm_index = np.full(n, -1, dtype=np.int64)
    bars_extreme_to_confirm = np.full(n, -1, dtype=np.int64)
    structural_sequence = np.full(n, -1, dtype=np.int64)
    trend_values = np.full(n, np.nan, dtype=object)
    trend_transition = np.zeros(n, dtype=bool)
    count_values = np.zeros(n, dtype=np.int32)
    structural_published = np.zeros(n, dtype=bool)
    raw_pivot_high = np.zeros(n, dtype=bool)
    raw_pivot_low = np.zeros(n, dtype=bool)
    dual_pivot = np.zeros(n, dtype=bool)
    raw_counts = np.zeros(n, dtype=np.int32)

    if not structural.empty:
        ordered = structural.sort_values(
            ["confirm_index", "structural_sequence"], kind="stable"
        )
        for point in ordered.itertuples(index=False):
            idx = int(point.confirm_index)
            if idx < 0 or idx >= n:
                raise ValueError(
                    f"structural confirmation index {idx} is outside the candle frame"
                )
            pivot_type[idx] = str(point.pivot_type)
            classification[idx] = str(point.classification)
            swing_price[idx] = float(point.pivot_price)
            swing_extreme_ms[idx] = (
                pd.Timestamp(point.pivot_time).value // 1_000_000
            )
            swing_confirm_ms[idx] = (
                pd.Timestamp(point.confirm_time).value // 1_000_000
            )
            swing_extreme_index[idx] = int(point.pivot_index)
            event_confirm_index[idx] = idx
            bars_extreme_to_confirm[idx] = int(point.confirmation_delay_bars)
            structural_sequence[idx] = int(point.structural_sequence)
            trend_transition[idx] = bool(point.trend_transition)
            structural_published[idx] = True
            trend_values[idx] = str(point.trend)
            count_values[idx] = int(point.structural_sequence)

    if not raw_enriched.empty:
        high_confirm = raw_enriched.loc[
            raw_enriched["pivot_type"] == PIVOT_HIGH, "confirm_index"
        ].to_numpy(dtype=np.int64)
        low_confirm = raw_enriched.loc[
            raw_enriched["pivot_type"] == PIVOT_LOW, "confirm_index"
        ].to_numpy(dtype=np.int64)
        valid_high = high_confirm[(high_confirm >= 0) & (high_confirm < n)]
        valid_low = low_confirm[(low_confirm >= 0) & (low_confirm < n)]
        # Raw markers are published on the confirmation bar, never on the
        # extreme bar, so even the auxiliary flags cannot leak a pivot early.
        raw_pivot_high[valid_high] = True
        raw_pivot_low[valid_low] = True

        confirm = raw_enriched["confirm_index"].to_numpy(dtype=np.int64)
        valid_confirm = confirm[(confirm >= 0) & (confirm < n)]
        if valid_confirm.size:
            raw_counts = np.bincount(
                valid_confirm, minlength=n
            ).astype(np.int32)[:n]
        dual_confirm = raw_enriched.loc[
            raw_enriched["dual_pivot"], "confirm_index"
        ].to_numpy(dtype=np.int64)
        valid_dual = dual_confirm[
            (dual_confirm >= 0) & (dual_confirm < n)
        ]
        dual_pivot[valid_dual] = True

    trend_series = pd.Series(trend_values, index=out.index)
    out["pivot_type"] = pivot_type
    out["classification"] = classification
    out["swing_price"] = swing_price
    out["swing_extreme_time"] = _ms_to_utc_series(swing_extreme_ms, missing_ms)
    out["swing_confirm_time"] = _ms_to_utc_series(swing_confirm_ms, missing_ms)
    out["swing_extreme_index"] = swing_extreme_index
    out["confirm_index"] = event_confirm_index
    out["bars_extreme_to_confirm"] = bars_extreme_to_confirm
    out["structural_sequence"] = structural_sequence
    out["trend"] = trend_series.ffill().fillna(TREND_UNDETERMINED)
    out["trend_transition"] = trend_transition
    out["structural_published"] = structural_published
    out["confirmed_structural_count"] = (
        pd.Series(count_values, index=out.index)
        .replace(0, np.nan)
        .ffill()
        .fillna(0)
        .astype(np.int32)
    )
    out["raw_pivot_count"] = raw_counts
    out["raw_pivot_high"] = raw_pivot_high
    out["raw_pivot_low"] = raw_pivot_low
    out["dual_pivot"] = dual_pivot
    out["invalid_ohlc"] = ~_valid_mask(out)
    out["timestamp_gap_before"] = False
    out["timestamp_gap_after"] = False
    out["gap_after_minutes"] = np.float64(0.0)

    if gaps is not None and not gaps.empty:
        gap_from = pd.DatetimeIndex(pd.to_datetime(gaps["from"], utc=True))
        gap_to = pd.DatetimeIndex(pd.to_datetime(gaps["to"], utc=True))
        duration = dict(
            zip(
                pd.to_datetime(gaps["from"], utc=True),
                pd.to_numeric(gaps["gap_minutes"], errors="coerce").fillna(0.0),
            )
        )
        timestamps = pd.DatetimeIndex(out["timestamp"])
        out["timestamp_gap_before"] = timestamps.isin(gap_to)
        out["timestamp_gap_after"] = timestamps.isin(gap_from)
        out["gap_after_minutes"] = (
            pd.Series(timestamps, index=out.index)
            .map(duration)
            .fillna(0.0)
            .astype(np.float64)
        )

    return out


def _valid_mask(frame: pd.DataFrame) -> np.ndarray:
    o = frame["open"].to_numpy(dtype=np.float64)
    h = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    c = frame["close"].to_numpy(dtype=np.float64)
    finite = np.isfinite(o) & np.isfinite(h) & np.isfinite(low) & np.isfinite(c)
    with np.errstate(invalid="ignore"):
        return (
            finite
            & (h >= low)
            & (h >= o)
            & (h >= c)
            & (low <= o)
            & (low <= c)
        )
