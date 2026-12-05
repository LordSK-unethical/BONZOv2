"""Structural-leg reconstruction from confirmed 2L/2R pivots.

Two distinct information sets are produced and kept strictly separate:

``labels`` / ``legs``
    Reconstructed with the *complete* historical pivot sequence.  They may use
    future-confirmed pivots because they are training targets and audit
    metadata.  They are never used as model features.

``causal_state``
    Computed only from pivots whose ``confirm_index`` is at or before the candle
    being described, plus OHLCV at or before that candle.  These are the only
    structure features allowed into the model.

The legacy per-candle ``struct_*`` publication in
``bonzo.pivot_structure.classification.build_structural_series`` publishes an
accepted pivot on its *own* confirmation bar even though the alternating
sequence can only select that pivot when a later opposite pivot confirms.  That
retroactive publication is a genuine look-ahead defect and is therefore not
reused here.  This module reconstructs the eventual sequence from raw pivots for
labels and builds a confirmation-timestamped causal state for features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from bonzo.pivot_structure.classification import (
    CLASS_EQH,
    CLASS_EQL,
    CLASS_HH,
    CLASS_HL,
    CLASS_LH,
    CLASS_LL,
    build_structure,
)
from bonzo.pivot_structure.detector import PIVOT_HIGH, PIVOT_LOW

from .config import (
    EXPECTED_DESTINATION,
    LABEL_BY_ORIGIN,
    LEG_COMPLETED,
    LEG_INVALIDATED,
    LEG_UNRESOLVED,
    STRUCTURAL_CLASSES,
    StructuralLabelConfig,
)

#: Structural classes that have a defined expected destination.
_VALID_ORIGINS = (CLASS_HH, CLASS_HL, CLASS_LH, CLASS_LL)
_EQUAL_ORIGINS = (CLASS_EQH, CLASS_EQL)

_CLASS_CODE = {
    CLASS_HH: 2.0,
    CLASS_HL: 1.0,
    CLASS_LH: -1.0,
    CLASS_LL: -2.0,
    CLASS_EQH: 0.0,
    CLASS_EQL: 0.0,
    "": np.nan,
}

_EXPECTED_CODE = {
    CLASS_HH: _CLASS_CODE[CLASS_HL],
    CLASS_HL: _CLASS_CODE[CLASS_HH],
    CLASS_LH: _CLASS_CODE[CLASS_LL],
    CLASS_LL: _CLASS_CODE[CLASS_LH],
    CLASS_EQH: np.nan,
    CLASS_EQL: np.nan,
    "": np.nan,
}

_LEG_COLUMNS = (
    "leg_id",
    "origin_raw_id",
    "origin_type",
    "origin_class",
    "origin_price",
    "origin_index",
    "start_index",
    "end_index",
    "expected_destination",
    "label",
    "outcome",
    "actual_destination",
    "leg_bars",
    "next_origin_confirm_index",
    "causal_visible_at_start",
)

_LEG_DTYPES = {
    "leg_id": "int64",
    "origin_raw_id": "int64",
    "origin_type": "object",
    "origin_class": "object",
    "origin_price": "float64",
    "origin_index": "int64",
    "start_index": "int64",
    "end_index": "int64",
    "expected_destination": "object",
    "label": "object",
    "outcome": "object",
    "actual_destination": "object",
    "leg_bars": "int64",
    "next_origin_confirm_index": "int64",
    "causal_visible_at_start": "bool",
}

_CANDLE_COLUMNS = (
    "leg_id",
    "label",
    "leg_origin_type",
    "leg_origin_class",
    "leg_origin_price",
    "leg_origin_index",
    "leg_origin_confirm_index",
    "leg_expected_destination",
    "leg_actual_destination",
    "leg_outcome",
    "leg_start_index",
    "leg_end_index",
    "leg_bars",
    "leg_elapsed",
    "leg_progress",
    "label_end_index",
    "label_bars",
    "label_exclusion_reason",
    "gap_before_flag",
    "leg_has_gap",
    "leg_gap_count",
)


@dataclass(frozen=True)
class StructuralLabelResult:
    """Per-candle labels plus the leg table and construction diagnostics."""

    labels: pd.DataFrame
    legs: pd.DataFrame
    diagnostics: Mapping[str, object]


@dataclass(frozen=True)
class CausalStateResult:
    """Causal structural state features and construction diagnostics."""

    features: pd.DataFrame
    diagnostics: Mapping[str, object]


def _validate_ohlcv(frame: pd.DataFrame) -> None:
    required = ("timestamp", "open", "high", "low", "close")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(
            "structural label frame is missing required column(s): "
            + ", ".join(missing)
        )
    if frame.empty:
        raise ValueError("structural label frame is empty")
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    if timestamps.duplicated().any():
        raise ValueError("structural label frame contains duplicate timestamps")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("structural label frame is not chronologically ordered")


def _validate_raw_pivots(raw: pd.DataFrame, n_rows: int) -> None:
    required = (
        "raw_id",
        "pivot_type",
        "pivot_index",
        "pivot_price",
        "pivot_time",
        "confirm_index",
        "confirm_time",
        "confirmation_delay_bars",
        "confirmation_delay_minutes",
        "dual_pivot",
    )
    missing = [name for name in required if name not in raw.columns]
    if missing:
        raise ValueError(
            "raw pivot frame is missing required column(s): "
            + ", ".join(missing)
        )
    if raw.empty:
        raise ValueError("raw pivot frame is empty")
    pivot_index = pd.to_numeric(raw["pivot_index"], errors="coerce")
    confirm_index = pd.to_numeric(raw["confirm_index"], errors="coerce")
    if pivot_index.isna().any() or confirm_index.isna().any():
        raise ValueError("raw pivots contain missing pivot/confirm indices")
    if int(confirm_index.min()) < 0 or int(confirm_index.max()) >= n_rows:
        raise ValueError(
            "raw pivot confirmation index is outside the candle frame"
        )
    if int(pivot_index.min()) < 0 or int(pivot_index.max()) >= n_rows:
        raise ValueError("raw pivot extreme index is outside the candle frame")
    if (confirm_index < pivot_index).any():
        raise ValueError(
            "raw pivots contain confirmation indices before the extreme index"
        )
    types = set(raw["pivot_type"].astype(str).unique())
    if not types.issubset({PIVOT_HIGH, PIVOT_LOW}):
        raise ValueError("raw pivots contain unknown pivot_type values")


def _leg_records(accepted: pd.DataFrame, n_rows: int) -> pd.DataFrame:
    """Turn an accepted alternating structural sequence into a leg table."""

    if accepted.empty:
        return pd.DataFrame(
            {
                name: pd.Series(dtype=_LEG_DTYPES[name])
                for name in _LEG_COLUMNS
            }
        )

    required = (
        "raw_id",
        "pivot_type",
        "pivot_index",
        "pivot_price",
        "confirm_index",
        "classification",
    )
    missing = [name for name in required if name not in accepted.columns]
    if missing:
        raise ValueError(
            "accepted structural frame is missing column(s): "
            + ", ".join(missing)
        )

    work = accepted.loc[:, list(required)].copy().reset_index(drop=True)
    work["confirm_index"] = pd.to_numeric(
        work["confirm_index"], errors="raise"
    ).astype(np.int64)
    work["pivot_index"] = pd.to_numeric(
        work["pivot_index"], errors="raise"
    ).astype(np.int64)
    work["pivot_price"] = pd.to_numeric(
        work["pivot_price"], errors="raise"
    ).astype(np.float64)
    work["classification"] = work["classification"].astype(object).fillna("")
    work["classification"] = work["classification"].astype(str)
    work = work.sort_values(
        ["confirm_index", "pivot_index", "raw_id"], kind="stable"
    ).reset_index(drop=True)

    starts = work["confirm_index"].to_numpy(dtype=np.int64)
    if starts.size > 1 and np.any(np.diff(starts) < 0):
        raise ValueError("accepted structural sequence is not confirmation-ordered")

    records: list[dict[str, object]] = []
    for position in range(len(work)):
        origin = work.iloc[position]
        origin_class = str(origin["classification"])
        start = int(origin["confirm_index"])
        if position + 1 < len(work):
            following = work.iloc[position + 1]
            next_start = int(following["confirm_index"])
            end = next_start - 1
            actual_destination = str(following["classification"])
            expected = EXPECTED_DESTINATION.get(origin_class, "")
            if not expected:
                outcome = LEG_UNRESOLVED
            elif actual_destination == expected:
                outcome = LEG_COMPLETED
            else:
                outcome = LEG_INVALIDATED
        else:
            next_start = -1
            end = int(n_rows) - 1
            actual_destination = ""
            expected = EXPECTED_DESTINATION.get(origin_class, "")
            outcome = LEG_UNRESOLVED

        # A zero-length leg can only occur if two accepted points share a
        # confirmation bar.  The current raw artefact has no such bar, but the
        # guard keeps the invariant explicit instead of silently producing a
        # negative span.
        if end < start:
            end = start
        leg_bars = end - start + 1
        label = LABEL_BY_ORIGIN.get(origin_class, "")
        records.append(
            {
                "leg_id": position,
                "origin_raw_id": int(origin["raw_id"]),
                "origin_type": str(origin["pivot_type"]),
                "origin_class": origin_class,
                "origin_price": float(origin["pivot_price"]),
                "origin_index": int(origin["pivot_index"]),
                "start_index": start,
                "end_index": end,
                "expected_destination": expected,
                "label": label,
                "outcome": outcome,
                "actual_destination": actual_destination,
                "leg_bars": leg_bars,
                "next_origin_confirm_index": next_start,
                # The accepted point is only selected when the following
                # opposite pivot confirms, so at the origin's own confirmation
                # bar the eventual leg identity is not yet knowable.  This flag
                # documents that distinction for the label audit.
                "causal_visible_at_start": bool(next_start < 0 or start < next_start),
            }
        )

    legs = pd.DataFrame.from_records(records, columns=list(_LEG_COLUMNS))
    for name, dtype in _LEG_DTYPES.items():
        if dtype == "object":
            legs[name] = legs[name].astype(object).fillna("").astype(str)
        else:
            legs[name] = legs[name].astype(dtype)
    if not set(legs["label"].unique()).issubset(set(STRUCTURAL_CLASSES) | {""}):
        raise RuntimeError("leg table contains an unexpected structural label")
    return legs


def _assign_legs_to_candles(
    frame: pd.DataFrame,
    legs: pd.DataFrame,
    *,
    expected_bar_minutes: float,
) -> pd.DataFrame:
    n = len(frame)
    index = np.arange(n, dtype=np.int64)
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    step_ms = int(round(float(expected_bar_minutes) * 60_000))
    deltas = (
        timestamps.to_numpy(dtype="datetime64[ms]")
        .astype(np.int64)
        if n
        else np.array([], dtype=np.int64)
    )
    gap_before = np.zeros(n, dtype=bool)
    if n > 1:
        gap_before[1:] = np.diff(deltas) != step_ms

    if legs.empty:
        result = pd.DataFrame(index=frame.index)
        result["leg_id"] = np.full(n, -1, dtype=np.int64)
        result["label"] = np.full(n, "", dtype=object)
        result["label_exclusion_reason"] = np.full(
            n, "no_structural_points", dtype=object
        )
        result["label_end_index"] = np.full(n, -1, dtype=np.int64)
        result["label_bars"] = np.full(n, -1, dtype=np.int64)
        result["gap_before_flag"] = gap_before
        result["leg_has_gap"] = np.zeros(n, dtype=bool)
        result["leg_gap_count"] = np.zeros(n, dtype=np.int64)
        return result

    starts = legs["start_index"].to_numpy(dtype=np.int64)
    if np.any(np.diff(starts) < 0):
        raise ValueError("leg start indices must be non-decreasing")
    position = np.searchsorted(starts, index, side="right") - 1
    visible = position >= 0
    safe = np.where(visible, position, 0)

    def take(column: str, dtype=None) -> np.ndarray:
        values = legs[column].to_numpy()[safe]
        if dtype is not None:
            values = values.astype(dtype)
        return values

    leg_id = np.where(visible, take("leg_id", np.int64), -1).astype(np.int64)
    origin_class = np.where(visible, take("origin_class", object), "").astype(object)
    origin_type = np.where(visible, take("origin_type", object), "").astype(object)
    origin_price = np.where(
        visible, take("origin_price", np.float64), np.nan
    ).astype(np.float64)
    origin_index = np.where(visible, take("origin_index", np.int64), -1).astype(
        np.int64
    )
    start_index = np.where(visible, take("start_index", np.int64), -1).astype(
        np.int64
    )
    end_index = np.where(visible, take("end_index", np.int64), -1).astype(
        np.int64
    )
    expected = np.where(
        visible, take("expected_destination", object), ""
    ).astype(object)
    actual = np.where(visible, take("actual_destination", object), "").astype(object)
    outcome = np.where(visible, take("outcome", object), "").astype(object)
    leg_bars = np.where(visible, take("leg_bars", np.int64), -1).astype(np.int64)
    label = np.where(visible, take("label", object), "").astype(object)

    leg_elapsed = np.where(visible, index - start_index + 1, -1).astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        progress = np.where(
            visible & (leg_bars > 0),
            leg_elapsed.astype(np.float64) / leg_bars.astype(np.float64),
            np.nan,
        )
    progress = np.clip(progress, 0.0, 1.0)

    # Gap metadata: cumulative gap count inside each leg.  Gaps are never
    # filled or used to relabel; they are only reported.
    gap_prefix = np.concatenate(([0], np.cumsum(gap_before.astype(np.int64))))
    leg_gap_count = np.zeros(n, dtype=np.int64)
    if visible.any():
        end_for_gap = np.clip(end_index + 1, 0, n)
        start_for_gap = np.clip(start_index + 1, 0, n)
        leg_gap_count[visible] = (
            gap_prefix[end_for_gap[visible]] - gap_prefix[start_for_gap[visible]]
        )
    leg_has_gap = leg_gap_count > 0

    exclusion = np.full(n, "", dtype=object)
    exclusion[~visible] = "before_first_structural_point"
    ambiguous = visible & ~np.isin(label, STRUCTURAL_CLASSES)
    exclusion[ambiguous] = np.where(
        np.isin(origin_class[ambiguous], _EQUAL_ORIGINS),
        "ambiguous_origin_equal_extreme",
        "unclassified_origin",
    )

    result = pd.DataFrame(index=frame.index)
    result["leg_id"] = leg_id
    result["label"] = np.where(np.isin(label, STRUCTURAL_CLASSES), label, "")
    result["leg_origin_type"] = origin_type
    result["leg_origin_class"] = origin_class
    result["leg_origin_price"] = origin_price
    result["leg_origin_index"] = origin_index
    result["leg_origin_confirm_index"] = start_index
    result["leg_expected_destination"] = expected
    result["leg_actual_destination"] = actual
    result["leg_outcome"] = outcome
    result["leg_start_index"] = start_index
    result["leg_end_index"] = end_index
    result["leg_bars"] = leg_bars
    result["leg_elapsed"] = leg_elapsed
    result["leg_progress"] = progress
    result["label_end_index"] = np.where(
        np.isin(label, STRUCTURAL_CLASSES), end_index, -1
    )
    result["label_bars"] = np.where(
        np.isin(label, STRUCTURAL_CLASSES), end_index - index + 1, -1
    )
    result["label_exclusion_reason"] = exclusion
    result["gap_before_flag"] = gap_before
    result["leg_has_gap"] = leg_has_gap
    result["leg_gap_count"] = leg_gap_count
    return result


def reconstruct_structural_legs(
    raw_pivots: pd.DataFrame,
    n_rows: int,
    config: StructuralLabelConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Return ``(legs, accepted_sequence, diagnostics)``.

    The alternating sequence is rebuilt from the stored raw pivots with the
    project's existing :func:`build_structure`.  Rebuilding (rather than trusting
    the saved publication columns) keeps this experiment reproducible even if a
    later pivot-pipeline correction changes the publication layer.
    """

    cfg = config or StructuralLabelConfig()
    _validate_raw_pivots(raw_pivots, n_rows)
    pivot_cfg = cfg.pivot_config()
    enriched, accepted = build_structure(raw_pivots, pivot_cfg)
    legs = _leg_records(accepted, n_rows)

    valid = legs["label"].isin(STRUCTURAL_CLASSES) if not legs.empty else pd.Series(dtype=bool)
    resolved = legs["outcome"].isin([LEG_COMPLETED, LEG_INVALIDATED]) if not legs.empty else pd.Series(dtype=bool)
    diagnostics: dict[str, object] = {
        "rows": int(n_rows),
        "raw_pivots": int(len(raw_pivots)),
        "raw_dual_pivots": int(raw_pivots["dual_pivot"].astype(bool).sum()),
        "accepted_points": int(len(accepted)),
        "legs": int(len(legs)),
        "four_class_legs": int(valid.sum()) if len(legs) else 0,
        "excluded_legs_ambiguous_origin": int((~valid).sum()) if len(legs) else 0,
        "resolved_legs": int(resolved.sum()) if len(legs) else 0,
        "completed_legs": int((legs["outcome"] == LEG_COMPLETED).sum()) if len(legs) else 0,
        "invalidated_legs": int((legs["outcome"] == LEG_INVALIDATED).sum()) if len(legs) else 0,
        "unresolved_legs": int((legs["outcome"] == LEG_UNRESOLVED).sum()) if len(legs) else 0,
        "completion_rate_resolved": (
            float((legs["outcome"] == LEG_COMPLETED).sum() / resolved.sum())
            if resolved.sum()
            else None
        ),
        "leg_bars": _describe_series(legs["leg_bars"]) if len(legs) else {},
        "class_counts": (
            {name: int((legs["label"] == name).sum()) for name in STRUCTURAL_CLASSES}
            if len(legs)
            else {name: 0 for name in STRUCTURAL_CLASSES}
        ),
        "outcome_by_class": (
            {
                name: {
                    outcome: int(
                        ((legs["label"] == name) & (legs["outcome"] == outcome)).sum()
                    )
                    for outcome in (LEG_COMPLETED, LEG_INVALIDATED, LEG_UNRESOLVED)
                }
                for name in STRUCTURAL_CLASSES
            }
            if len(legs)
            else {}
        ),
    }

    # If the saved artefact carries its own accepted flags, verify the rebuilt
    # sequence agrees.  A mismatch is a hard error: labels must not silently
    # drift from the pivot artefact used by the rest of the project.
    if "accepted" in raw_pivots.columns:
        saved = raw_pivots.loc[raw_pivots["accepted"].astype(bool)].copy()
        if "structural_sequence" in saved.columns:
            saved = saved.sort_values("structural_sequence", kind="stable")
        saved_ids = saved["raw_id"].to_numpy(dtype=np.int64) if len(saved) else np.array([], dtype=np.int64)
        rebuilt_ids = accepted["raw_id"].to_numpy(dtype=np.int64) if len(accepted) else np.array([], dtype=np.int64)
        diagnostics["saved_accepted_points"] = int(len(saved_ids))
        diagnostics["rebuilt_matches_saved_accepted"] = bool(
            len(saved_ids) == len(rebuilt_ids) and np.array_equal(saved_ids, rebuilt_ids)
        )
        if not diagnostics["rebuilt_matches_saved_accepted"]:
            raise RuntimeError(
                "rebuilt structural sequence does not match the saved accepted "
                "flags in raw_pivots.parquet; refusing to construct labels"
            )

    return legs, accepted, diagnostics


def _describe_series(values: pd.Series) -> dict[str, float | int | None]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": int(numeric.size),
        "mean": float(numeric.mean()),
        "median": float(numeric.median()),
        "min": float(numeric.min()),
        "p90": float(numeric.quantile(0.90)),
        "p95": float(numeric.quantile(0.95)),
        "p99": float(numeric.quantile(0.99)),
        "max": float(numeric.max()),
    }


def build_structural_labels(
    frame: pd.DataFrame,
    raw_pivots: pd.DataFrame,
    config: StructuralLabelConfig | None = None,
) -> StructuralLabelResult:
    """Build per-candle structural-leg labels and the supporting leg table."""

    cfg = config or StructuralLabelConfig()
    _validate_ohlcv(frame)
    n = len(frame)
    legs, accepted, diagnostics = reconstruct_structural_legs(
        raw_pivots, n, cfg
    )
    labels = _assign_legs_to_candles(
        frame, legs, expected_bar_minutes=cfg.expected_bar_minutes
    )

    label_counts = {
        name: int((labels["label"] == name).sum()) for name in STRUCTURAL_CLASSES
    }
    exclusion_counts = {
        str(reason): int(count)
        for reason, count in labels["label_exclusion_reason"]
        .value_counts(dropna=False)
        .items()
        if str(reason) != ""
    }
    diagnostics = dict(diagnostics)
    diagnostics["labelled_rows"] = int(
        labels["label"].isin(STRUCTURAL_CLASSES).sum()
    )
    diagnostics["unlabelled_rows"] = int(
        (~labels["label"].isin(STRUCTURAL_CLASSES)).sum()
    )
    diagnostics["row_class_counts"] = label_counts
    diagnostics["row_class_fractions"] = {
        name: (count / n if n else 0.0)
        for name, count in label_counts.items()
    }
    diagnostics["exclusion_counts"] = exclusion_counts
    diagnostics["row_outcome_counts"] = {
        str(name): int(count)
        for name, count in labels.loc[
            labels["label"].isin(STRUCTURAL_CLASSES), "leg_outcome"
        ]
        .value_counts(dropna=False)
        .items()
    }
    diagnostics["gap_rows"] = int(labels["gap_before_flag"].sum())
    diagnostics["legs_with_gap"] = int(
        labels.loc[labels["leg_id"] >= 0]
        .groupby("leg_id", sort=False)["leg_has_gap"]
        .first()
        .sum()
    )

    # A four-class label must never be assigned to a leg without an expected
    # destination, and the impossible fifth state must never appear.
    observed = set(labels["label"].astype(str).unique()) - {""}
    if not observed.issubset(set(STRUCTURAL_CLASSES)):
        raise RuntimeError(
            "structural label builder produced a non-four-class value: "
            + ", ".join(sorted(observed))
        )
    unresolved_label = labels.loc[
        (labels["label"].isin(STRUCTURAL_CLASSES))
        & (labels["leg_outcome"] == LEG_UNRESOLVED)
    ]
    if not cfg.include_unresolved_final_leg and len(unresolved_label):
        mask = (labels["label"].isin(STRUCTURAL_CLASSES)) & (
            labels["leg_outcome"] == LEG_UNRESOLVED
        )
        labels.loc[mask, "label"] = ""
        labels.loc[mask, "label_exclusion_reason"] = "unresolved_final_leg"
        labels.loc[mask, "label_end_index"] = -1
        labels.loc[mask, "label_bars"] = -1

    return StructuralLabelResult(
        labels=labels, legs=legs, diagnostics=diagnostics
    )


def build_causal_state(
    frame: pd.DataFrame,
    raw_pivots: pd.DataFrame,
    config: StructuralLabelConfig | None = None,
) -> CausalStateResult:
    """Build only confirmation-timestamped structural state features.

    A pivot at ``pivot_index`` with ``confirm_index = pivot_index + right`` is
    unknown before the close of ``confirm_index``.  Every feature below is
    either recorded on the confirmation bar and forward-filled, or derived from
    OHLCV/ATR at or before the current candle.
    """

    cfg = config or StructuralLabelConfig()
    _validate_ohlcv(frame)
    _validate_raw_pivots(raw_pivots, len(frame))
    n = len(frame)
    index = np.arange(n, dtype=np.int64)

    work = raw_pivots.loc[
        :, ["raw_id", "pivot_type", "pivot_index", "pivot_price", "confirm_index", "dual_pivot"]
    ].copy()
    work = work.loc[~work["dual_pivot"].astype(bool)]
    work = work.sort_values(["confirm_index", "raw_id"], kind="stable")
    work["confirm_index"] = pd.to_numeric(
        work["confirm_index"], errors="raise"
    ).astype(np.int64)
    work["pivot_index"] = pd.to_numeric(
        work["pivot_index"], errors="raise"
    ).astype(np.int64)
    work["pivot_price"] = pd.to_numeric(
        work["pivot_price"], errors="raise"
    ).astype(np.float64)

    def blank() -> np.ndarray:
        return np.full(n, np.nan, dtype=np.float64)

    last_high_price = blank()
    last_low_price = blank()
    last_high_class = blank()
    last_low_class = blank()
    last_high_confirm = blank()
    last_low_confirm = blank()
    last_pivot_type = blank()
    last_pivot_class = blank()
    last_pivot_price = blank()
    last_pivot_confirm = blank()
    last_pivot_index = blank()
    prev_pivot_type = blank()
    prev_pivot_class = blank()
    expected_code = blank()
    high_count = blank()
    low_count = blank()
    pivot_count = blank()
    run_length = blank()
    run_is_high = blank()
    run_extreme_price = blank()
    run_prev_extreme_price = blank()
    pivot_interval = blank()
    past_median_interval = blank()

    previous_high: float | None = None
    previous_low: float | None = None
    previous_high_class = ""
    previous_low_class = ""
    previous_high_confirm: int | None = None
    previous_low_confirm: int | None = None
    previous_type = ""
    previous_class = ""
    previous_price = np.nan
    previous_confirm: int | None = None
    previous_index: int | None = None
    previous_previous_type = ""
    previous_previous_class = ""
    high_total = 0
    low_total = 0
    pivot_total = 0
    current_run_type = ""
    current_run_length = 0
    current_run_extreme = np.nan
    current_run_prev_extreme = np.nan

    tolerance = float(cfg.equality_tolerance)

    def classify_high(price: float, previous: float | None) -> str:
        if previous is None or not np.isfinite(previous):
            return ""
        if price > previous + tolerance:
            return CLASS_HH
        if price < previous - tolerance:
            return CLASS_LH
        return CLASS_EQH

    def classify_low(price: float, previous: float | None) -> str:
        if previous is None or not np.isfinite(previous):
            return ""
        if price > previous + tolerance:
            return CLASS_HL
        if price < previous - tolerance:
            return CLASS_LL
        return CLASS_EQL

    for row in work.itertuples(index=False):
        confirm = int(row.confirm_index)
        pivot_type = str(row.pivot_type)
        price = float(row.pivot_price)

        if pivot_type == PIVOT_HIGH:
            new_class = classify_high(price, previous_high)
            run_previous_extreme = previous_high
            previous_high = price
            previous_high_class = new_class
            previous_high_confirm = confirm
            high_total += 1
        else:
            new_class = classify_low(price, previous_low)
            run_previous_extreme = previous_low
            previous_low = price
            previous_low_class = new_class
            previous_low_confirm = confirm
            low_total += 1

        if previous_confirm is not None:
            interval = float(confirm - previous_confirm)
            pivot_interval[confirm] = interval
        else:
            pivot_interval[confirm] = np.nan

        if current_run_type == pivot_type:
            current_run_length += 1
            if pivot_type == PIVOT_HIGH:
                current_run_extreme = max(current_run_extreme, price)
            else:
                current_run_extreme = min(current_run_extreme, price)
        else:
            current_run_type = pivot_type
            current_run_length = 1
            current_run_extreme = price
            current_run_prev_extreme = run_previous_extreme

        previous_previous_type = previous_type
        previous_previous_class = previous_class
        previous_type = pivot_type
        previous_class = new_class
        previous_price = price
        previous_confirm = confirm
        previous_index = int(row.pivot_index)
        pivot_total += 1

        last_high_price[confirm] = (
            previous_high if previous_high is not None else np.nan
        )
        last_low_price[confirm] = (
            previous_low if previous_low is not None else np.nan
        )
        last_high_class[confirm] = _CLASS_CODE.get(previous_high_class, np.nan)
        last_low_class[confirm] = _CLASS_CODE.get(previous_low_class, np.nan)
        last_high_confirm[confirm] = (
            float(previous_high_confirm) if previous_high_confirm is not None else np.nan
        )
        last_low_confirm[confirm] = (
            float(previous_low_confirm) if previous_low_confirm is not None else np.nan
        )
        last_pivot_type[confirm] = 1.0 if pivot_type == PIVOT_HIGH else -1.0
        last_pivot_class[confirm] = _CLASS_CODE.get(new_class, np.nan)
        last_pivot_price[confirm] = price
        last_pivot_confirm[confirm] = float(confirm)
        last_pivot_index[confirm] = float(previous_index)
        prev_pivot_type[confirm] = (
            1.0
            if previous_previous_type == PIVOT_HIGH
            else -1.0
            if previous_previous_type == PIVOT_LOW
            else np.nan
        )
        prev_pivot_class[confirm] = _CLASS_CODE.get(
            previous_previous_class, np.nan
        )
        expected_code[confirm] = _EXPECTED_CODE.get(new_class, np.nan)
        high_count[confirm] = float(high_total)
        low_count[confirm] = float(low_total)
        pivot_count[confirm] = float(pivot_total)
        run_length[confirm] = float(current_run_length)
        run_is_high[confirm] = 1.0 if current_run_type == PIVOT_HIGH else 0.0
        run_extreme_price[confirm] = float(current_run_extreme)
        run_prev_extreme_price[confirm] = (
            float(current_run_prev_extreme)
            if current_run_prev_extreme is not None
            and np.isfinite(current_run_prev_extreme)
            else np.nan
        )

    # Expanding median of the past pivot-confirmation interval, excluding the
    # current interval.  Computed after the loop to avoid an O(n^2) running
    # median.  The shift is by one row, not one event: non-event rows carry the
    # same expanding value, so at an event row the shifted value is exactly the
    # median through the previous event.
    interval_series = pd.Series(pivot_interval, index=frame.index)
    expanding = interval_series.expanding(min_periods=1).median()
    past_median_interval = expanding.shift(1).to_numpy(dtype=np.float64)

    def forward(values: np.ndarray) -> np.ndarray:
        return pd.Series(values, index=frame.index).ffill().to_numpy(dtype=np.float64)

    columns = {
        "causal_last_pivot_type_code": forward(last_pivot_type),
        "causal_last_pivot_class_code": forward(last_pivot_class),
        "causal_last_high_class_code": forward(last_high_class),
        "causal_last_low_class_code": forward(last_low_class),
        "causal_prev_pivot_type_code": forward(prev_pivot_type),
        "causal_prev_pivot_class_code": forward(prev_pivot_class),
        "causal_expected_code": forward(expected_code),
        "causal_high_count": forward(high_count),
        "causal_low_count": forward(low_count),
        "causal_pivot_count": forward(pivot_count),
        "causal_run_length": forward(run_length),
        "causal_run_is_high": forward(run_is_high),
        "causal_last_pivot_confirm_index": forward(last_pivot_confirm),
        "causal_last_high_confirm_index": forward(last_high_confirm),
        "causal_last_low_confirm_index": forward(last_low_confirm),
        "causal_last_pivot_price": forward(last_pivot_price),
        "causal_last_high_price": forward(last_high_price),
        "causal_last_low_price": forward(last_low_price),
        "causal_run_extreme_price": forward(run_extreme_price),
        "causal_run_prev_extreme_price": forward(run_prev_extreme_price),
        "causal_past_median_pivot_interval": forward(past_median_interval),
    }

    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=np.float64)
    high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=np.float64)
    low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=np.float64)
    atr_column = "atr_14"
    if atr_column in frame.columns:
        atr = pd.to_numeric(frame[atr_column], errors="coerce").to_numpy(
            dtype=np.float64
        )
    else:
        atr = np.full(n, np.nan, dtype=np.float64)

    last_pivot_confirm = columns["causal_last_pivot_confirm_index"]
    last_pivot_price = columns["causal_last_pivot_price"]
    last_pivot_type_code = columns["causal_last_pivot_type_code"]
    last_high_price = columns["causal_last_high_price"]
    last_low_price = columns["causal_last_low_price"]

    with np.errstate(invalid="ignore"):
        active = np.isfinite(last_pivot_confirm)
        leg_age = np.where(active, index - last_pivot_confirm, np.nan)
        bars_since_high = np.where(
            np.isfinite(columns["causal_last_high_confirm_index"]),
            index - columns["causal_last_high_confirm_index"],
            np.nan,
        )
        bars_since_low = np.where(
            np.isfinite(columns["causal_last_low_confirm_index"]),
            index - columns["causal_last_low_confirm_index"],
            np.nan,
        )
        expected_sign = np.where(active, -last_pivot_type_code, np.nan)

        def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
            out = np.full_like(
                np.asarray(numerator, dtype=np.float64), np.nan, dtype=np.float64
            )
            mask = (
                np.isfinite(numerator)
                & np.isfinite(denominator)
                & (denominator != 0)
            )
            np.divide(numerator, denominator, out=out, where=mask)
            return out

        progress_atr = safe_divide(
            expected_sign * (close - last_pivot_price), atr
        )
        dist_high_atr = safe_divide(last_high_price - close, atr)
        dist_low_atr = safe_divide(close - last_low_price, atr)
        run_vs_prev = np.where(
            columns["causal_run_is_high"] == 1.0,
            columns["causal_run_extreme_price"]
            - columns["causal_run_prev_extreme_price"],
            columns["causal_run_prev_extreme_price"]
            - columns["causal_run_extreme_price"],
        )
        run_vs_prev_atr = safe_divide(run_vs_prev, atr)
        leg_age_vs_past = safe_divide(
            leg_age, columns["causal_past_median_pivot_interval"]
        )
        last_pivot_extension_atr = safe_divide(
            close - last_pivot_price, atr
        )

    segment = pd.Series(last_pivot_confirm, index=frame.index).ffill()
    high_series = pd.Series(high, index=frame.index)
    low_series = pd.Series(low, index=frame.index)
    group = segment.fillna(-1.0)
    segment_high = high_series.groupby(group, sort=False).cummax().to_numpy()
    segment_low = low_series.groupby(group, sort=False).cummin().to_numpy()

    with np.errstate(invalid="ignore"):
        excursion_up = safe_divide(segment_high - last_pivot_price, atr)
        excursion_down = safe_divide(last_pivot_price - segment_low, atr)
        # Progress in the expected direction vs retracement against it.
        expected_excursion = np.where(
            expected_sign > 0, excursion_up, excursion_down
        )
        against_excursion = np.where(
            expected_sign > 0, excursion_down, excursion_up
        )
        total_excursion = expected_excursion + against_excursion
        progress_fraction = safe_divide(expected_excursion, total_excursion)

    columns.update(
        {
            "causal_leg_age": leg_age,
            "causal_bars_since_last_high": bars_since_high,
            "causal_bars_since_last_low": bars_since_low,
            "causal_leg_direction": expected_sign,
            "causal_progress_atr": progress_atr,
            "causal_last_pivot_extension_atr": last_pivot_extension_atr,
            "causal_dist_high_atr": dist_high_atr,
            "causal_dist_low_atr": dist_low_atr,
            "causal_run_extreme_vs_prev_atr": run_vs_prev_atr,
            "causal_leg_age_vs_past_interval": leg_age_vs_past,
            "causal_excursion_up_atr": excursion_up,
            "causal_excursion_down_atr": excursion_down,
            "causal_progress_fraction": progress_fraction,
            "causal_structure_available": active.astype(np.float64),
            "causal_same_type_as_prev": np.where(
                active
                & np.isfinite(columns["causal_prev_pivot_type_code"])
                & (
                    columns["causal_last_pivot_type_code"]
                    == columns["causal_prev_pivot_type_code"]
                ),
                1.0,
                0.0,
            ),
        }
    )

    # Momentum alignment requires the price features; it is added by the
    # feature assembler, not here.  The causal state ends at structural context.
    features = pd.DataFrame(columns, index=frame.index)
    diagnostics = {
        "rows": int(n),
        "non_dual_pivots_used": int(len(work)),
        "dual_pivots_ignored": int(raw_pivots["dual_pivot"].astype(bool).sum()),
        "first_confirmation_index": (
            int(work["confirm_index"].min()) if len(work) else None
        ),
        "last_confirmation_index": (
            int(work["confirm_index"].max()) if len(work) else None
        ),
        "rows_with_structure": int(np.isfinite(last_pivot_confirm).sum()),
        "feature_count": int(features.shape[1]),
    }
    if not set(features.columns).isdisjoint(
        {"label", "leg_id", "leg_outcome", "leg_actual_destination"}
    ):
        raise RuntimeError("causal state contains a label/audit column")
    return CausalStateResult(features=features, diagnostics=diagnostics)
