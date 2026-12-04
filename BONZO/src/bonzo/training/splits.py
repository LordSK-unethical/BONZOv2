"""Chronological splits with purging and embargo.

Random splitting is never used.  The eligible labelled observations are ordered
by time and divided into the earliest 70%, the next 15% and the final 15%.
Because a label at candle ``i`` looks ahead ``horizon`` candles, samples whose
label window would cross a split boundary are removed (purged).  A further
embargo gap separates the remaining blocks so serial dependence cannot leak
across boundaries.

The raw 70/15/15 boundaries are still reported; the actual fitted sample counts
are smaller by the explicit purge/embargo amounts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .config import SplitConfig

TRAIN = "train"
VALIDATION = "validation"
TEST = "test"
PURGED = "purged"
UNLABELED = "unlabeled"


@dataclass(frozen=True)
class SplitResult:
    split: pd.Series
    boundaries: Mapping[str, object]
    statistics: Mapping[str, object]

    def indices(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.split.to_numpy() == name)


def _split_statistics(
    split: np.ndarray,
    eligible_positions: np.ndarray,
    label_end_index: np.ndarray,
    boundaries: Mapping[str, object],
) -> dict[str, object]:
    counts = {
        name: int(np.count_nonzero(split == name))
        for name in (TRAIN, VALIDATION, TEST, PURGED, UNLABELED)
    }
    total_eligible = int(eligible_positions.size)
    stats: dict[str, object] = {
        "counts": counts,
        "eligible": total_eligible,
        "fractions_of_eligible": {
            name: (counts[name] / total_eligible if total_eligible else 0.0)
            for name in (TRAIN, VALIDATION, TEST, PURGED)
        },
        "boundaries": dict(boundaries),
    }
    for name in (TRAIN, VALIDATION, TEST):
        positions = eligible_positions[split[eligible_positions] == name]
        if positions.size:
            ends = label_end_index[positions]
            stats[f"{name}_range"] = {
                "first_row_index": int(positions[0]),
                "last_row_index": int(positions[-1]),
                "first_label_end_index": int(np.min(ends)),
                "last_label_end_index": int(np.max(ends)),
            }
    return stats


def assign_chronological_splits(
    frame: pd.DataFrame,
    config: SplitConfig | None = None,
    *,
    label_horizon: int,
) -> SplitResult:
    """Assign ``train``/``validation``/``test``/``purged`` to every row.

    ``frame`` must contain a nullable ``label`` column.  Rows with no label stay
    ``unlabeled`` and are never used in any split.
    """

    cfg = config or SplitConfig()
    if "label" not in frame.columns:
        raise ValueError("frame must contain a 'label' column")
    if int(label_horizon) < 1:
        raise ValueError("label_horizon must be >= 1")

    n = len(frame)
    labels = frame["label"].to_numpy()
    eligible_positions = np.flatnonzero(pd.notna(labels))
    total = int(eligible_positions.size)
    if total < 3:
        raise ValueError("at least three eligible labelled samples are required")

    raw_train = int(np.floor(total * float(cfg.train_fraction)))
    raw_validation = int(np.floor(total * float(cfg.validation_fraction)))
    raw_train = max(1, min(raw_train, total - 2))
    raw_validation = max(1, min(raw_validation, total - raw_train - 1))
    raw_test = total - raw_train - raw_validation

    purge = (
        int(cfg.purge_bars)
        if cfg.purge_bars is not None
        else int(label_horizon) + int(cfg.embargo_bars)
    )
    embargo = int(cfg.embargo_bars)

    train_end = max(0, raw_train - purge)
    validation_start = min(total, raw_train + embargo)
    validation_end = max(validation_start, raw_train + raw_validation - purge)
    test_start = min(total, raw_train + raw_validation + embargo)

    if train_end < 1:
        raise ValueError(
            "training split is empty after purging; increase the dataset or reduce purge_bars"
        )
    if validation_end - validation_start < 1:
        raise ValueError(
            "validation split is empty after purging; increase the dataset or reduce purge_bars"
        )
    if total - test_start < 1:
        raise ValueError(
            "test split is empty after embargo; increase the dataset or reduce embargo_bars"
        )

    split = np.full(n, UNLABELED, dtype=object)
    positions = np.arange(total)
    assignment = np.full(total, PURGED, dtype=object)
    assignment[positions < train_end] = TRAIN
    assignment[
        (positions >= validation_start) & (positions < validation_end)
    ] = VALIDATION
    assignment[positions >= test_start] = TEST
    split[eligible_positions] = assignment

    if "label_end_index" in frame.columns:
        ends = pd.to_numeric(
            frame["label_end_index"], errors="coerce"
        ).fillna(0).to_numpy(dtype=np.int64)
    else:
        ends = np.arange(n, dtype=np.int64) + int(label_horizon)

    boundaries: dict[str, object] = {
        "total_eligible": total,
        "raw_train": raw_train,
        "raw_validation": raw_validation,
        "raw_test": raw_test,
        "purge_bars": purge,
        "embargo_bars": embargo,
        "train_end_eligible": train_end,
        "validation_start_eligible": validation_start,
        "validation_end_eligible": validation_end,
        "test_start_eligible": test_start,
        "train_first_row_index": (
            int(eligible_positions[0]) if train_end else None
        ),
        "train_last_row_index": (
            int(eligible_positions[train_end - 1]) if train_end else None
        ),
        "validation_first_row_index": (
            int(eligible_positions[validation_start])
            if validation_start < total
            else None
        ),
        "validation_last_row_index": (
            int(eligible_positions[validation_end - 1])
            if validation_end > validation_start
            else None
        ),
        "test_first_row_index": (
            int(eligible_positions[test_start]) if test_start < total else None
        ),
        "test_last_row_index": int(eligible_positions[-1]),
        "train_label_end_max": (
            int(ends[eligible_positions[:train_end]].max()) if train_end else None
        ),
        "validation_label_end_max": (
            int(ends[eligible_positions[validation_start:validation_end]].max())
            if validation_end > validation_start
            else None
        ),
    }

    # Hard causality assertions: no earlier split's label window may reach into
    # the next split's first observation.
    train_positions = eligible_positions[:train_end]
    validation_positions = eligible_positions[validation_start:validation_end]
    test_positions = eligible_positions[test_start:]
    if train_positions.size and validation_positions.size:
        if int(ends[train_positions].max()) >= int(validation_positions[0]):
            raise AssertionError("train label windows overlap the validation split")
    if validation_positions.size and test_positions.size:
        if int(ends[validation_positions].max()) >= int(test_positions[0]):
            raise AssertionError("validation label windows overlap the test split")

    statistics = _split_statistics(split, eligible_positions, ends, boundaries)
    return SplitResult(
        split=pd.Series(split, index=frame.index, name="split"),
        boundaries=boundaries,
        statistics=statistics,
    )


def split_frames(
    frame: pd.DataFrame, result: SplitResult
) -> dict[str, pd.DataFrame]:
    """Return the train/validation/test frames without copying the source."""

    frames: dict[str, pd.DataFrame] = {}
    for name in (TRAIN, VALIDATION, TEST):
        frames[name] = frame.loc[result.split.to_numpy() == name]
    return frames
