"""Chronological purge/embargo splits for variable-length structural legs.

A structural-leg label at candle ``i`` is valid until the leg's eventual
destination confirms at ``label_end_index[i]``.  The purge therefore has to be
the longest label window in the sample (plus the configured embargo), not a
fixed triple-barrier horizon.  The split boundaries and sample counts are
otherwise identical in spirit to the binary training system: earliest 70%,
next 15%, final 15%, with all rows whose label window crosses a boundary
removed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bonzo.training.config import SplitConfig
from bonzo.training.splits import SplitResult, assign_chronological_splits

from .config import STRUCTURAL_CLASSES


@dataclass(frozen=True)
class StructuralSplitResult:
    split: pd.Series
    statistics: dict[str, object]
    purge_bars: int
    embargo_bars: int


def assign_structural_splits(
    labels: pd.DataFrame,
    config: SplitConfig | None = None,
) -> StructuralSplitResult:
    """Assign train/validation/test to a frame containing ``label``.

    ``labels`` must contain ``label`` (empty string for unlabelled rows) and
    ``label_end_index`` (``-1`` for unlabelled rows).  The frame is not
    modified.
    """

    cfg = config or SplitConfig()
    required = {"label", "label_end_index"}
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(
            "label frame is missing column(s): " + ", ".join(missing)
        )

    label_values = labels["label"].astype(object).astype(str)
    valid = label_values.isin(STRUCTURAL_CLASSES)
    if not valid.any():
        raise ValueError("no four-class structural labels are available")

    ends = pd.to_numeric(labels["label_end_index"], errors="coerce")
    if ends.loc[valid].isna().any():
        raise ValueError("labelled rows contain a missing label_end_index")
    if (ends.loc[valid] < np.arange(len(labels))[valid.to_numpy()]).any():
        raise ValueError("a labelled row has label_end_index before its own row")

    remaining = ends.to_numpy(dtype=np.float64) - np.arange(len(labels))
    max_span = int(np.nanmax(remaining[valid.to_numpy()]))
    if max_span < 1:
        raise ValueError("structural label windows are empty")

    work = pd.DataFrame(
        {
            "label": label_values.where(valid, np.nan),
            "label_end_index": ends.to_numpy(dtype=np.float64),
        },
        index=labels.index,
    )
    result: SplitResult = assign_chronological_splits(
        work, cfg, label_horizon=max_span
    )
    statistics = dict(result.statistics)
    statistics["structural_label_max_span_bars"] = int(max_span)
    statistics["structural_purge_is_label_span_plus_embargo"] = True
    return StructuralSplitResult(
        split=result.split,
        statistics=statistics,
        purge_bars=int(result.boundaries["purge_bars"]),
        embargo_bars=int(result.boundaries["embargo_bars"]),
    )


def split_integrity_report(
    labels: pd.DataFrame, splits: StructuralSplitResult
) -> dict[str, object]:
    """Verify that no split's label window touches the next split's rows."""

    split = splits.split.to_numpy()
    ends = pd.to_numeric(labels["label_end_index"], errors="coerce").to_numpy()
    positions = {
        name: np.flatnonzero(split == name)
        for name in ("train", "validation", "test")
    }
    report: dict[str, object] = {}
    for name in ("train", "validation", "test"):
        rows = positions[name]
        if rows.size:
            report[name] = {
                "rows": int(rows.size),
                "first_row": int(rows[0]),
                "last_row": int(rows[-1]),
                "max_label_end": int(np.nanmax(ends[rows])),
            }
    checks = {}
    if positions["train"].size and positions["validation"].size:
        checks["train_end_before_validation_start"] = bool(
            np.nanmax(ends[positions["train"]]) < positions["validation"][0]
        )
    if positions["validation"].size and positions["test"].size:
        checks["validation_end_before_test_start"] = bool(
            np.nanmax(ends[positions["validation"]]) < positions["test"][0]
        )
    checks["controlled_gap_bars"] = int(
        splits.purge_bars + splits.embargo_bars
    )
    report["checks"] = checks
    return report
