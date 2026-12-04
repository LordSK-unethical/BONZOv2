"""Binary triple-barrier labelling.

Label semantics
---------------
For an observation at candle ``i`` the entry price is ``close[i]`` and the
barriers are::

    upper = close[i] + upper_multiplier * atr[i]
    lower = close[i] - lower_multiplier * atr[i]

Only candles ``i+1 .. i+horizon`` may be used, and only to construct the label.
The first barrier touched determines the class:

* upper first -> ``BUY``
* lower first -> ``SELL``
* both touched in the same OHLC candle -> ambiguous, excluded
* neither touched by the vertical barrier -> unresolved, excluded
* missing/irregular future candles -> excluded
* missing ATR at prediction time -> excluded

There is deliberately no neutral class.  Excluded observations have a null
label and an explicit reason, never a fabricated class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .config import LabelConfig
from .features import BUY, LABELS, SELL

STATUS_BUY = "BUY"
STATUS_SELL = "SELL"
STATUS_UNRESOLVED = "unresolved"
STATUS_AMBIGUOUS = "ambiguous_same_candle"
STATUS_GAP = "gap_in_horizon"
STATUS_MISSING_ATR = "missing_atr"
STATUS_INVALID_FUTURE = "invalid_future_ohlc"
STATUS_TRUNCATED = "horizon_truncated"

EXCLUSION_REASONS: tuple[str, ...] = (
    STATUS_UNRESOLVED,
    STATUS_AMBIGUOUS,
    STATUS_GAP,
    STATUS_MISSING_ATR,
    STATUS_INVALID_FUTURE,
    STATUS_TRUNCATED,
)


@dataclass(frozen=True)
class LabelResult:
    labels: pd.DataFrame
    statistics: Mapping[str, object]

    @property
    def target(self) -> pd.Series:
        return self.labels["label"]


def _prefix_sum(values: np.ndarray) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(values.astype(np.int64))))


def label_statistics(
    labels: pd.DataFrame, timestamps: pd.Series | None = None
) -> dict[str, object]:
    status = labels["label_status"].astype(str)
    total = int(len(status))
    resolved = labels["label"].notna()
    resolved_count = int(resolved.sum())
    counts = {name: int((status == name).sum()) for name in EXCLUSION_REASONS}
    counts[STATUS_BUY] = int((status == STATUS_BUY).sum())
    counts[STATUS_SELL] = int((status == STATUS_SELL).sum())
    class_counts = {
        name: int((labels["label"] == name).sum()) for name in LABELS
    }
    class_fractions = {
        name: (value / resolved_count if resolved_count else 0.0)
        for name, value in class_counts.items()
    }
    stats: dict[str, object] = {
        "rows": total,
        "resolved": resolved_count,
        "excluded": total - resolved_count,
        "resolved_fraction": resolved_count / total if total else 0.0,
        "status_counts": counts,
        "class_counts": class_counts,
        "class_fractions": class_fractions,
        "target_values": sorted(
            str(value) for value in labels["label"].dropna().unique()
        ),
    }
    if timestamps is not None and len(timestamps) == total:
        years = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)).year
        by_year: dict[str, dict[str, object]] = {}
        work = pd.DataFrame(
            {
                "year": years,
                "label": labels["label"].to_numpy(),
                "status": status.to_numpy(),
            }
        )
        for year, group in work.groupby("year", sort=True):
            group_resolved = int(group["label"].notna().sum())
            by_year[str(int(year))] = {
                "rows": int(len(group)),
                "resolved": group_resolved,
                "buy": int((group["label"] == BUY).sum()),
                "sell": int((group["label"] == SELL).sum()),
                "excluded": int(len(group) - group_resolved),
            }
        stats["by_year"] = by_year
    return stats


def build_labels(
    frame: pd.DataFrame, config: LabelConfig | None = None
) -> LabelResult:
    """Return per-candle binary labels and explicit exclusion reasons."""

    cfg = config or LabelConfig()
    required = {"timestamp", "high", "low", "close", cfg.atr_column}
    missing = sorted(name for name in required if name not in frame.columns)
    if missing:
        raise ValueError(
            "label frame is missing required column(s): " + ", ".join(missing)
        )
    n = len(frame)
    horizon = int(cfg.horizon)
    columns = (
        "label",
        "label_status",
        "label_end_index",
        "label_bars",
        "label_entry",
        "label_upper",
        "label_lower",
        "label_atr",
    )
    if n == 0:
        empty = pd.DataFrame(
            {name: pd.Series(dtype="object" if name == "label" else "float64") for name in columns}
        )
        return LabelResult(empty, label_statistics(empty))

    timestamps = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
    high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=np.float64)
    low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=np.float64)
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=np.float64)
    atr = pd.to_numeric(frame[cfg.atr_column], errors="coerce").to_numpy(
        dtype=np.float64
    )

    # First horizon step at which each barrier is touched.  ``horizon + 1``
    # means "not touched inside the horizon".
    not_touched = horizon + 1
    first_upper = np.full(n, not_touched, dtype=np.int64)
    first_lower = np.full(n, not_touched, dtype=np.int64)
    upper = close + float(cfg.upper_multiplier) * atr
    lower = close - float(cfg.lower_multiplier) * atr
    finite_barriers = np.isfinite(upper) & np.isfinite(lower)

    for step in range(1, horizon + 1):
        if step >= n:
            break
        future_high = high[step:]
        future_low = low[step:]
        target_upper = upper[: n - step]
        target_lower = lower[: n - step]
        candidate = first_upper[: n - step] == not_touched
        upper_hit = (future_high >= target_upper) & np.isfinite(future_high)
        lower_hit = (future_low <= target_lower) & np.isfinite(future_low)
        first_upper[: n - step][candidate & upper_hit] = step
        candidate_lower = first_lower[: n - step] == not_touched
        first_lower[: n - step][candidate_lower & lower_hit] = step

    earliest_upper = first_upper <= horizon
    earliest_lower = first_lower <= horizon
    buy = earliest_upper & (~earliest_lower | (first_upper < first_lower))
    sell = earliest_lower & (~earliest_upper | (first_lower < first_upper))
    ambiguous = earliest_upper & earliest_lower & (first_upper == first_lower)
    unresolved = (~earliest_upper) & (~earliest_lower)

    # A horizon is contiguous only if every step inside it is exactly the
    # expected bar duration.  Off-grid source steps are data gaps, not silently
    # treated as extra time.
    steps = np.diff(
        timestamps.to_numpy(dtype="datetime64[ms]").astype(np.int64)
    ) / 60_000.0
    expected = float(cfg.expected_bar_minutes)
    bad_step = (steps != expected) | ~np.isfinite(steps)
    bad_cum = _prefix_sum(bad_step)
    gap_in_horizon = np.zeros(n, dtype=bool)
    if cfg.require_contiguous and n > horizon:
        # Sample i uses steps i .. i+horizon-1.
        gap_in_horizon[: n - horizon] = (
            bad_cum[horizon : n] - bad_cum[: n - horizon]
        ) > 0

    future_invalid = ~(
        np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
    )
    invalid_cum = _prefix_sum(future_invalid)
    invalid_future = np.zeros(n, dtype=bool)
    if n > horizon:
        # Sample i uses candles i+1 .. i+horizon inclusive.
        invalid_future[: n - horizon] = (
            invalid_cum[horizon + 1 : n + 1] - invalid_cum[1 : n - horizon + 1]
        ) > 0

    truncated = np.arange(n) > (n - horizon - 1)
    missing_atr = ~(np.isfinite(atr) & (atr > float(cfg.min_atr)) & finite_barriers)

    status = np.full(n, STATUS_TRUNCATED, dtype=object)
    status[~truncated] = STATUS_UNRESOLVED
    status[~truncated & missing_atr] = STATUS_MISSING_ATR
    status[~truncated & ~missing_atr & gap_in_horizon] = STATUS_GAP
    status[~truncated & ~missing_atr & ~gap_in_horizon & invalid_future] = (
        STATUS_INVALID_FUTURE
    )
    status[
        ~truncated
        & ~missing_atr
        & ~gap_in_horizon
        & ~invalid_future
        & ambiguous
    ] = STATUS_AMBIGUOUS
    status[
        ~truncated
        & ~missing_atr
        & ~gap_in_horizon
        & ~invalid_future
        & ~ambiguous
        & buy
    ] = STATUS_BUY
    status[
        ~truncated
        & ~missing_atr
        & ~gap_in_horizon
        & ~invalid_future
        & ~ambiguous
        & sell
    ] = STATUS_SELL

    label = np.full(n, None, dtype=object)
    label[status == STATUS_BUY] = BUY
    label[status == STATUS_SELL] = SELL

    end_index = np.full(n, -1, dtype=np.int64)
    end_index[buy | sell] = (
        np.arange(n)[buy | sell] + np.minimum(first_upper, first_lower)[buy | sell]
    )
    end_index[unresolved & ~truncated] = np.minimum(
        np.arange(n)[unresolved & ~truncated] + horizon, n - 1
    )
    label_bars = np.full(n, -1, dtype=np.int64)
    label_bars[buy | sell] = np.minimum(first_upper, first_lower)[buy | sell]
    label_bars[unresolved & ~truncated] = horizon

    labels = pd.DataFrame(
        {
            "label": label,
            "label_status": status,
            "label_end_index": end_index,
            "label_bars": label_bars,
            "label_entry": close,
            "label_upper": upper,
            "label_lower": lower,
            "label_atr": atr,
        },
        index=frame.index,
    )
    if not set(labels["label"].dropna().unique()).issubset(set(LABELS)):
        raise RuntimeError("triple-barrier labels must contain only BUY and SELL")
    return LabelResult(labels, label_statistics(labels, frame["timestamp"]))
