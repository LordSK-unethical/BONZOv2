"""Read-only loading for the structural-leg experiment.

The source OHLCV dataset is never modified.  The ATR artefact is aligned by
exact timestamp.  The raw pivot artefact is loaded separately because the
structural package reconstructs its own confirmation-timestamped state from it
instead of trusting the legacy published ``struct_*`` per-candle series.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bonzo.training.data import (
    ATR_COLUMNS,
    SOURCE_COLUMNS,
    _align_columns,
    _normalise_timestamp,
    source_fingerprint,
    validate_ohlcv_frame,
)


@dataclass(frozen=True)
class StructuralPaths:
    """Input and output paths for one structural-leg experiment."""

    source: Path
    atr: Path
    raw_pivots: Path
    output_dir: Path

    def __post_init__(self) -> None:
        for name in ("source", "atr", "raw_pivots"):
            path = Path(getattr(self, name))
            if not path.is_file():
                raise FileNotFoundError(f"{name} dataset not found: {path}")
            object.__setattr__(self, name, path)
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    @classmethod
    def from_training_paths(cls, paths, output_dir: str | Path) -> "StructuralPaths":
        pivot_dir = Path(paths.pivot).parent
        return cls(
            source=Path(paths.source),
            atr=Path(paths.atr),
            raw_pivots=pivot_dir / "raw_pivots.parquet",
            output_dir=Path(output_dir),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "source": str(self.source),
            "atr": str(self.atr),
            "raw_pivots": str(self.raw_pivots),
            "output_dir": str(self.output_dir),
        }

    def fingerprints(self) -> dict[str, object]:
        return {
            "source": source_fingerprint(self.source),
            "atr": source_fingerprint(self.atr),
            "raw_pivots": source_fingerprint(self.raw_pivots),
        }


def _normalise_string_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    for column in columns:
        if column in frame.columns:
            frame[column] = frame[column].astype(object).where(frame[column].notna(), "")
            frame[column] = frame[column].astype(str)


def load_structural_frame(
    paths: StructuralPaths,
    *,
    expected_bar_minutes: float = 5.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Return ``(market_frame, raw_pivots, dataset_statistics)``."""

    source = pd.read_parquet(
        paths.source, columns=list(SOURCE_COLUMNS), engine="pyarrow"
    )
    source["timestamp"] = _normalise_timestamp(source["timestamp"])
    validation = validate_ohlcv_frame(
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
    _normalise_string_columns(
        atr, ("atr_swing_type", "atr_swing_class", "atr_trend")
    )

    frame = source.copy()
    for column in atr.columns:
        if column != "timestamp":
            frame[column] = atr[column].to_numpy()

    raw = pd.read_parquet(paths.raw_pivots, engine="pyarrow")
    required = {
        "raw_id",
        "pivot_type",
        "pivot_index",
        "pivot_price",
        "pivot_time",
        "confirm_index",
        "confirm_time",
        "confirmation_delay_bars",
        "dual_pivot",
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(
            "raw pivot artefact is missing column(s): " + ", ".join(missing)
        )
    raw["pivot_time"] = _normalise_timestamp(raw["pivot_time"])
    raw["confirm_time"] = _normalise_timestamp(raw["confirm_time"])

    statistics: dict[str, object] = {
        "source": validation.to_dict(),
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "memory_mb": float(frame.memory_usage(deep=True).sum() / 1_048_576),
        "raw_pivots": int(len(raw)),
        "raw_dual_pivots": int(raw["dual_pivot"].astype(bool).sum()),
        "raw_accepted_pivots": int(raw["accepted"].astype(bool).sum())
        if "accepted" in raw.columns
        else None,
        "confirmation_delay_values": [
            int(value)
            for value in sorted(raw["confirmation_delay_bars"].unique().tolist())
        ],
        "confirm_minus_pivot_min": int(
            (raw["confirm_index"] - raw["pivot_index"]).min()
        ),
        "confirm_minus_pivot_max": int(
            (raw["confirm_index"] - raw["pivot_index"]).max()
        ),
        "atr_trend_counts": {
            str(key): int(value)
            for key, value in frame["atr_trend"].value_counts(dropna=False).items()
        },
    }
    return frame, raw, statistics


def prefix_for_cut(
    frame: pd.DataFrame, raw_pivots: pd.DataFrame, cut: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the candles and only the pivots knowable at ``cut``.

    A pivot is knowable when ``confirm_index < cut``.  Its ``pivot_index`` is
    also before ``cut`` by construction (confirmation is always to the right).
    """

    cut = int(cut)
    if cut < 1 or cut > len(frame):
        raise ValueError("cut must be within the frame")
    candles = frame.iloc[:cut]
    pivots = raw_pivots.loc[
        raw_pivots["confirm_index"].to_numpy(dtype=np.int64) < cut
    ].reset_index(drop=True)
    return candles, pivots
