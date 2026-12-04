"""Run the pivot detector, structural filter and per-candle publication."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .classification import (
    StructuralDecision,
    StructuralSequencer,
    build_structure,
    build_structural_series,
)
from .config import PivotConfig
from .detector import PivotStreamDetector, detect_raw_pivots


@dataclass(frozen=True)
class PivotProcessingResult:
    raw: pd.DataFrame
    structural: pd.DataFrame
    series: pd.DataFrame
    config: PivotConfig


def process_candles(
    candles: pd.DataFrame,
    config: PivotConfig | None = None,
    gaps: pd.DataFrame | None = None,
) -> PivotProcessingResult:
    """Run the full batch pipeline on one candle frame.

    ``gaps`` is optional validation data used only to annotate timestamp gaps.
    Nothing is filled, removed or resampled.
    """

    cfg = config or PivotConfig()
    raw_core = detect_raw_pivots(candles, cfg)
    raw, structural = build_structure(raw_core, cfg)
    series = build_structural_series(candles, raw, structural, cfg, gaps)
    return PivotProcessingResult(
        raw=raw,
        structural=structural,
        series=series,
        config=cfg,
    )


class PivotIncrementalProcessor:
    """Causal detector plus structural sequencer for streaming candles.

    The raw detector emits a pivot only after ``right`` completed candles.  The
    structural sequencer then resolves each run of same-type pivots when the next
    opposite pivot confirms.  Both stages are deterministic and can be replayed
    from the start of the dataset to reproduce the batch result exactly.
    """

    def __init__(self, config: PivotConfig | None = None) -> None:
        self.config = config or PivotConfig()
        self.detector = PivotStreamDetector(self.config)
        self.sequencer = StructuralSequencer(self.config)
        self.raw_emitted: list[dict[str, object]] = []
        self.decisions: list[StructuralDecision] = []
        self._finished = False

    @property
    def bars_seen(self) -> int:
        return self.detector.bars_seen

    @property
    def raw_count(self) -> int:
        return len(self.raw_emitted)

    @property
    def structural_points(self):
        return [
            decision.selected
            for decision in self.decisions
            if decision.selected is not None
        ]

    def add_bar(
        self,
        timestamp,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float = 0.0,
    ) -> dict[str, object]:
        if self._finished:
            raise RuntimeError("cannot add a bar after finish()")
        raw_records = self.detector.add_bar(
            timestamp, open, high, low, close, volume
        )
        new_decisions: list[StructuralDecision] = []
        for record in raw_records:
            self.raw_emitted.append(record)
            new_decisions.extend(self.sequencer.add(record))
        self.decisions.extend(new_decisions)
        return {"raw": raw_records, "decisions": new_decisions}

    def add_frame(self, frame: pd.DataFrame) -> dict[str, object]:
        raw_records: list[dict[str, object]] = []
        new_decisions: list[StructuralDecision] = []
        has_volume = "volume" in frame.columns
        for row in frame.itertuples(index=False):
            result = self.add_bar(
                row.timestamp,
                row.open,
                row.high,
                row.low,
                row.close,
                float(row.volume) if has_volume else 0.0,
            )
            raw_records.extend(result["raw"])
            new_decisions.extend(result["decisions"])
        return {"raw": raw_records, "decisions": new_decisions}

    def finish(self) -> list[StructuralDecision]:
        if self._finished:
            return []
        self._finished = True
        decisions = self.sequencer.finish()
        self.decisions.extend(decisions)
        return decisions
