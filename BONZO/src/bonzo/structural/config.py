"""Configuration for the BONZO structural-leg prediction experiment.

The structural-leg objective is deliberately separate from the legacy binary
``BUY``/``SELL`` objective.  Nothing in this module retrains, replaces or
modifies the binary baseline; it only describes the new four-class experiment.

Target classes (the expected destination of the currently active structural
leg)::

    HL_TO_HH    a confirmed higher low (HL) expects a higher high (HH)
    HH_TO_HL    a confirmed higher high (HH) expects a higher low (HL)
    LH_TO_LL    a confirmed lower high (LH) expects a lower low (LL)
    LL_TO_LH    a confirmed lower low (LL) expects a lower high (LH)

The label is the *expected* destination implied by the leg origin.  Whether the
destination eventually formed is audit metadata, never a fifth class.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

from bonzo.training.config import FeatureConfig, RandomForestParams, SplitConfig

STRUCTURAL_CLASSES: tuple[str, ...] = (
    "HL_TO_HH",
    "HH_TO_HL",
    "LH_TO_LL",
    "LL_TO_LH",
)

#: Origin structural class -> expected destination structural class.
EXPECTED_DESTINATION: dict[str, str] = {
    "HL": "HH",
    "HH": "HL",
    "LH": "LL",
    "LL": "LH",
}

#: Origin structural class -> four-class model label.
LABEL_BY_ORIGIN: dict[str, str] = {
    "HL": "HL_TO_HH",
    "HH": "HH_TO_HL",
    "LH": "LH_TO_LL",
    "LL": "LL_TO_LH",
}

#: Four-class label -> origin class.
ORIGIN_BY_LABEL: dict[str, str] = {
    label: origin for origin, label in LABEL_BY_ORIGIN.items()
}

LEG_COMPLETED = "COMPLETED"
LEG_INVALIDATED = "INVALIDATED"
LEG_UNRESOLVED = "UNRESOLVED"


def _construct(cls, data: Mapping[str, Any] | None):
    if data is None:
        return cls()
    if isinstance(data, cls):
        return data
    allowed = {item.name for item in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(
            f"unknown {cls.__name__} field(s): {', '.join(sorted(unknown))}"
        )
    return cls(**dict(data))


@dataclass(frozen=True)
class StructuralLabelConfig:
    """Pivot and label-construction parameters.

    The pivot configuration must match the raw pivot artefact.  The structural
    label generator never re-runs the detector on the full dataset; it rebuilds
    the alternating sequence from the stored raw pivots so the experiment is
    exactly reproducible.
    """

    pivot_left: int = 2
    pivot_right: int = 2
    equality_tolerance: float = 0.0
    include_unresolved_final_leg: bool = True
    expected_bar_minutes: float = 5.0

    def __post_init__(self) -> None:
        if int(self.pivot_left) != self.pivot_left or self.pivot_left < 1:
            raise ValueError("pivot_left must be an integer >= 1")
        if int(self.pivot_right) != self.pivot_right or self.pivot_right < 1:
            raise ValueError("pivot_right must be an integer >= 1")
        if float(self.equality_tolerance) < 0:
            raise ValueError("equality_tolerance must be >= 0")
        if float(self.expected_bar_minutes) <= 0:
            raise ValueError("expected_bar_minutes must be > 0")

    def pivot_config(self):
        from bonzo.pivot_structure.config import PivotConfig

        return PivotConfig(
            left=int(self.pivot_left),
            right=int(self.pivot_right),
            equality_tolerance=float(self.equality_tolerance),
            strict=True,
        )


@dataclass(frozen=True)
class StructuralModelConfig:
    """Random Forest parameters for the four-class experiment."""

    random_state: int = 42
    random_forest: RandomForestParams = field(default_factory=RandomForestParams)
    calibration_bins: int = 10
    permutation_sample_size: int = 0
    permutation_repeats: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "random_forest",
            _construct(RandomForestParams, self.random_forest),
        )
        if int(self.calibration_bins) != self.calibration_bins:
            raise ValueError("calibration_bins must be an integer")
        if self.calibration_bins < 2:
            raise ValueError("calibration_bins must be >= 2")
        if int(self.permutation_sample_size) < 0:
            raise ValueError("permutation_sample_size must be >= 0")
        if int(self.permutation_repeats) < 1:
            raise ValueError("permutation_repeats must be >= 1")


@dataclass(frozen=True)
class StructuralConfig:
    """Top-level configuration for one structural-leg experiment."""

    experiment_name: str = "bonzo_structural_leg_prediction"
    random_state: int = 42
    labels: StructuralLabelConfig = field(default_factory=StructuralLabelConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: StructuralModelConfig = field(default_factory=StructuralModelConfig)

    def __post_init__(self) -> None:
        if not self.experiment_name.strip():
            raise ValueError("experiment_name must not be empty")
        if int(self.random_state) != self.random_state:
            raise ValueError("random_state must be an integer")
        object.__setattr__(
            self, "labels", _construct(StructuralLabelConfig, self.labels)
        )
        object.__setattr__(
            self, "features", _construct(FeatureConfig, self.features)
        )
        object.__setattr__(self, "split", _construct(SplitConfig, self.split))
        object.__setattr__(
            self, "model", _construct(StructuralModelConfig, self.model)
        )
        object.__setattr__(
            self,
            "model",
            StructuralModelConfig(
                random_state=int(self.random_state),
                random_forest=self.model.random_forest,
                calibration_bins=self.model.calibration_bins,
                permutation_sample_size=self.model.permutation_sample_size,
                permutation_repeats=self.model.permutation_repeats,
            ),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "StructuralConfig":
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        payload = dict(data)
        allowed = {item.name for item in fields(cls)}
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(
                "unknown StructuralConfig field(s): "
                + ", ".join(sorted(unknown))
            )
        return cls(
            experiment_name=str(
                payload.get("experiment_name", "bonzo_structural_leg_prediction")
            ),
            random_state=int(payload.get("random_state", 42)),
            labels=_construct(StructuralLabelConfig, payload.get("labels")),
            features=_construct(FeatureConfig, payload.get("features")),
            split=_construct(SplitConfig, payload.get("split")),
            model=_construct(StructuralModelConfig, payload.get("model")),
        )

    @classmethod
    def load(cls, path: str | Path) -> "StructuralConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        return target


def class_mapping() -> dict[str, Any]:
    """Return the serialisable four-class label mapping."""

    return {
        "classes": list(STRUCTURAL_CLASSES),
        "label_by_origin": dict(LABEL_BY_ORIGIN),
        "origin_by_label": dict(ORIGIN_BY_LABEL),
        "expected_destination": dict(EXPECTED_DESTINATION),
        "outcomes": [LEG_COMPLETED, LEG_INVALIDATED, LEG_UNRESOLVED],
        "note": (
            "The four classes are the expected destination implied by the leg "
            "origin. Leg completion/invalidation is audit metadata, not a class."
        ),
    }
