"""Typed configuration for the BONZO binary Random Forest training system.

The configuration is intentionally explicit: every label, feature, split and
model parameter that affects an experiment can be serialised to JSON and
reloaded exactly.  No parameter is hidden in the training script.

The primary objective is binary directional classification:

* ``BUY``  - the upper triple barrier is reached before the lower barrier.
* ``SELL`` - the lower triple barrier is reached before the upper barrier.

There is no neutral class.  Samples whose outcome is unresolved or ambiguous
are excluded from supervised training and counted in the exclusion report.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Sequence


def _as_int_tuple(values: Sequence[int] | None, name: str) -> tuple[int, ...]:
    if values is None:
        return ()
    result = tuple(int(value) for value in values)
    if any(value < 1 for value in result):
        raise ValueError(f"{name} must contain positive integers")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def _construct(cls, data: Mapping[str, Any] | None):
    """Build a dataclass from a mapping, ignoring unknown keys explicitly."""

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
class LabelConfig:
    """Triple-barrier labelling parameters."""

    horizon: int = 24
    upper_multiplier: float = 1.0
    lower_multiplier: float = 1.0
    atr_column: str = "atr_14"
    expected_bar_minutes: float = 5.0
    require_contiguous: bool = True
    min_atr: float = 0.0

    def __post_init__(self) -> None:
        if int(self.horizon) != self.horizon or self.horizon < 1:
            raise ValueError("horizon must be an integer >= 1")
        if float(self.upper_multiplier) <= 0:
            raise ValueError("upper_multiplier must be > 0")
        if float(self.lower_multiplier) <= 0:
            raise ValueError("lower_multiplier must be > 0")
        if float(self.expected_bar_minutes) <= 0:
            raise ValueError("expected_bar_minutes must be > 0")
        if float(self.min_atr) < 0:
            raise ValueError("min_atr must be >= 0")
        if not self.atr_column:
            raise ValueError("atr_column must not be empty")


@dataclass(frozen=True)
class FeatureConfig:
    """Feature engineering windows and switches.

    All windows are counted in completed M5 candles.  A window ending at candle
    ``i`` includes candle ``i`` and is therefore available at that candle's
    close.
    """

    rolling_windows: tuple[int, ...] = (6, 24, 72)
    volatility_windows: tuple[int, ...] = (12, 48, 288)
    range_windows: tuple[int, ...] = (12, 48, 288)
    momentum_windows: tuple[int, ...] = (6, 24, 72)
    structure_windows: tuple[int, ...] = (24,)
    atr_column: str = "atr_14"
    include_atr_structure: bool = True
    include_session: bool = True
    include_streaks: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "rolling_windows", _as_int_tuple(self.rolling_windows, "rolling_windows")
        )
        object.__setattr__(
            self,
            "volatility_windows",
            _as_int_tuple(self.volatility_windows, "volatility_windows"),
        )
        object.__setattr__(
            self, "range_windows", _as_int_tuple(self.range_windows, "range_windows")
        )
        object.__setattr__(
            self,
            "momentum_windows",
            _as_int_tuple(self.momentum_windows, "momentum_windows"),
        )
        object.__setattr__(
            self,
            "structure_windows",
            _as_int_tuple(self.structure_windows, "structure_windows"),
        )
        if not self.atr_column:
            raise ValueError("atr_column must not be empty")


@dataclass(frozen=True)
class SplitConfig:
    """Chronological split and leakage guards."""

    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    embargo_bars: int = 24
    purge_bars: int | None = None

    def __post_init__(self) -> None:
        total = (
            float(self.train_fraction)
            + float(self.validation_fraction)
            + float(self.test_fraction)
        )
        if abs(total - 1.0) > 1e-9:
            raise ValueError("train/validation/test fractions must sum to 1.0")
        if min(self.train_fraction, self.validation_fraction, self.test_fraction) <= 0:
            raise ValueError("all split fractions must be > 0")
        if int(self.embargo_bars) != self.embargo_bars or self.embargo_bars < 0:
            raise ValueError("embargo_bars must be an integer >= 0")
        if self.purge_bars is not None and (
            int(self.purge_bars) != self.purge_bars or self.purge_bars < 0
        ):
            raise ValueError("purge_bars must be an integer >= 0 or null")


@dataclass(frozen=True)
class RandomForestParams:
    n_estimators: int = 300
    max_depth: int | None = 20
    min_samples_split: int = 100
    min_samples_leaf: int = 50
    max_features: str | float | None = "sqrt"
    bootstrap: bool = True
    max_samples: float | None = 0.7
    class_weight: str | None = "balanced_subsample"
    n_jobs: int = -1
    criterion: str = "gini"

    def __post_init__(self) -> None:
        if int(self.n_estimators) != self.n_estimators or self.n_estimators < 1:
            raise ValueError("n_estimators must be an integer >= 1")
        if self.max_depth is not None and (
            int(self.max_depth) != self.max_depth or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or null")
        if int(self.min_samples_split) != self.min_samples_split or (
            self.min_samples_split < 2
        ):
            raise ValueError("min_samples_split must be an integer >= 2")
        if int(self.min_samples_leaf) != self.min_samples_leaf or (
            self.min_samples_leaf < 1
        ):
            raise ValueError("min_samples_leaf must be an integer >= 1")
        if self.max_samples is not None and not (0 < float(self.max_samples) <= 1):
            raise ValueError("max_samples must be in (0, 1] or null")
        if not self.bootstrap and self.max_samples is not None:
            raise ValueError("max_samples requires bootstrap=True")
        if isinstance(self.max_features, str) and self.max_features not in {
            "sqrt",
            "log2",
        }:
            raise ValueError("max_features string must be 'sqrt' or 'log2'")
        if self.criterion not in {"gini", "entropy", "log_loss"}:
            raise ValueError("unsupported criterion")
        if self.class_weight not in {None, "balanced", "balanced_subsample"}:
            raise ValueError("unsupported class_weight")


@dataclass(frozen=True)
class LogisticRegressionParams:
    C: float = 1.0
    max_iter: int = 2000
    solver: str = "lbfgs"
    class_weight: str | None = "balanced"
    tol: float = 1e-4

    def __post_init__(self) -> None:
        if float(self.C) <= 0:
            raise ValueError("C must be > 0")
        if int(self.max_iter) != self.max_iter or self.max_iter < 1:
            raise ValueError("max_iter must be an integer >= 1")
        if self.class_weight not in {None, "balanced"}:
            raise ValueError("unsupported class_weight")


@dataclass(frozen=True)
class ModelConfig:
    random_state: int = 42
    random_forest: RandomForestParams = field(default_factory=RandomForestParams)
    logistic_regression: LogisticRegressionParams = field(
        default_factory=LogisticRegressionParams
    )
    calibration_bins: int = 10
    permutation_sample_size: int = 5000
    permutation_repeats: int = 3
    decision_threshold: float = 0.5

    def __post_init__(self) -> None:
        if int(self.calibration_bins) != self.calibration_bins or (
            self.calibration_bins < 2
        ):
            raise ValueError("calibration_bins must be an integer >= 2")
        if int(self.permutation_sample_size) < 0:
            raise ValueError("permutation_sample_size must be >= 0")
        if int(self.permutation_repeats) < 1:
            raise ValueError("permutation_repeats must be >= 1")
        if not (0 < float(self.decision_threshold) < 1):
            raise ValueError("decision_threshold must be in (0, 1)")


@dataclass(frozen=True)
class TrainingConfig:
    """Top-level experiment configuration."""

    experiment_name: str = "bonzo_rf_binary"
    random_state: int = 42
    labels: LabelConfig = field(default_factory=LabelConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self) -> None:
        if not self.experiment_name.strip():
            raise ValueError("experiment_name must not be empty")
        if int(self.random_state) != self.random_state:
            raise ValueError("random_state must be an integer")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "TrainingConfig":
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        payload = dict(data)
        allowed = {item.name for item in fields(cls)}
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(
                "unknown TrainingConfig field(s): "
                + ", ".join(sorted(unknown))
            )
        return cls(
            experiment_name=payload.get("experiment_name", "bonzo_rf_binary"),
            random_state=int(payload.get("random_state", 42)),
            labels=_construct(LabelConfig, payload.get("labels")),
            features=_construct(FeatureConfig, payload.get("features")),
            split=_construct(SplitConfig, payload.get("split")),
            model=_construct(ModelConfig, payload.get("model")),
        )

    @classmethod
    def load(cls, path: str | Path) -> "TrainingConfig":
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


@dataclass(frozen=True)
class DataPaths:
    """Input paths for one training run."""

    source: Path
    atr: Path
    pivot: Path
    output_dir: Path

    def __post_init__(self) -> None:
        for name in ("source", "atr", "pivot"):
            path = Path(getattr(self, name))
            if not path.is_file():
                raise FileNotFoundError(
                    f"{name} dataset not found: {path}. "
                    "See BONZO/reports/training_guide.md for synchronisation."
                )
            object.__setattr__(self, name, path)
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    @classmethod
    def from_root(cls, root: str | Path, output_dir: str | Path) -> "DataPaths":
        base = Path(root)
        return cls(
            source=base / "xauusd_m5.parquet",
            atr=base / "xauusd_m5_market_structure.parquet",
            pivot=base / "pivot_2l2r" / "pivot_structure.parquet",
            output_dir=Path(output_dir),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "source": str(self.source),
            "atr": str(self.atr),
            "pivot": str(self.pivot),
            "output_dir": str(self.output_dir),
        }
