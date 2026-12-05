"""Configuration for the BONZO Level 1 live trading bot.

Strategy and execution settings live here so they can be changed without
editing source code.  Credentials are deliberately *not* part of this
configuration: the MT5 terminal is assumed to be logged in already, and the
bot only connects to the running terminal.

Safe defaults: trading is **disabled** and the bot is **demo-only** until the
operator explicitly turns both off/on in their own configuration file.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

#: Repo-relative default experiment directory (the locked four-class model).
DEFAULT_EXPERIMENT_DIR = (
    "BONZO/training/experiments/bonzo_structural_leg_prediction_20261204T211843Z_42"
)

#: Allowed AOI membership price references.
AOI_PRICE_COMPLETED_CLOSE = "completed_close"
AOI_PRICE_LIVE = "live"
AOI_PRICE_REFERENCES = (AOI_PRICE_COMPLETED_CLOSE, AOI_PRICE_LIVE)


def _construct(cls, data: Mapping[str, Any] | None):
    if data is None:
        return cls()
    if isinstance(data, cls):
        return data
    allowed = {item.name for item in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown {cls.__name__} field(s): {', '.join(sorted(unknown))}")
    return cls(**dict(data))


@dataclass(frozen=True)
class ModelPaths:
    """Filesystem locations of the locked four-class model bundle."""

    model: str
    feature_manifest: str
    class_mapping: str
    training_metadata: str
    training_config: str

    def __post_init__(self) -> None:
        for name in ("model", "feature_manifest", "class_mapping", "training_metadata", "training_config"):
            path = Path(getattr(self, name))
            if not path.is_file():
                raise FileNotFoundError(f"{name} not found: {path}")
            object.__setattr__(self, name, path)

    @classmethod
    def from_experiment_dir(cls, experiment_dir: str | Path) -> "ModelPaths":
        base = Path(experiment_dir)
        models = base / "models"
        return cls(
            model=str(models / "random_forest.joblib"),
            feature_manifest=str(models / "feature_manifest.json"),
            class_mapping=str(models / "class_mapping.json"),
            training_metadata=str(models / "training_metadata.json"),
            training_config=str(base / "training_config.json"),
        )

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class MT5Config:
    """Connection, instrument and execution settings."""

    symbol: str = "XAUUSD"
    timeframe: str = "M5"

    #: Rolling inference window (completed candles).  The spec requires >= 800.
    window_bars: int = 800
    #: Completed candles retrieved at startup for feature warm-up.  Must be
    #: >= window_bars; larger values improve parity of the one expanding feature.
    warmup_bars: int = 5000

    magic: int = 20261205
    lot: float = 0.01
    max_spread_points: float = 60.0
    deviation_points: int = 20
    max_open_positions: int = 1

    #: Master switches.  Trading is OFF until the operator enables it.
    trading_enabled: bool = False
    #: Demo-only enforcement.  Fail closed if the account is not a demo account.
    demo_only: bool = True
    #: Counter-trend switch (spec §8): when ON, HH_TO_HL SELL and LL_TO_LH BUY
    #: are allowed.  BOS/CHoCH are never gated by this switch.
    allow_counter_trend: bool = True

    #: Price reference used to test Fibonacci AOI membership.
    aoi_price_reference: str = AOI_PRICE_COMPLETED_CLOSE

    #: Seconds between "no new candle" polls and reconnect attempts.
    poll_seconds: float = 5.0
    reconnect_seconds: float = 15.0
    max_reconnect_attempts: int = 0  # 0 == unlimited

    def __post_init__(self) -> None:
        if not self.symbol.strip():
            raise ValueError("symbol must not be empty")
        if int(self.window_bars) < 800:
            raise ValueError("window_bars must be >= 800")
        if int(self.warmup_bars) < int(self.window_bars):
            raise ValueError("warmup_bars must be >= window_bars")
        if float(self.lot) <= 0:
            raise ValueError("lot must be > 0")
        if float(self.max_spread_points) < 0:
            raise ValueError("max_spread_points must be >= 0")
        if int(self.deviation_points) < 0:
            raise ValueError("deviation_points must be >= 0")
        if int(self.max_open_positions) < 1:
            raise ValueError("max_open_positions must be >= 1")
        if self.aoi_price_reference not in AOI_PRICE_REFERENCES:
            raise ValueError(
                "aoi_price_reference must be one of " + ", ".join(AOI_PRICE_REFERENCES)
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    log_dir: str = "BONZO/logs/level1"
    jsonl_name: str = "bonzo_level1.jsonl"
    console: bool = True
    #: Keep the last N inference-cycle summaries for the console status line.
    status_history: int = 5

    def __post_init__(self) -> None:
        if str(self.level).upper() not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("unknown logging level: " + str(self.level))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Level1Config:
    """Top-level live-bot configuration."""

    model: ModelPaths
    mt5: MT5Config = field(default_factory=MT5Config)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", _construct(ModelPaths, self.model))
        object.__setattr__(self, "mt5", _construct(MT5Config, self.mt5))
        object.__setattr__(self, "logging", _construct(LoggingConfig, self.logging))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Level1Config":
        payload = dict(data)
        allowed = {item.name for item in fields(cls)}
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError("unknown Level1Config field(s): " + ", ".join(sorted(unknown)))
        model_payload = payload.get("model")
        if isinstance(model_payload, Mapping) and "experiment_dir" in model_payload:
            model_payload = dict(model_payload)
            model = ModelPaths.from_experiment_dir(model_payload.pop("experiment_dir"))
        else:
            model = _construct(ModelPaths, model_payload)
        return cls(
            model=model,
            mt5=_construct(MT5Config, payload.get("mt5")),
            logging=_construct(LoggingConfig, payload.get("logging")),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Level1Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "mt5": self.mt5.to_dict(),
            "logging": self.logging.to_dict(),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target
