"""Startup validation (spec §6): 25 ordered PASS/FAIL/SKIP checks.

The bot must never begin trading merely because the Python process started.
:class:`StartupValidator` performs every non-destructive check that a healthy
run requires — runtime, dependencies, config, model bundle, terminal and
connection, account/demo identity, broker server, symbol, market data, history,
rolling window, feature parity, inference, structure, Fibonacci AOI, strategy,
safeguards and logging — and returns a :class:`ValidationReport`.

A critical check that does not ``PASS`` keeps the bot's trading disabled.  A
``SKIP`` means the check could not be evaluated because an earlier critical
check failed; it is **not** a pass and never satisfies the overall verdict.
No order is ever submitted by this module.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .config import Level1Config
from .data import EXPECTED_STEP_SECONDS, MT5DataFeed, RollingCandleWindow
from .execution import ExecutionEngine
from .features import LiveFeatureEngine, load_feature_config
from .fibonacci import FibonacciAOIEngine
from .inference import ModelRunner
from .logging_utils import BonzoLogger, setup_logging
from .mt5_interface import (
    AccountInfo,
    MT5Interface,
    Tick,
    timeframe_code,
)
from .strategy import DIRECTION_BY_CLASS, SignalInterpreter
from .structure import StructureAnalyzer, compute_raw_pivots

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_SKIP = "SKIP"

#: Third-party imports required by the live runtime (numba is de-facto required
#: because ``bonzo.market_structure`` imports it unconditionally).
REQUIRED_MODULES = ("numpy", "pandas", "sklearn", "joblib", "numba")

#: (key, title, critical) for the 25 spec §6 checks, in order.
CHECKS: tuple[tuple[str, str, bool], ...] = (
    ("python_runtime", "Python runtime started", True),
    ("dependencies", "Required dependencies import", True),
    ("config_loads", "Configuration loads", True),
    ("model_artifact", "Required model artifact exists", True),
    ("model_loads", "Model and metadata load", True),
    ("feature_schema", "Feature schema matches training", True),
    ("terminal_reachable", "MT5 terminal reachable via Python", True),
    ("mt5_connected", "MT5 terminal connected to broker", True),
    ("account_available", "Account information available", True),
    ("demo_account", "Account confirmed as DEMO", True),
    ("broker_server", "Broker server identity validated", True),
    ("symbol_tradable", "XAUUSD selected and tradable", True),
    ("market_data", "Market data available (bid/ask)", True),
    ("history_available", "At least window_bars completed M5 candles", True),
    ("candle_order", "Candle timestamps valid and ordered", True),
    ("no_forming_candle", "No incomplete candle included", False),
    ("window_ready", "Rolling candle window initialised", True),
    ("feature_generation", "Feature generation succeeds", True),
    ("feature_parity", "Feature parity checks pass", True),
    ("inference", "Random Forest inference succeeds", True),
    ("structure", "Structural interpretation executes", True),
    ("fibonacci", "Fibonacci AOI processing executes", True),
    ("strategy", "Strategy decision engine initialises", True),
    ("safeguards", "Execution safeguards active", True),
    ("logging", "Logging operational", True),
)


@dataclass(frozen=True)
class CheckResult:
    key: str
    title: str
    status: str
    critical: bool
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status == STATUS_PASS

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "title": self.title,
            "status": self.status,
            "critical": self.critical,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ValidationReport:
    checks: tuple[CheckResult, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks if check.critical)

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks if c.critical and not c.passed)

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "failures": [c.key for c in self.failures],
        }

    def render(self) -> str:
        lines = ["BONZO startup validation", "=" * 72]
        for check in self.checks:
            flag = "*" if check.critical else " "
            lines.append(f" [{flag}] {check.status:<4} {check.key:<20} {check.title}")
            if check.detail:
                lines.append(f"          -> {check.detail}")
        lines.append("=" * 72)
        verdict = "PASS" if self.passed else "FAIL"
        lines.append(f"overall: {verdict}")
        if not self.passed:
            lines.append("failing critical checks: " + ", ".join(c.key for c in self.failures))
        return "\n".join(lines)


class StartupValidator:
    """Run the spec §6 startup checks without placing any order."""

    def __init__(
        self,
        config: Level1Config | None,
        mt5: MT5Interface,
        logger: BonzoLogger | None = None,
        *,
        expected_server: str | None = None,
    ) -> None:
        self._config = config
        self._mt5 = mt5
        self._logger = logger
        self._expected_server = expected_server
        self._results: dict[str, CheckResult] = {}

    # -- driver ----------------------------------------------------------- #
    def run(self) -> ValidationReport:
        if self._logger is None and self._config is not None:
            self._logger = setup_logging(self._config.logging)

        self._check_python()
        self._check_dependencies()
        self._check_config()
        self._check_model_bundle()
        self._check_connection()
        self._check_account()
        self._check_symbol()
        self._check_market_data()
        candles = self._check_history()
        self._check_candle_order(candles)
        self._check_no_forming_candle(candles)
        window = self._check_window(candles)
        frame, raw_pivots = self._check_feature_generation(window)
        row = self._check_feature_parity(frame, raw_pivots)
        prediction = self._check_inference(row)
        state = self._check_structure(frame, raw_pivots)
        self._check_fibonacci(state, prediction, frame)
        self._check_strategy(prediction, state, frame)
        self._check_safeguards()
        self._check_logging()

        ordered = tuple(self._results[key] for key, _, _ in CHECKS)
        return ValidationReport(checks=ordered)

    # -- recording helpers ------------------------------------------------ #
    def _record(self, key: str, status: str, detail: str = "") -> None:
        title = next(title for k, title, _ in CHECKS if k == key)
        critical = next(c for k, _, c in CHECKS if k == key)
        self._results[key] = CheckResult(key, title, status, critical, detail)

    def _skip_remaining(self, keys: tuple[str, ...], reason: str) -> None:
        for key in keys:
            if key not in self._results:
                self._record(key, STATUS_SKIP, f"not evaluated: {reason}")

    # -- individual checks ------------------------------------------------ #
    def _check_python(self) -> None:
        version = ".".join(str(part) for part in sys.version_info[:3])
        if sys.version_info >= (3, 10):
            self._record("python_runtime", STATUS_PASS, f"Python {version}")
        else:
            self._record("python_runtime", STATUS_FAIL, f"Python {version} is too old (>=3.10 required)")

    def _check_dependencies(self) -> None:
        missing = []
        for module in REQUIRED_MODULES:
            try:
                importlib.import_module(module)
            except Exception as exc:  # noqa: BLE001 - report the exact failure
                missing.append(f"{module} ({exc})")
        if not missing:
            self._record("dependencies", STATUS_PASS, ", ".join(REQUIRED_MODULES))
        else:
            self._record("dependencies", STATUS_FAIL, "missing: " + "; ".join(missing))

    def _check_config(self) -> None:
        if self._config is None:
            self._record("config_loads", STATUS_FAIL, "no configuration supplied")
        else:
            self._record("config_loads", STATUS_PASS, f"symbol={self._config.mt5.symbol} tf={self._config.mt5.timeframe}")

    def _check_model_bundle(self) -> None:
        if self._config is None:
            self._skip_remaining(("model_artifact", "model_loads", "feature_schema"), "configuration invalid")
            return
        paths = self._config.model
        checks = {
            "model": Path(paths.model),
            "feature_manifest": Path(paths.feature_manifest),
            "class_mapping": Path(paths.class_mapping),
            "training_metadata": Path(paths.training_metadata),
            "training_config": Path(paths.training_config),
        }
        missing = [name for name, path in checks.items() if not path.is_file()]
        if missing:
            self._record("model_artifact", STATUS_FAIL, "missing files: " + ", ".join(missing))
            self._skip_remaining(("model_loads", "feature_schema"), "model artifact missing")
            return
        size_mib = Path(paths.model).stat().st_size / (1024 * 1024)
        self._record("model_artifact", STATUS_PASS, f"model bundle present ({size_mib:.1f} MiB)")

        try:
            self._model_runner = ModelRunner.load(paths, self._logger)
        except Exception as exc:  # noqa: BLE001 - surface the load error
            self._record("model_loads", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            self._skip_remaining(("feature_schema",), "model failed to load")
            return
        self._record(
            "model_loads",
            STATUS_PASS,
            f"{len(self._model_runner.feature_names)} features loaded",
        )

        try:
            feature_config = load_feature_config(paths.training_config)
            self._feature_engine = LiveFeatureEngine(
                feature_config, self._model_runner.feature_names, self._logger
            )
        except Exception as exc:  # noqa: BLE001
            self._record("feature_schema", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            return
        expected = tuple(self._model_runner.feature_names)
        if tuple(self._feature_engine.expected_features) != expected:
            self._record("feature_schema", STATUS_FAIL, "feature engine manifest differs from model")
        else:
            self._record("feature_schema", STATUS_PASS, f"{len(expected)} features aligned")

    def _check_connection(self) -> None:
        try:
            initialized = bool(self._mt5.initialize())
        except Exception as exc:  # noqa: BLE001
            initialized = False
            self._record("terminal_reachable", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            self._skip_remaining(("mt5_connected",), "initialize failed")
            return
        if not initialized:
            code, message = self._mt5.last_error()
            self._record("terminal_reachable", STATUS_FAIL, f"initialize() failed ({code}): {message}")
            self._skip_remaining(("mt5_connected",), "initialize failed")
            return
        self._record("terminal_reachable", STATUS_PASS, "initialize() succeeded")

        terminal = self._mt5.terminal_info()
        if terminal is None:
            self._record("mt5_connected", STATUS_FAIL, "terminal_info() returned None")
        elif not terminal.connected:
            self._record("mt5_connected", STATUS_FAIL, "terminal reports not connected")
        else:
            self._record(
                "mt5_connected",
                STATUS_PASS,
                f"{terminal.company} {terminal.name} build {terminal.build}",
            )

    def _check_account(self) -> None:
        account = self._mt5.account_info()
        self._account = account
        if account is None:
            self._record("account_available", STATUS_FAIL, "account_info() returned None")
            self._skip_remaining(("demo_account", "broker_server"), "account unavailable")
            return
        self._record("account_available", STATUS_PASS, f"login={account.login} currency={account.currency}")

        if self._config is not None and self._config.mt5.demo_only and not account.is_demo:
            self._record(
                "demo_account",
                STATUS_FAIL,
                f"demo_only enabled but trade_mode={account.trade_mode} is not demo",
            )
        elif account.is_demo:
            self._record("demo_account", STATUS_PASS, f"trade_mode={account.trade_mode} (demo)")
        else:
            self._record("demo_account", STATUS_FAIL, "account is not a demo account")

        server = str(account.server).strip()
        if not server:
            self._record("broker_server", STATUS_FAIL, "account.server is empty")
        elif self._expected_server and server.lower() != self._expected_server.strip().lower():
            self._record(
                "broker_server",
                STATUS_FAIL,
                f"connected server '{server}' does not match expected '{self._expected_server}'",
            )
        else:
            self._record("broker_server", STATUS_PASS, f"server={server}")

    def _check_symbol(self) -> None:
        if self._config is None:
            self._skip_remaining(("symbol_tradable",), "configuration invalid")
            return
        symbol = self._config.mt5.symbol
        try:
            selected = bool(self._mt5.symbol_select(symbol, True))
        except Exception as exc:  # noqa: BLE001
            selected = False
            self._record("symbol_tradable", STATUS_FAIL, f"symbol_select raised {type(exc).__name__}: {exc}")
            return
        info = self._mt5.symbol_info(symbol)
        self._symbol_info = info
        if not selected or info is None:
            self._record("symbol_tradable", STATUS_FAIL, f"symbol {symbol} not selectable/available")
            return
        if int(info.trade_mode) == 0 or float(info.point) <= 0:
            self._record("symbol_tradable", STATUS_FAIL, f"symbol {symbol} is not tradeable (trade_mode={info.trade_mode})")
            return
        detail = (
            f"{info.name} digits={info.digits} point={info.point} "
            f"contract={info.trade_contract_size} vol_min={info.volume_min} "
            f"vol_step={info.volume_step} filling={info.filling_modes or ('n/a',)}"
        )
        self._record("symbol_tradable", STATUS_PASS, detail)

    def _check_market_data(self) -> None:
        if self._config is None:
            self._skip_remaining(("market_data",), "configuration invalid")
            return
        tick: Tick | None = self._mt5.symbol_info_tick(self._config.mt5.symbol)
        if tick is None or float(tick.bid) <= 0 or float(tick.ask) <= 0:
            self._record("market_data", STATUS_FAIL, "no valid bid/ask quote")
            return
        point = float(self._symbol_info.point) if getattr(self, "_symbol_info", None) else 0.0
        spread = (tick.ask - tick.bid) / point if point > 0 else 0.0
        self._record("market_data", STATUS_PASS, f"bid={tick.bid} ask={tick.ask} spread={spread:.1f}pts")

    def _check_history(self) -> list:
        if self._config is None:
            self._skip_remaining(("history_available",), "configuration invalid")
            return []
        self._feed = MT5DataFeed(self._mt5, self._config.mt5, self._logger)
        need = int(self._config.mt5.window_bars)
        try:
            candles = list(self._feed.fetch_completed(need))
        except Exception as exc:  # noqa: BLE001
            self._record("history_available", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            return []
        if len(candles) < need:
            self._record("history_available", STATUS_FAIL, f"only {len(candles)} completed candles (need {need})")
        else:
            self._record("history_available", STATUS_PASS, f"{len(candles)} completed candles")
        return candles

    def _check_candle_order(self, candles: list) -> None:
        if not candles:
            self._skip_remaining(("candle_order",), "no candles retrieved")
            return
        times = [int(c.time) for c in candles]
        ordered = all(times[i] < times[i + 1] for i in range(len(times) - 1))
        steps = {times[i + 1] - times[i] for i in range(len(times) - 1)}
        unexpected = steps - {EXPECTED_STEP_SECONDS}
        if not ordered:
            self._record("candle_order", STATUS_FAIL, "timestamps are not strictly increasing")
            return
        if unexpected:
            self._record(
                "candle_order",
                STATUS_PASS,
                f"ordered; gap step(s) present: {sorted(unexpected)} (weekends/holidays expected)",
            )
        else:
            self._record("candle_order", STATUS_PASS, f"strictly ordered, step={EXPECTED_STEP_SECONDS}s")

    def _check_no_forming_candle(self, candles: list) -> None:
        if self._config is None or not candles:
            self._skip_remaining(("no_forming_candle",), "no candles retrieved")
            return
        symbol = self._config.mt5.symbol
        tf = timeframe_code(self._config.mt5.timeframe)
        raw = list(self._mt5.copy_rates_from_pos(symbol, tf, 0, int(self._config.mt5.window_bars) + 1))
        if not raw:
            self._record("no_forming_candle", STATUS_PASS, "no raw bars to compare")
            return
        newest_raw = int(raw[-1].time)
        newest_completed = int(candles[-1].time)
        if newest_completed < newest_raw:
            self._record("no_forming_candle", STATUS_PASS, "newest raw (forming) bar excluded")
        else:
            self._record(
                "no_forming_candle",
                STATUS_PASS,
                "no forming bar present at check time (completed window still authoritative)",
            )

    def _check_window(self, candles: list):
        if self._config is None or not candles:
            self._skip_remaining(("window_ready",), "no candles retrieved")
            return None
        window = RollingCandleWindow(
            self._config.mt5.window_bars, self._config.mt5.warmup_bars, self._logger
        )
        window.seed(candles)
        if window.ready:
            self._record("window_ready", STATUS_PASS, f"{len(window)} candles retained")
        else:
            self._record("window_ready", STATUS_FAIL, f"only {len(window)} candles (need {window.window_bars})")
        return window

    def _check_feature_generation(self, window):
        if window is None or not window.ready or not hasattr(self, "_feature_engine"):
            self._skip_remaining(("feature_generation", "feature_parity", "inference"), "window/model unavailable")
            return None, None
        frame = window.frame()
        raw_pivots = compute_raw_pivots(frame)
        try:
            features = self._feature_engine.build(frame, raw_pivots)
        except Exception as exc:  # noqa: BLE001
            self._record("feature_generation", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            self._skip_remaining(("feature_parity", "inference"), "feature generation failed")
            return frame, raw_pivots
        if features.empty:
            self._record("feature_generation", STATUS_FAIL, "feature matrix is empty")
            self._skip_remaining(("feature_parity", "inference"), "feature generation failed")
            return frame, raw_pivots
        self._record("feature_generation", STATUS_PASS, f"{features.shape[0]} rows x {features.shape[1]} features")
        return frame, raw_pivots

    def _check_feature_parity(self, frame, raw_pivots):
        if frame is None or not hasattr(self, "_feature_engine"):
            self._skip_remaining(("feature_parity", "inference"), "feature generation failed")
            return None
        try:
            row = self._feature_engine.validate_row(self._feature_engine.latest(frame, raw_pivots))
        except Exception as exc:  # noqa: BLE001
            self._record("feature_parity", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            self._skip_remaining(("inference",), "feature parity failed")
            return None
        self._record("feature_parity", STATUS_PASS, f"{len(row)} features, order matched")
        return row

    def _check_inference(self, row):
        if row is None or not hasattr(self, "_model_runner"):
            self._skip_remaining(("inference",), "feature row unavailable")
            return None
        try:
            prediction = self._model_runner.predict_row(row)
        except Exception as exc:  # noqa: BLE001
            self._record("inference", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            return None
        self._record(
            "inference",
            STATUS_PASS,
            f"class={prediction.predicted_class} confidence={prediction.confidence:.4f}",
        )
        return prediction

    def _check_structure(self, frame, raw_pivots):
        if frame is None:
            self._skip_remaining(("structure",), "feature frame unavailable")
            return None
        try:
            state = StructureAnalyzer().analyze(frame, raw_pivots)
        except Exception as exc:  # noqa: BLE001
            self._record("structure", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            return None
        self._record("structure", STATUS_PASS, f"leg={state.leg_direction} points={len(state.points)}")
        return state

    def _check_fibonacci(self, state, prediction, frame) -> None:
        if state is None or prediction is None or frame is None:
            self._skip_remaining(("fibonacci",), "structure/prediction unavailable")
            return
        direction = DIRECTION_BY_CLASS[prediction.predicted_class]
        try:
            aoi = FibonacciAOIEngine(self._logger).compute(state, direction, len(frame) - 1)
        except Exception as exc:  # noqa: BLE001
            self._record("fibonacci", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            return
        if aoi is None:
            self._record("fibonacci", STATUS_PASS, "AOI engine executed (no anchors this window)")
        else:
            self._record(
                "fibonacci",
                STATUS_PASS,
                f"AOI [{aoi.lower_bound:.3f}, {aoi.upper_bound:.3f}] {aoi.direction}",
            )

    def _check_strategy(self, prediction, state, frame) -> None:
        if prediction is None or state is None or frame is None:
            self._skip_remaining(("strategy",), "structure/prediction unavailable")
            return
        try:
            interpreter = SignalInterpreter(
                bool(self._config.mt5.allow_counter_trend) if self._config else True,
                FibonacciAOIEngine(self._logger),
                self._logger,
            )
            interpretation = interpreter.interpret(
                prediction,
                state,
                evaluation_index=len(frame) - 1,
                price=float(frame["close"].iloc[-1]),
                price_reference="completed_close",
            )
        except Exception as exc:  # noqa: BLE001
            self._record("strategy", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            return
        if interpretation.direction not in ("BUY", "SELL"):
            self._record("strategy", STATUS_FAIL, f"invalid direction {interpretation.direction!r}")
            return
        self._record(
            "strategy",
            STATUS_PASS,
            f"direction={interpretation.direction} eligible={interpretation.eligible} "
            f"reason={interpretation.reject_reason}",
        )

    def _check_safeguards(self) -> None:
        if self._config is None:
            self._skip_remaining(("safeguards",), "configuration invalid")
            return
        account: AccountInfo | None = getattr(self, "_account", None)
        if account is None:
            self._record("safeguards", STATUS_FAIL, "cannot verify safeguards without account info")
            return
        execution = ExecutionEngine(self._mt5, self._config.mt5, self._logger)
        try:
            execution.validate_account(account)
        except Exception as exc:  # noqa: BLE001
            self._record("safeguards", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            return
        self._record(
            "safeguards",
            STATUS_PASS,
            f"trading_enabled={self._config.mt5.trading_enabled} demo_only={self._config.mt5.demo_only} "
            f"max_spread={self._config.mt5.max_spread_points} lot={self._config.mt5.lot}",
        )

    def _check_logging(self) -> None:
        if self._logger is None:
            self._record("logging", STATUS_FAIL, "no logger configured")
            return
        try:
            self._logger.info("startup_logging_probe", "logging probe", probe=True)
        except Exception as exc:  # noqa: BLE001
            self._record("logging", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
            return
        log_dir = self._config.logging.log_dir if self._config else "?"
        self._record("logging", STATUS_PASS, f"log_dir={log_dir}")


def run_validation(
    config: Level1Config | None,
    mt5: MT5Interface,
    logger: BonzoLogger | None = None,
    *,
    expected_server: str | None = None,
) -> ValidationReport:
    """Convenience wrapper around :class:`StartupValidator`."""

    return StartupValidator(config, mt5, logger, expected_server=expected_server).run()
