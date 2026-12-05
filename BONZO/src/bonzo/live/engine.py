"""BONZO Level 1 orchestrator: one inference cycle per completed candle.

Pipeline (spec §1)::

    MT5 market data -> rolling candle window -> feature engineering
    -> Random Forest inference -> structural intelligence
    -> Fibonacci AOI validation -> strategy interpretation
    -> execution -> status log

The engine processes each newly completed M5 candle exactly once and never uses
the currently forming candle.  It reconnects safely after temporary terminal
disconnections and recovers by re-seeding the rolling window without
reprocessing candles it has already handled.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .config import AOI_PRICE_LIVE, Level1Config
from .data import MT5DataFeed, RollingCandleWindow
from .execution import ExecutionEngine, ExecutionOutcome
from .features import LiveFeatureEngine, load_feature_config
from .fibonacci import FibonacciAOIEngine
from .inference import ModelRunner, Prediction
from .logging_utils import BonzoLogger, setup_logging
from .mt5_interface import MT5Interface, RealMT5
from .strategy import DIRECTION_BY_CLASS, SignalInterpretation, SignalInterpreter
from .structure import StructureAnalyzer, StructureState, compute_raw_pivots

#: Completed candles requested per poll for lightweight update of the window.
_POLL_FETCH_BARS = 200


@dataclass
class CycleResult:
    """Everything produced by one completed-candle cycle (for tests/logging)."""

    candle_time: int
    prediction: Prediction
    state: StructureState
    interpretation: SignalInterpretation
    outcome: ExecutionOutcome
    status: dict[str, Any] = field(default_factory=dict)


class BonzoLevel1Engine:
    """Runs the integrated BONZO Level 1 pipeline."""

    def __init__(
        self,
        config: Level1Config,
        mt5: MT5Interface,
        logger: BonzoLogger,
        data_feed: MT5DataFeed,
        window: RollingCandleWindow,
        feature_engine: LiveFeatureEngine,
        model_runner: ModelRunner,
        interpreter: SignalInterpreter,
        execution: ExecutionEngine,
        analyzer: StructureAnalyzer | None = None,
    ) -> None:
        self._config = config
        self._mt5 = mt5
        self._logger = logger
        self._data_feed = data_feed
        self._window = window
        self._feature_engine = feature_engine
        self._model = model_runner
        self._interpreter = interpreter
        self._execution = execution
        self._analyzer = analyzer or StructureAnalyzer()
        self._last_processed_time: int | None = None
        self._stop = threading.Event()

    @property
    def logger(self) -> BonzoLogger:
        return self._logger

    @property
    def window(self) -> RollingCandleWindow:
        return self._window

    # -- construction ----------------------------------------------------- #
    @classmethod
    def build(
        cls,
        config: Level1Config,
        mt5: MT5Interface | None = None,
        logger: BonzoLogger | None = None,
    ) -> "BonzoLevel1Engine":
        logger = logger or setup_logging(config.logging)
        mt5 = mt5 if mt5 is not None else RealMT5()
        feed = MT5DataFeed(mt5, config.mt5, logger)
        snapshot = feed.connect()
        execution = ExecutionEngine(mt5, config.mt5, logger)
        execution.validate_account(snapshot.account)

        model_runner = ModelRunner.load(config.model, logger)
        feature_config = load_feature_config(config.model.training_config)
        feature_engine = LiveFeatureEngine(feature_config, model_runner.feature_names, logger)
        interpreter = SignalInterpreter(
            config.mt5.allow_counter_trend, FibonacciAOIEngine(logger), logger
        )
        window = RollingCandleWindow(config.mt5.window_bars, config.mt5.warmup_bars, logger)

        engine = cls(
            config=config,
            mt5=mt5,
            logger=logger,
            data_feed=feed,
            window=window,
            feature_engine=feature_engine,
            model_runner=model_runner,
            interpreter=interpreter,
            execution=execution,
        )
        engine.seed_window()
        return engine

    # -- lifecycle -------------------------------------------------------- #
    def seed_window(self) -> None:
        """Fill the rolling window with completed candles for warm-up."""

        candles = self._data_feed.fetch_completed(self._config.mt5.warmup_bars)
        self._window.seed(candles)
        self._logger.info(
            "window_seeded",
            "rolling candle window seeded",
            retained=len(self._window),
            window_bars=self._config.mt5.window_bars,
            warmup_bars=self._config.mt5.warmup_bars,
            first_completed=self._window.candles()[0].time if len(self._window) else None,
            last_completed=self._window.last_time,
        )

    def startup_validation(self) -> None:
        """Prove the schema + model path work before the live loop starts."""

        if not self._window.ready:
            raise RuntimeError(
                f"insufficient history at startup: have {len(self._window)} "
                f"completed candles, need {self._config.mt5.window_bars}"
            )
        frame = self._window.frame()
        raw_pivots = compute_raw_pivots(frame)
        row = self._feature_engine.validate_row(self._feature_engine.latest(frame, raw_pivots))
        prediction = self._model.predict_row(row)
        self._logger.info(
            "startup_validation_ok",
            "startup feature/model validation passed",
            candles=len(frame),
            feature_count=len(row),
            predicted_class=prediction.predicted_class,
            confidence=round(prediction.confidence, 4),
        )

    def stop(self) -> None:
        self._stop.set()

    def shutdown(self) -> None:
        try:
            self._data_feed.shutdown()
        except Exception as exc:  # noqa: BLE001 - shutdown must not mask the real error
            self._logger.warning("shutdown_error", "error during MT5 shutdown", error=str(exc))

    def run_forever(self) -> None:
        """Poll loop: process new completed candles until :meth:`stop`."""

        self.startup_validation()
        self._logger.info("engine_started", "BONZO Level 1 engine started")
        reconnect_failures = 0
        while not self._stop.is_set():
            try:
                processed = self.process_pending()
                reconnect_failures = 0
            except Exception as exc:  # noqa: BLE001 - keep the bot alive and recover
                reconnect_failures += 1
                self._logger.error(
                    "cycle_error",
                    "cycle failed; attempting recovery",
                    error=str(exc),
                    attempt=reconnect_failures,
                )
                if not self._recover(reconnect_failures):
                    break
            if processed:
                continue
            self._stop.wait(self._config.mt5.poll_seconds)
        self._logger.info("engine_stopped", "BONZO Level 1 engine stopped")

    def _recover(self, failures: int) -> bool:
        max_attempts = int(self._config.mt5.max_reconnect_attempts)
        if max_attempts and failures > max_attempts:
            self._logger.error(
                "reconnect_exhausted",
                "maximum reconnect attempts reached; stopping",
                failures=failures,
            )
            return False
        self._stop.wait(self._config.mt5.reconnect_seconds)
        try:
            self._data_feed.reconnect()
            self.seed_window()
            self._logger.info("reconnected", "reconnected and re-seeded the window")
            return True
        except Exception as exc:  # noqa: BLE001 - retry on the next loop
            self._logger.error("reconnect_failed", "reconnect attempt failed", error=str(exc))
            return True

    # -- processing ------------------------------------------------------- #
    def process_pending(self) -> list[CycleResult]:
        """Ingest newly completed candles and run one cycle per new candle."""

        candles = self._data_feed.fetch_completed(_POLL_FETCH_BARS)
        new_candles = self._window.update(candles)
        results: list[CycleResult] = []
        for candle in new_candles:
            if self._last_processed_time is not None and candle.time <= self._last_processed_time:
                continue  # never process the same completed candle twice
            if not self._window.ready:
                self._logger.info(
                    "insufficient_history",
                    "waiting for enough completed candles before inference",
                    have=len(self._window),
                    need=self._config.mt5.window_bars,
                )
                break
            results.append(self.run_cycle(candle.time))
            self._last_processed_time = candle.time
        return results

    def run_cycle(self, candle_time: int) -> CycleResult:
        """Run the full pipeline against the latest completed candle."""

        frame = self._window.frame()
        raw_pivots = compute_raw_pivots(frame)
        state = self._analyzer.analyze(frame, raw_pivots)
        row = self._feature_engine.validate_row(self._feature_engine.latest(frame, raw_pivots))
        prediction = self._model.predict_row(row)

        price, price_reference = self._resolve_price(frame, prediction)
        interpretation = self._interpreter.interpret(
            prediction,
            state,
            evaluation_index=len(frame) - 1,
            price=price,
            price_reference=price_reference,
        )
        outcome = self._execution.execute(interpretation)

        status = self._build_status(candle_time, frame, prediction, state, interpretation, outcome)
        self._logger.info("cycle_status", "completed-candle cycle", **status)

        return CycleResult(
            candle_time=candle_time,
            prediction=prediction,
            state=state,
            interpretation=interpretation,
            outcome=outcome,
            status=status,
        )

    # -- helpers ---------------------------------------------------------- #
    def _resolve_price(self, frame: pd.DataFrame, prediction: Prediction) -> tuple[float, str]:
        reference = self._config.mt5.aoi_price_reference
        if reference == AOI_PRICE_LIVE:
            tick = self._data_feed.current_tick()
            if tick is not None:
                direction = DIRECTION_BY_CLASS[prediction.predicted_class]
                price = float(tick.ask) if direction == "BUY" else float(tick.bid)
                return price, AOI_PRICE_LIVE
            # Fall back to the completed close if no live tick is available.
            return float(frame["close"].iloc[-1]), "completed_close(fallback)"
        return float(frame["close"].iloc[-1]), "completed_close"

    def _build_status(
        self,
        candle_time: int,
        frame: pd.DataFrame,
        prediction: Prediction,
        state: StructureState,
        interpretation: SignalInterpretation,
        outcome: ExecutionOutcome,
    ) -> dict[str, Any]:
        last_pivot = state.last_point
        event = interpretation.event
        aoi = interpretation.aoi
        return {
            "candle_time": str(pd.Timestamp(frame["timestamp"].iloc[-1])),
            "close": round(float(frame["close"].iloc[-1]), 3),
            "rf_class": prediction.predicted_class,
            "confidence": round(prediction.confidence, 4),
            "leg": state.leg_direction,
            "last_pivot": None
            if last_pivot is None
            else f"{last_pivot.kind}@{last_pivot.price:.3f}#{last_pivot.confirm_index}",
            "bos_choch": None
            if event is None
            else f"{event.event_type}:{event.direction}@{event.broken_level:.3f}",
            "fib_aoi": None
            if aoi is None
            else f"[{aoi.lower_bound:.3f},{aoi.upper_bound:.3f}]",
            "final_direction": interpretation.direction,
            "eligible": interpretation.eligible,
            "reject_reason": interpretation.reject_reason,
            "price": round(float(interpretation.price), 3),
            "price_reference": interpretation.price_reference,
            "position": outcome.position_side,
            "action": outcome.action,
            "notes": outcome.reason,
        }
