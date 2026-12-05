"""BONZO Level 1 — live AI-assisted XAUUSD M5 trading bot.

This package glues the existing (locked) four-class structural-leg Random
Forest to MetaTrader 5: it ingests completed M5 candles, reproduces the exact
training-time feature vector, runs causal structural intelligence and
Fibonacci AOI validation, interprets a final BUY/SELL direction, and manages
positions through the MT5 execution engine.

Nothing in this package retrains, replaces or modifies the existing model or
its training artifacts.
"""

from __future__ import annotations

from .config import Level1Config
from .engine import BonzoLevel1Engine, CycleResult
from .execution import ExecutionEngine, ExecutionOutcome

__all__ = [
    "Level1Config",
    "BonzoLevel1Engine",
    "CycleResult",
    "ExecutionEngine",
    "ExecutionOutcome",
]
