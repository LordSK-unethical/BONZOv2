"""Structured logging and a readable console status for BONZO Level 1.

Every inference cycle emits structured events so it is possible to reconstruct
exactly why the bot held, opened, reversed or rejected an entry.  Events are
written as one JSON object per line (JSONL) and, optionally, echoed to the
console in a compact human-readable form.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import LoggingConfig

_LOGGER_NAME = "bonzo.level1"


class JsonlFormatter(logging.Formatter):
    """Format a record as a single JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": getattr(record, "event", "log"),
        }
        fields = getattr(record, "fields", None)
        if fields:
            payload.update(fields)
        message = record.getMessage()
        if message:
            payload["message"] = message
        return json.dumps(payload, default=str)


class ConsoleFormatter(logging.Formatter):
    """Compact, readable one-line console formatter."""

    def format(self, record: logging.LogRecord) -> str:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        event = getattr(record, "event", "log")
        fields = getattr(record, "fields", None) or {}
        rendered = " ".join(f"{key}={value}" for key, value in fields.items())
        message = record.getMessage()
        parts = [stamp, f"{record.levelname:<7}", event]
        if message:
            parts.append(message)
        if rendered:
            parts.append(rendered)
        return " | ".join(parts)


class BonzoLogger:
    """Small wrapper that emits structured events plus plain log lines."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    def event(self, event: str, message: str = "", level: int = logging.INFO, **fields: Any) -> None:
        self._logger.log(level, message, extra={"event": event, "fields": fields})

    def debug(self, event: str, message: str = "", **fields: Any) -> None:
        self.event(event, message, level=logging.DEBUG, **fields)

    def info(self, event: str, message: str = "", **fields: Any) -> None:
        self.event(event, message, level=logging.INFO, **fields)

    def warning(self, event: str, message: str = "", **fields: Any) -> None:
        self.event(event, message, level=logging.WARNING, **fields)

    def error(self, event: str, message: str = "", **fields: Any) -> None:
        self.event(event, message, level=logging.ERROR, **fields)


def setup_logging(config: LoggingConfig) -> BonzoLogger:
    """Create (or reuse) the BONZO Level 1 logger described by ``config``."""

    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(getattr(logging, str(config.level).upper()))
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_dir / config.jsonl_name, encoding="utf-8")
    file_handler.setFormatter(JsonlFormatter())
    logger.addHandler(file_handler)

    if config.console:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(ConsoleFormatter())
        logger.addHandler(console)

    return BonzoLogger(logger)


def format_status(status: dict[str, Any]) -> str:
    """Render a compact multi-field status block for the console."""

    lines = ["-" * 72]
    order = [
        "candle_time", "close", "rf_class", "confidence", "leg",
        "last_pivot", "bos_choch", "fib_aoi", "final_direction", "eligible",
        "reject_reason", "position", "action", "notes",
    ]
    seen = set()
    for key in order:
        if key in status:
            lines.append(f"  {key:<15}{status[key]}")
            seen.add(key)
    for key, value in status.items():
        if key not in seen:
            lines.append(f"  {key:<15}{value}")
    lines.append("-" * 72)
    return "\n".join(lines)
