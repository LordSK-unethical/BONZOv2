#!/usr/bin/env python3
"""Entry point for the BONZO Level 1 live trading bot.

This is a thin shim around :func:`bonzo.live.cli.main` so the documented
invocations keep working::

    python BONZO/scripts/run_bonzo_level1.py --config BONZO/config/level1.json
    python BONZO/scripts/run_bonzo_level1.py --config ... --validate-only

The full command surface (``validate``, ``run``, ``demo-order``, ``cleanup``,
``reconcile``, ``status``) is provided by ``python -m bonzo``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "BONZO" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bonzo.live.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
