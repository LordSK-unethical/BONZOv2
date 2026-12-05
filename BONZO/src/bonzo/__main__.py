"""``python -m bonzo`` entry point (delegates to :mod:`bonzo.live.cli`)."""

from __future__ import annotations

from .live.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
