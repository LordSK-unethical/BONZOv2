#!/usr/bin/env python
"""Standalone BONZO Fractal / Pivot (2L/2R) visualizer.

Examples
--------
Serve the interactive dashboard (default last 500 candles):

    .\\.venv\\Scripts\\python.exe BONZO/tools/pivot_structure_visualizer.py

Open a specific UTC range:

    .\\.venv\\Scripts\\python.exe BONZO/tools/pivot_structure_visualizer.py ^
        --start "2024-04-12 08:00" --end "2024-04-12 20:00"

Export a standalone interactive HTML chart without starting a server:

    .\\.venv\\Scripts\\python.exe BONZO/tools/pivot_structure_visualizer.py ^
        --export BONZO/reports/pivot_visualization_examples/pivot_500.html --last 500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "BONZO" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bonzo.pivot_visualization.data import (  # noqa: E402
    MAX_WINDOW_BARS,
    PivotStructureStore,
)
from bonzo.pivot_visualization.figures import (  # noqa: E402
    PLOTLY_CONFIG,
    FigureOptions,
    build_figure,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Interactive/static inspection of BONZO XAUUSD M5 Fractal 2L/2R pivots."
        )
    )
    parser.add_argument("--host", default="127.0.0.1", help="Dash bind host")
    parser.add_argument("--port", type=int, default=8060, help="Dash port")
    parser.add_argument("--debug", action="store_true", help="enable Dash debug mode")
    parser.add_argument(
        "--last",
        type=int,
        default=500,
        help=f"number of most recent candles (default 500, max {MAX_WINDOW_BARS})",
    )
    parser.add_argument("--start", default=None, help="UTC start timestamp")
    parser.add_argument("--end", default=None, help="UTC end timestamp")
    parser.add_argument(
        "--export",
        default=None,
        metavar="HTML",
        help="write a standalone interactive HTML chart and exit",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="optional chart title (used with --export)",
    )
    return parser


def _resolve_window(store: PivotStructureStore, args: argparse.Namespace):
    if args.start or args.end:
        if not (args.start and args.end):
            raise SystemExit("--start and --end must be supplied together")
        return store.query_window(args.start, args.end)
    return store.query_last_n(args.last)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    store = PivotStructureStore()
    window = _resolve_window(store, args)

    print(
        f"Dataset: {store.total_rows:,} candles, {store.available_start.isoformat()} "
        f"to {store.available_end.isoformat()}"
    )
    print(
        f"Window: {window.start.isoformat()} to {window.end.isoformat()} "
        f"({window.bar_count:,} candles, {window.pivot_count:,} raw pivots, "
        f"{window.accepted_count:,} accepted)"
    )

    if args.export:
        output = Path(args.export)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure = build_figure(window, FigureOptions(), title=args.title)
        figure.write_html(
            str(output),
            include_plotlyjs=True,
            config=PLOTLY_CONFIG,
            full_html=True,
        )
        print(f"Wrote {output.resolve()}")
        return 0

    from bonzo.pivot_visualization.app import create_app

    app = create_app(store, initial_window=window)
    print(f"Open http://{args.host}:{args.port} (Ctrl+C to stop)")
    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
