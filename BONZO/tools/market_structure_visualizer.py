#!/usr/bin/env python
"""Standalone BONZO market-structure visualizer.

Examples
--------
Serve the interactive dashboard (default last 500 candles):

    .\\.venv\\Scripts\\python.exe BONZO/tools/market_structure_visualizer.py

Open a specific UTC range:

    .\\.venv\\Scripts\\python.exe BONZO/tools/market_structure_visualizer.py ^
        --start "2024-04-12 08:00" --end "2024-04-12 20:00"

Write a standalone HTML chart without starting a server:

    .\\.venv\\Scripts\\python.exe BONZO/tools/market_structure_visualizer.py ^
        --export reports/my_chart.html --last 500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "BONZO" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bonzo.visualization.data import (  # noqa: E402
    MAX_WINDOW_BARS,
    MarketStructureStore,
)
from bonzo.visualization.figures import (  # noqa: E402
    PLOTLY_CONFIG,
    FigureOptions,
    build_figure,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive/static inspection of BONZO XAUUSD M5 market structure."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Dash bind host")
    parser.add_argument("--port", type=int, default=8050, help="Dash port")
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


def _resolve_window(store: MarketStructureStore, args: argparse.Namespace):
    if args.start or args.end:
        if not (args.start and args.end):
            raise SystemExit("--start and --end must be supplied together")
        return store.query_window(args.start, args.end)
    return store.query_last_n(args.last)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    store = MarketStructureStore()
    window = _resolve_window(store, args)

    print(
        f"Dataset: {store.total_rows:,} candles, {store.available_start.isoformat()} "
        f"to {store.available_end.isoformat()}"
    )
    print(
        f"Window: {window.start.isoformat()} to {window.end.isoformat()} "
        f"({window.bar_count:,} candles, {window.event_count:,} confirmed swings)"
    )

    if args.export:
        output = Path(args.export)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure = build_figure(window, FigureOptions(), title=args.title)
        figure.write_html(
            str(output),
            include_plotlyjs="directory",
            config=PLOTLY_CONFIG,
            full_html=True,
        )
        print(f"Wrote {output.resolve()}")
        return 0

    # Import Dash only when serving so the query/export layer works without it.
    from bonzo.visualization.app import create_app

    app = create_app(store, initial_window=window)
    print(f"Open http://{args.host}:{args.port} (Ctrl+C to stop)")
    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
