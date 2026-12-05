#!/usr/bin/env python3
"""BONZO Feature Ablation Experiment CLI.

Runs controlled feature-ablation experiments (A-G) where ONLY selected feature
families differ. Labels, splits, model config, seed, and evaluation are held
constant and verified against a baseline experiment.

Example:
    python BONZO/training/scripts/run_ablation.py \
        --experiment-dir BONZO/training/experiments/bonzo_rf_binary_baseline_20261204T164136Z_42
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve()
REPO_ROOT = SCRIPT.parents[3]
SRC = REPO_ROOT / "BONZO" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run BONZO feature-ablation experiments (controlled, sequential).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--experiment-dir",
        required=True,
        help="Original baseline experiment directory (source of truth for config/splits/features).",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Default: BONZO/training/experiments/bonzo_feature_ablation_<timestamp>/",
    )
    p.add_argument(
        "--experiments",
        default=None,
        help="Comma-separated experiment IDs to run (default: all). Example: A,B,D",
    )
    p.add_argument("--resume", action="store_true", help="Resume a compatible interrupted run in --output-dir.")
    p.add_argument("--force", action="store_true", help="Start a fresh run (uses a new output dir if target exists).")
    p.add_argument("--cpu-threads", type=int, default=None, help="CPU thread limit for RandomForest (n_jobs override).")
    p.add_argument(
        "--permutation-importance",
        action="store_true",
        help="Compute permutation importance on validation data (slower).",
    )
    p.add_argument("--bootstrap-iterations", type=int, default=2000, help="Bootstrap iterations for paired CIs.")
    p.add_argument("--min-group-rows", type=int, default=500, help="Minimum rows for regime-analysis group reporting.")
    p.add_argument("--limit-rows", type=int, default=None, help="DEBUG/SMOKE ONLY: use first N rows (breaks baseline identity checks).")
    p.add_argument("--source", default=None, help="Override source parquet path.")
    p.add_argument("--atr", default=None, help="Override ATR parquet path.")
    p.add_argument("--pivot", default=None, help="Override pivot parquet path.")
    p.add_argument("--quiet", action="store_true", help="Minimal terminal output.")
    p.add_argument("--no-color", action="store_true", help="Disable terminal colors.")
    return p


def _validate_args(args: argparse.Namespace) -> list[str]:
    errors = []
    if args.resume and not args.output_dir:
        errors.append("--resume requires --output-dir pointing to the interrupted run.")
    if args.resume and args.force:
        errors.append("--resume and --force cannot be used together.")
    if args.cpu_threads is not None and args.cpu_threads < 1:
        errors.append("--cpu-threads must be >= 1")
    if args.bootstrap_iterations < 100:
        errors.append("--bootstrap-iterations must be >= 100")
    if args.min_group_rows < 1:
        errors.append("--min-group-rows must be >= 1")
    if args.limit_rows is not None and args.limit_rows < 1000:
        errors.append("--limit-rows must be >= 1000 when set")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    console = Console(no_color=bool(args.no_color), quiet=False)

    errors = _validate_args(args)
    if errors:
        for e in errors:
            console.print(f"[red]Argument error:[/red] {e}")
        return 2

    exp_dir = Path(args.experiment_dir)
    if not exp_dir.exists():
        console.print(f"[red]Baseline experiment dir not found:[/red] {exp_dir}")
        return 2

    # Default output dir
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        from datetime import datetime
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = REPO_ROOT / "BONZO" / "training" / "experiments" / f"bonzo_feature_ablation_{stamp}"

    selected = [s.strip().upper() for s in args.experiments.split(",") if s.strip()] if args.experiments else None

    if not args.quiet:
        console.print(Panel.fit(
            Text.assemble(
                ("BONZO FEATURE ABLATION ENGINE\n", "bold cyan"),
                ("Controlled experiments A-G • identical labels/splits/params • feature families only differ", "dim"),
            ),
            border_style="cyan",
        ))
        t = Table(show_header=False, box=None)
        t.add_column("k", style="dim", width=24)
        t.add_column("v")
        t.add_row("Baseline experiment", str(exp_dir))
        t.add_row("Output dir", str(out_dir))
        t.add_row("Experiments", ",".join(selected) if selected else "A,B,C,D,E,F,G (all)")
        t.add_row("Resume", str(bool(args.resume)))
        t.add_row("CPU threads", str(args.cpu_threads) if args.cpu_threads is not None else "model default")
        t.add_row("Permutation importance", str(bool(args.permutation_importance)))
        t.add_row("Bootstrap iterations", str(args.bootstrap_iterations))
        t.add_row("Limit rows", str(args.limit_rows) if args.limit_rows else "none (full run)")
        console.print(t)
        console.print()

    from bonzo.training.ablation import run_ablation

    try:
        result = run_ablation(
            baseline_dir=exp_dir,
            output_dir=out_dir,
            experiments=selected,
            source=Path(args.source) if args.source else None,
            atr=Path(args.atr) if args.atr else None,
            pivot=Path(args.pivot) if args.pivot else None,
            resume=bool(args.resume),
            force=bool(args.force),
            cpu_threads=args.cpu_threads,
            permutation_importance=bool(args.permutation_importance),
            bootstrap_iterations=int(args.bootstrap_iterations),
            min_group_rows=int(args.min_group_rows),
            limit_rows=args.limit_rows,
            console=console,
            quiet=bool(args.quiet),
        )
    except KeyboardInterrupt:
        console.print("\n[red]Interrupted.[/red] Use --resume --output-dir <same dir> to continue.")
        return 130
    except Exception as e:
        console.print(f"\n[bold red]Ablation failed:[/bold red] {e}")
        if os.environ.get("BONZO_DEBUG"):
            raise
        return 1

    if not args.quiet:
        console.print(f"\n[green]Done.[/green] Output: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
