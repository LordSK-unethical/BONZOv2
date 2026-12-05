#!/usr/bin/env python
"""Run the BONZO four-class structural-leg prediction experiment.

Examples
--------
Preflight only (labels, causal features, leakage audit, example charts):

    python BONZO/training/scripts/run_structural_leg_training.py \
        --preflight-only --output-root /tmp/opencode/structural_preflight

Full experiment in a new timestamped directory:

    python BONZO/training/scripts/run_structural_leg_training.py

Quick smoke run (never a real result):

    python BONZO/training/scripts/run_structural_leg_training.py \
        --limit-rows 50000 --output-root /tmp/opencode/structural_smoke
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "BONZO" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bonzo.structural.config import StructuralConfig  # noqa: E402
from bonzo.structural.data import StructuralPaths  # noqa: E402
from bonzo.structural.pipeline import (  # noqa: E402
    create_experiment_dir,
    run_structural_experiment,
)


def _default_paths() -> tuple[Path, Path, Path]:
    source = REPO_ROOT / "xauusd_dataset" / "processed" / "xauusd_m5.parquet"
    atr = (
        REPO_ROOT
        / "BONZO"
        / "data"
        / "processed"
        / "market_structure"
        / "xauusd_m5_market_structure.parquet"
    )
    raw = (
        REPO_ROOT
        / "BONZO"
        / "data"
        / "processed"
        / "market_structure"
        / "pivot_2l2r"
        / "raw_pivots.parquet"
    )
    return source, atr, raw


def _parser() -> argparse.ArgumentParser:
    source, atr, raw = _default_paths()
    parser = argparse.ArgumentParser(
        description="Four-class BONZO structural-leg Random Forest experiment."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="optional JSON StructuralConfig",
    )
    parser.add_argument("--source", default=str(source), help="source OHLCV parquet")
    parser.add_argument("--atr", default=str(atr), help="ATR-enriched parquet")
    parser.add_argument("--raw-pivots", default=str(raw), help="raw 2L/2R pivots parquet")
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "BONZO" / "training" / "experiments"),
        help="directory that receives timestamped experiments",
    )
    parser.add_argument("--experiment-name", default=None, help="override name")
    parser.add_argument("--seed", type=int, default=None, help="override random seed")
    parser.add_argument(
        "--limit-rows",
        type=int,
        default=None,
        help="use only the first N rows (smoke tests only; not a real result)",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="build labels/features, audit leakage and stop before training",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="skip PNG generation",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = (
        StructuralConfig.load(args.config)
        if args.config
        else StructuralConfig()
    )
    if args.experiment_name:
        config = replace(config, experiment_name=args.experiment_name)
    if args.seed is not None:
        config = replace(
            config,
            random_state=int(args.seed),
            model=replace(
                config.model, random_state=int(args.seed)
            ),
        )

    output_dir = create_experiment_dir(
        args.output_root, config.experiment_name, config.random_state
    )
    paths = StructuralPaths(
        source=Path(args.source),
        atr=Path(args.atr),
        raw_pivots=Path(args.raw_pivots),
        output_dir=output_dir,
    )
    print(f"Experiment directory: {output_dir}", flush=True)
    result = run_structural_experiment(
        paths,
        config,
        limit_rows=args.limit_rows,
        preflight_only=args.preflight_only,
        skip_plots=args.skip_plots,
    )
    print(f"Completed: {result.experiment_dir}", flush=True)
    if result.evaluation:
        test = result.evaluation["random_forest"]["test"]
        print(
            "Test accuracy={:.4f} balanced_accuracy={:.4f} macro_f1={:.4f} "
            "log_loss={:.4f} brier={:.4f}".format(
                test["accuracy"],
                test["balanced_accuracy"],
                test["macro_f1"],
                test["log_loss"],
                test["multiclass_brier"],
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
