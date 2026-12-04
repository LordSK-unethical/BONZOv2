#!/usr/bin/env python
"""Run one BONZO binary Random Forest experiment.

Examples
--------
Full run using the local processed artefacts:

    .\\.venv\\Scripts\\python.exe BONZO/training/scripts/run_training.py

Quick local smoke run (never a real result):

    .\\.venv\\Scripts\\python.exe BONZO/training/scripts/run_training.py ^
        --config BONZO/training/configs/smoke_test.json --limit-rows 50000

Google Colab uses the same module through the notebook or directly:

    !python BONZO/training/scripts/run_training.py \\
        --source /content/data/xauusd_m5.parquet \\
        --atr /content/data/xauusd_m5_market_structure.parquet \\
        --pivot /content/data/pivot_2l2r/pivot_structure.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "BONZO" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bonzo.training.config import DataPaths, TrainingConfig  # noqa: E402
from bonzo.training.pipeline import (  # noqa: E402
    create_experiment_dir,
    run_training,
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
    pivot = (
        REPO_ROOT
        / "BONZO"
        / "data"
        / "processed"
        / "market_structure"
        / "pivot_2l2r"
        / "pivot_structure.parquet"
    )
    return source, atr, pivot


def _parser() -> argparse.ArgumentParser:
    source, atr, pivot = _default_paths()
    parser = argparse.ArgumentParser(
        description="Train and evaluate the BONZO BUY/SELL Random Forest."
    )
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "BONZO" / "training" / "configs" / "baseline_random_forest.json"),
        help="JSON training configuration",
    )
    parser.add_argument("--source", default=str(source), help="source OHLCV parquet")
    parser.add_argument("--atr", default=str(atr), help="ATR-enriched parquet")
    parser.add_argument("--pivot", default=str(pivot), help="pivot_structure parquet")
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
        "--skip-permutation",
        action="store_true",
        help="skip permutation importance to save time",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = TrainingConfig.load(args.config)
    if args.experiment_name:
        config = replace(config, experiment_name=args.experiment_name)
    if args.seed is not None:
        config = replace(
            config,
            random_state=int(args.seed),
            model=replace(config.model, random_state=int(args.seed)),
        )

    paths = DataPaths(
        source=Path(args.source),
        atr=Path(args.atr),
        pivot=Path(args.pivot),
        output_dir=create_experiment_dir(
            args.output_root, config.experiment_name, config.random_state
        ),
    )
    print(f"Experiment directory: {paths.output_dir}")
    result = run_training(
        paths,
        config,
        limit_rows=args.limit_rows,
        skip_permutation=args.skip_permutation,
    )
    summary = {
        "experiment_dir": str(result.experiment_dir),
        "train_rows": result.metrics["random_forest"]["validation"]["overall"]["rows"],
        "feature_count": len(result.feature_importance),
        "random_forest_validation": {
            "accuracy": result.metrics["random_forest"]["validation"]["overall"]["accuracy"],
            "macro_f1": result.metrics["random_forest"]["validation"]["overall"]["macro_f1"],
            "roc_auc": result.metrics["random_forest"]["validation"]["overall"]["roc_auc"],
        },
        "random_forest_test": {
            "accuracy": result.metrics["random_forest"]["test"]["overall"]["accuracy"],
            "macro_f1": result.metrics["random_forest"]["test"]["overall"]["macro_f1"],
            "roc_auc": result.metrics["random_forest"]["test"]["overall"]["roc_auc"],
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
