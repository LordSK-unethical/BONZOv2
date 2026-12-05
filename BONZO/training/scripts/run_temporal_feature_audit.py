#!/usr/bin/env python3
"""BONZO temporal / feature / calibration / statistical audit CLI.

This is the dedicated, reproducible entry point for the Phase 2 audit.  It is
read-only with respect to the trained model: it loads the saved baseline
artefacts, reconstructs the causal feature matrix from the source artefacts,
verifies the reconstruction against the saved predictions, and writes a new
unique experiment directory.

Example (auto-discovers the latest baseline and ablation runs)::

    python BONZO/training/scripts/run_temporal_feature_audit.py

Example (explicit paths)::

    python BONZO/training/scripts/run_temporal_feature_audit.py \\
        --baseline-dir BONZO/training/experiments/bonzo_rf_binary_baseline_... \\
        --ablation-dir BONZO/training/experiments/bonzo_feature_ablation_...
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path

SCRIPT = Path(__file__).resolve()
REPO_ROOT = SCRIPT.parents[3]
SRC = REPO_ROOT / "BONZO" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

EXPERIMENTS = REPO_ROOT / "BONZO" / "training" / "experiments"
DEFAULT_SOURCE = REPO_ROOT / "xauusd_dataset" / "processed" / "xauusd_m5.parquet"
DEFAULT_ATR = (
    REPO_ROOT
    / "BONZO"
    / "data"
    / "processed"
    / "market_structure"
    / "xauusd_m5_market_structure.parquet"
)
DEFAULT_PIVOT = (
    REPO_ROOT
    / "BONZO"
    / "data"
    / "processed"
    / "market_structure"
    / "pivot_2l2r"
    / "pivot_structure.parquet"
)
DEFAULT_RAW_PIVOTS = (
    REPO_ROOT
    / "BONZO"
    / "data"
    / "processed"
    / "market_structure"
    / "pivot_2l2r"
    / "raw_pivots.parquet"
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run the BONZO Phase 2 temporal/feature/calibration/statistical audit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--baseline-dir", default=None, help="Baseline experiment directory. Default: latest completed baseline.")
    p.add_argument("--ablation-dir", default=None, help="Ablation experiment directory. Default: latest completed ablation.")
    p.add_argument("--source", default=str(DEFAULT_SOURCE), help="Source OHLCV parquet.")
    p.add_argument("--atr", default=str(DEFAULT_ATR), help="ATR market-structure parquet.")
    p.add_argument("--pivot", default=str(DEFAULT_PIVOT), help="Pivot structure parquet.")
    p.add_argument("--raw-pivots", default=str(DEFAULT_RAW_PIVOTS), help="Raw pivot parquet for the leakage diagnostic.")
    p.add_argument(
        "--output-root",
        default=str(EXPERIMENTS),
        help="Root under which a new unique audit directory is created.",
    )
    p.add_argument("--bootstrap-iterations", type=int, default=2000, help="Moving-block bootstrap iterations (>= 2000).")
    p.add_argument("--block-len-bars", type=int, default=288, help="Bootstrap block length in M5 bars (288 = one day).")
    p.add_argument("--permutation-sample-size", type=int, default=12000, help="Validation rows for permutation importance.")
    p.add_argument("--permutation-repeats", type=int, default=5, help="Permutation repeats.")
    p.add_argument("--correlation-sample-size", type=int, default=60000, help="Rows for correlation analysis.")
    p.add_argument("--drift-sample-size", type=int, default=200000, help="Rows per split for drift/PSI analysis.")
    p.add_argument("--cpu-threads", type=int, default=None, help="Parallel workers for the block bootstrap.")
    p.add_argument("--seed", type=int, default=20261205, help="Deterministic audit seed.")
    p.add_argument("--skip-plots", action="store_true", help="Skip PNG plot generation.")
    p.add_argument("--quiet", action="store_true", help="Reduce console output.")
    return p


def _latest_baseline() -> Path | None:
    candidates = []
    for path in EXPERIMENTS.glob("bonzo_rf_binary_baseline_*"):
        if (
            (path / "predictions.parquet").is_file()
            and (path / "models" / "random_forest.joblib").is_file()
            and (path / "feature_schema.json").is_file()
            and (path / "split_statistics.json").is_file()
        ):
            candidates.append(path)
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _latest_ablation() -> Path | None:
    candidates = []
    for path in EXPERIMENTS.glob("bonzo_feature_ablation_*"):
        if (
            (path / "statistical_comparisons.json").is_file()
            and (path / "checksums.sha256").is_file()
        ):
            candidates.append(path)
    # Prefer a completed run (checksums present); ignore *_backup by name unless nothing else.
    preferred = [p for p in candidates if "backup" not in p.name.lower()]
    pool = preferred or candidates
    return max(pool, key=lambda p: p.stat().st_mtime) if pool else None


def _validate(args: argparse.Namespace) -> tuple[Path, Path, list[str]]:
    errors: list[str] = []
    baseline = Path(args.baseline_dir) if args.baseline_dir else _latest_baseline()
    ablation = Path(args.ablation_dir) if args.ablation_dir else _latest_ablation()
    if baseline is None:
        errors.append("No baseline experiment found; pass --baseline-dir.")
    elif not baseline.is_dir():
        errors.append(f"Baseline directory not found: {baseline}")
    if ablation is None:
        errors.append("No completed ablation experiment found; pass --ablation-dir.")
    elif not (ablation / "statistical_comparisons.json").is_file():
        errors.append(f"Ablation statistical comparisons not found in {ablation}")
    for label, path in (
        ("source", Path(args.source)),
        ("atr", Path(args.atr)),
        ("pivot", Path(args.pivot)),
        ("raw pivots", Path(args.raw_pivots)),
    ):
        if not path.is_file():
            errors.append(f"{label} parquet not found: {path}")
    if args.bootstrap_iterations < 2000:
        errors.append("--bootstrap-iterations must be >= 2000 (audit requirement).")
    if args.block_len_bars < 1:
        errors.append("--block-len-bars must be >= 1.")
    if args.permutation_repeats < 1:
        errors.append("--permutation-repeats must be >= 1.")
    return baseline or Path("."), ablation or Path("."), errors


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    baseline, ablation, errors = _validate(args)
    if errors:
        for error in errors:
            print(f"Argument error: {error}", file=sys.stderr)
        return 2

    logger = logging.getLogger("bonzo.audit")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    list_handler = _ListHandler()
    list_handler.setFormatter(formatter)
    logger.addHandler(list_handler)
    if not args.quiet:
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(formatter)
        logger.addHandler(stream)

    from bonzo.training.audit import run_audit

    try:
        result = run_audit(
            baseline_dir=baseline,
            ablation_dir=ablation,
            source=Path(args.source),
            atr=Path(args.atr),
            pivot=Path(args.pivot),
            raw_pivots=Path(args.raw_pivots),
            output_root=Path(args.output_root),
            bootstrap_iterations=int(args.bootstrap_iterations),
            block_len_bars=int(args.block_len_bars),
            permutation_sample_size=int(args.permutation_sample_size),
            permutation_repeats=int(args.permutation_repeats),
            correlation_sample_size=int(args.correlation_sample_size),
            drift_sample_size=int(args.drift_sample_size),
            n_jobs=args.cpu_threads,
            seed=int(args.seed),
            make_plots=not args.skip_plots,
            logger=logger,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nAudit failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1

    output_dir = Path(result["output_dir"])
    log_path = output_dir / "execution_log.txt"
    log_path.write_text("\n".join(list_handler.lines) + "\n", encoding="utf-8")

    import hashlib

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    checksums = output_dir / "checksums.sha256"
    if checksums.is_file():
        with checksums.open("a", encoding="utf-8") as handle:
            handle.write(f"{sha256(log_path)}  execution_log.txt\n")

    leakage = result["leakage"]
    delay = leakage["delay_statistics"]
    print()
    print(f"Audit output: {output_dir}")
    print(f"Elapsed: {result['elapsed_seconds']:.1f}s")
    print(
        "Look-ahead leak: "
        f"{delay['published_before_resolution']}/{delay['accepted_points']} accepted pivots "
        f"published before resolution (median delay {delay['delay_bars_median']:.1f} bars)"
    )
    print(
        "Contaminated rows: "
        f"validation {leakage['rows_any_contaminated_feature_differs'].get('validation'):.2%}, "
        f"test {leakage['rows_any_contaminated_feature_differs'].get('test'):.2%}"
    )
    print(f"Holm correction available: {result['holm_available']}")
    print(f"Plots: {result['plots']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
