#!/usr/bin/env python3
"""Local BONZO training launcher (no git/Colab steps).

Runs the binary BUY/SELL Random Forest training pipeline on this machine with a
pretty CLI and an overall progress bar. Designed to be run manually:

    python3 BONZO/training/scripts/train_local.py
    python3 BONZO/training/scripts/train_local.py --smoke
    python3 BONZO/training/scripts/train_local.py --skip-permutation

The script never clones/pulls a repo or touches git. It only reads local data
artefacts and writes a new experiment directory under BONZO/training/experiments/.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shutil
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Bootstrap import path (works no matter where the script is launched from)
# ---------------------------------------------------------------------------
SCRIPT = Path(__file__).resolve()
REPO_ROOT = SCRIPT.parents[3]  # .../AI Trading
SRC = REPO_ROOT / "BONZO" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

console = Console()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hr_bytes(n: int | float | None) -> str:
    if n is None:
        return "?"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _cpu_name() -> str:
    # Linux-friendly best effort
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _mem_total() -> int | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                # kB
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    return None


def _fmt_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _check_deps() -> list[str]:
    missing = []
    for mod in ("numpy", "pandas", "pyarrow", "sklearn", "joblib"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    return missing


def _default_paths() -> dict[str, Path]:
    return {
        "source": REPO_ROOT / "xauusd_dataset" / "processed" / "xauusd_m5.parquet",
        "atr": REPO_ROOT
        / "BONZO"
        / "data"
        / "processed"
        / "market_structure"
        / "xauusd_m5_market_structure.parquet",
        "pivot": REPO_ROOT
        / "BONZO"
        / "data"
        / "processed"
        / "market_structure"
        / "pivot_2l2r"
        / "pivot_structure.parquet",
    }


def _banner() -> None:
    title = Text("BONZO  •  Local Training", style="bold cyan")
    subtitle = Text("Binary BUY/SELL Random Forest  |  CPU-only  |  no git/Colab steps", style="dim")
    console.print(Panel.fit(Text.assemble(title, "\n", subtitle), border_style="cyan", padding=(1, 4)))


def _system_table() -> Table:
    t = Table(box=box.SIMPLE_HEAVY, show_header=False, pad_edge=False)
    t.add_column("k", style="dim", width=18)
    t.add_column("v")
    t.add_row("Host", platform.node() or "?")
    t.add_row("OS", f"{platform.system()} {platform.release()} ({platform.machine()})")
    t.add_row("Python", sys.version.split()[0])
    t.add_row("CPU", _cpu_name())
    t.add_row("Cores (logical)", str(os.cpu_count() or "?"))
    mem = _mem_total()
    t.add_row("RAM total", _hr_bytes(mem) if mem else "?")
    try:
        import sklearn, pandas, pyarrow, joblib, numpy  # type: ignore
        t.add_row("numpy", numpy.__version__)
        t.add_row("pandas", pandas.__version__)
        t.add_row("pyarrow", pyarrow.__version__)
        t.add_row("scikit-learn", sklearn.__version__)
        t.add_row("joblib", joblib.__version__)
    except Exception:
        pass
    return t


def _config_table(config, paths, args) -> Table:
    t = Table(box=box.SIMPLE_HEAVY, show_header=False, pad_edge=False)
    t.add_column("k", style="dim", width=22)
    t.add_column("v")
    t.add_row("Config", str(args.config))
    t.add_row("Experiment name", config.experiment_name)
    t.add_row("Seed", str(config.random_state))
    t.add_row("Source", str(paths["source"]))
    t.add_row("ATR artefact", str(paths["atr"]))
    t.add_row("Pivot artefact", str(paths["pivot"]))
    t.add_row("Output root", str(args.output_root))
    rf = config.model.random_forest
    t.add_row("RF trees", str(rf.n_estimators))
    t.add_row("RF max_depth", str(rf.max_depth))
    t.add_row("RF min_samples_leaf", str(rf.min_samples_leaf))
    t.add_row("RF max_samples", str(rf.max_samples))
    t.add_row("RF n_jobs", str(rf.n_jobs))
    t.add_row("Label horizon", f"{config.labels.horizon} bars")
    t.add_row("Limit rows", str(args.limit_rows) if args.limit_rows else "none (full run)")
    t.add_row("Permutation importance", "skip" if args.skip_permutation else "yes")
    return t


def _parse_args() -> argparse.Namespace:
    defaults = _default_paths()
    p = argparse.ArgumentParser(
        description="Run BONZO binary RF training locally (no git/Colab).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config",
        default=str(REPO_ROOT / "BONZO" / "training" / "configs" / "baseline_random_forest.json"),
        help="Path to training config JSON.",
    )
    p.add_argument("--source", default=str(defaults["source"]), help="Source OHLCV parquet.")
    p.add_argument("--atr", default=str(defaults["atr"]), help="ATR-enriched parquet.")
    p.add_argument("--pivot", default=str(defaults["pivot"]), help="Pivot structure parquet.")
    p.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "BONZO" / "training" / "experiments"),
        help="Directory where timestamped experiment folders are created.",
    )
    p.add_argument("--experiment-name", default=None, help="Override experiment name.")
    p.add_argument("--seed", type=int, default=None, help="Override random seed.")
    p.add_argument(
        "--limit-rows",
        type=int,
        default=None,
        help="Use only first N rows (smoke/debug only, NOT a real result).",
    )
    p.add_argument(
        "--skip-permutation",
        action="store_true",
        help="Skip permutation importance (faster).",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Quick smoke run: uses smoke_test.json + 50000 rows + skip permutation.",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="Do not ask for confirmation before starting.",
    )
    return p.parse_args()


def _load_config(args: argparse.Namespace):
    from bonzo.training.config import TrainingConfig

    config_path = Path(args.config)
    if args.smoke:
        smoke = REPO_ROOT / "BONZO" / "training" / "configs" / "smoke_test.json"
        if str(config_path) == str(REPO_ROOT / "BONZO" / "training" / "configs" / "baseline_random_forest.json"):
            config_path = smoke
        if args.limit_rows is None:
            args.limit_rows = 50000
        args.skip_permutation = True

    config = TrainingConfig.load(config_path)
    if args.experiment_name:
        config = replace(config, experiment_name=args.experiment_name)
    if args.seed is not None:
        config = replace(
            config,
            random_state=int(args.seed),
            model=replace(config.model, random_state=int(args.seed)),
        )
    # keep the actual config path used (for display)
    args.config = str(config_path)
    return config


# ---------------------------------------------------------------------------
# Staged runner (mirrors pipeline.run_training but with progress UI)
# ---------------------------------------------------------------------------

STAGES = [
    "Load & validate data",
    "Build features",
    "Build labels",
    "Split (chronological/purged)",
    "Train Random Forest",
    "Train Logistic Regression baseline",
    "Evaluate models",
    "Permutation importance",
    "Write artifacts & report",
]


def _run(args: argparse.Namespace) -> int:
    # deferred heavy imports (so --help works even without deps)
    missing = _check_deps()
    if missing:
        console.print(f"[bold red]Missing Python packages:[/bold red] {', '.join(missing)}")
        console.print("Install them into your environment, e.g.:")
        console.print("  pip install numpy pandas pyarrow scikit-learn joblib rich")
        return 2

    import numpy as np
    import pandas as pd

    from bonzo.training.config import DataPaths
    from bonzo.training.data import dataset_statistics, load_training_frame
    from bonzo.training.evaluation import (
        evaluate_model,
        majority_metrics,
        session_labels,
        volatility_regimes,
        volatility_thresholds,
    )
    from bonzo.training.features import BUY, LABELS, SELL, build_features
    from bonzo.training.labels import build_labels
    from bonzo.training.models import (
        MODEL_LOGISTIC_REGRESSION,
        MODEL_MAJORITY,
        MODEL_RANDOM_FOREST,
        MajorityBaseline,
        build_logistic_regression_pipeline,
        build_random_forest_pipeline,
        fit_model,
        model_metadata,
        permutation_importance_report,
        predict_binary,
        random_forest_importance,
        save_model,
        write_json,
    )
    from bonzo.training.pipeline import (
        _configure_logging,
        _metrics_table,
        _reproducibility,
        _status_by_split,
        _write_report,
        create_experiment_dir,
    )
    from bonzo.training.splits import PURGED, TEST, TRAIN, UNLABELED, VALIDATION, assign_chronological_splits

    config = _load_config(args)
    paths = {
        "source": Path(args.source),
        "atr": Path(args.atr),
        "pivot": Path(args.pivot),
    }

    _banner()

    # system + config panels
    console.print(Panel(_system_table(), title="[bold]System[/bold]", border_style="blue"))
    console.print(Panel(_config_table(config, paths, args), title="[bold]Run configuration[/bold]", border_style="blue"))

    # preflight: check files exist
    missing_files = [f"{k}: {v}" for k, v in paths.items() if not Path(v).exists()]
    if missing_files:
        console.print("[bold red]Missing input file(s):[/bold red]")
        for m in missing_files:
            console.print(f"  - {m}")
        return 2

    # size info
    size_table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    size_table.add_column("Input")
    size_table.add_column("Size", justify="right")
    for k, v in paths.items():
        try:
            size_table.add_row(str(v.name), _hr_bytes(Path(v).stat().st_size))
        except Exception:
            size_table.add_row(str(v.name), "?")
    console.print(Panel(size_table, title="[bold]Input files[/bold]", border_style="blue"))

    if not args.yes:
        console.print("[yellow]This will train locally using CPU and write an experiment folder.[/yellow]")
        console.print("[dim]No git clone/pull, no Colab steps, no data download.[/dim]")
        try:
            answer = console.input("[bold]Start training?[/bold] [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[red]Aborted.[/red]")
            return 1
        if answer not in ("", "y", "yes"):
            console.print("[red]Aborted.[/red]")
            return 1

    from bonzo.training.config import DataPaths as _DataPaths

    data_paths = _DataPaths(
        source=paths["source"],
        atr=paths["atr"],
        pivot=paths["pivot"],
        output_dir=create_experiment_dir(args.output_root, config.experiment_name, config.random_state),
    )
    experiment_dir = Path(data_paths.output_dir)
    for subdir in ("models", "metrics", "calibration"):
        (experiment_dir / subdir).mkdir(parents=True, exist_ok=True)

    logger = _configure_logging(experiment_dir)
    # Keep logs in the experiment file, but don't spam the console (we have the progress UI).
    for h in list(logger.handlers):
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
            logger.removeHandler(h)
    # Also quiet noisy libs on console
    logging.getLogger().setLevel(logging.WARNING)
    logger.info("Starting experiment %s", config.experiment_name)
    started = time.perf_counter()

    console.print()
    console.print(f"[bold green]Experiment dir:[/bold green] {experiment_dir}")
    console.print()

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("• ETA"),
        TimeRemainingColumn(),
        console=console,
        expand=False,
    )

    # determine stages (skip permutation stage if requested)
    stages = list(STAGES)
    if args.skip_permutation:
        stages = [s for s in stages if s != "Permutation importance"]
    total = len(stages)

    stage_times: dict[str, float] = {}
    result_summary: dict[str, object] = {}

    def _mark(task_id, stage_name, t0):
        dt = time.perf_counter() - t0
        stage_times[stage_name] = dt
        progress.advance(task_id, 1)
        console.print(f"  [green]✓[/green] {stage_name} [dim]({_fmt_seconds(dt)})[/dim]")

    try:
        with progress:
            task_id = progress.add_task("Starting...", total=total)

            # 1. Load & validate
            stage = "Load & validate data"
            progress.update(task_id, description=stage)
            t0 = time.perf_counter()
            frame = load_training_frame(data_paths, expected_bar_minutes=config.labels.expected_bar_minutes)
            full_rows = len(frame)
            if args.limit_rows is not None:
                limit_rows = int(args.limit_rows)
                if limit_rows < 1:
                    raise ValueError("limit_rows must be >= 1")
                frame = frame.iloc[:limit_rows].copy()
                console.print(f"  [yellow]Note:[/yellow] limited to first {len(frame):,} of {full_rows:,} rows (smoke/debug only)")
            dataset = dataset_statistics(frame)
            dataset["full_source_rows"] = int(full_rows)
            dataset["rows_used"] = int(len(frame))
            console.print(f"  [dim]rows={len(frame):,}  coverage={dataset.get('first_timestamp')} -> {dataset.get('last_timestamp')}  gaps={dataset.get('gaps', 0):,}[/dim]")
            _mark(task_id, stage, t0)

            # 2. Features
            stage = "Build features"
            progress.update(task_id, description=stage)
            t0 = time.perf_counter()
            features = build_features(frame, config.features).astype(np.float32)
            feature_names = list(features.columns)
            mem_mb = float(features.memory_usage(deep=True).sum() / 1_048_576)
            console.print(f"  [dim]features={len(feature_names)}  matrix={mem_mb:.1f} MiB[/dim]")
            _mark(task_id, stage, t0)

            # 3. Labels
            stage = "Build labels"
            progress.update(task_id, description=stage)
            t0 = time.perf_counter()
            label_result = build_labels(frame, config.labels)
            labels = label_result.labels
            console.print(
                f"  [dim]resolved={label_result.statistics['resolved']:,}  "
                f"excluded={label_result.statistics['excluded']:,}  "
                f"BUY={label_result.statistics['class_counts'].get(BUY, 0):,}  "
                f"SELL={label_result.statistics['class_counts'].get(SELL, 0):,}[/dim]"
            )
            _mark(task_id, stage, t0)

            # 4. Split
            stage = "Split (chronological/purged)"
            progress.update(task_id, description=stage)
            t0 = time.perf_counter()
            meta = pd.DataFrame(
                {
                    "timestamp": frame["timestamp"].to_numpy(),
                    "meta_atr": pd.to_numeric(frame[config.labels.atr_column], errors="coerce").to_numpy(dtype=np.float64),
                    "meta_struct_trend": frame["struct_trend"].astype(str).to_numpy(),
                    "meta_atr_trend": frame["atr_trend"].astype(str).to_numpy() if "atr_trend" in frame else "",
                },
                index=frame.index,
            )
            work = pd.concat([features, labels, meta], axis=1)
            del features, labels, frame

            split_result = assign_chronological_splits(work, config.split, label_horizon=config.labels.horizon)
            work["split"] = split_result.split
            split_stats = dict(split_result.statistics)
            split_stats["exclusion_status_by_split"] = _status_by_split(work)

            train = work.loc[work["split"] == TRAIN]
            validation = work.loc[work["split"] == VALIDATION]
            test = work.loc[work["split"] == TEST]
            if train.empty or validation.empty or test.empty:
                raise RuntimeError("one or more splits are empty")

            X_train = train[feature_names]
            y_train = train["label"]
            X_validation = validation[feature_names]
            y_validation = validation["label"]
            X_test = test[feature_names]
            y_test = test["label"]
            console.print(f"  [dim]train={len(train):,}  validation={len(validation):,}  test={len(test):,}  purged={int((work['split']==PURGED).sum()):,}[/dim]")

            # sanity checks: fail loudly on broken data/labels (do not silently train on garbage)
            for split_name, y_split in (("train", y_train), ("validation", y_validation), ("test", y_test)):
                observed = set(pd.Series(y_split).dropna().astype(str).unique())
                if not observed.issubset(set(LABELS)):
                    raise ValueError(f"{split_name} split has unexpected labels: {sorted(observed - set(LABELS))}")
                if observed != set(LABELS):
                    console.print(f"  [yellow]Warning:[/yellow] {split_name} split contains only {sorted(observed)}; metrics/training may be degenerate.")
            if X_train.shape[1] != len(feature_names):
                raise ValueError("feature column mismatch in train split")
            nan_rates = X_train.isna().mean()
            bad_nan = nan_rates[nan_rates > 0.5]
            if not bad_nan.empty:
                console.print(f"  [yellow]Warning:[/yellow] {len(bad_nan)} features are >50% NaN in train (imputer will handle): {list(bad_nan.index[:8])}{'...' if len(bad_nan)>8 else ''}")

            atr_cutoffs = volatility_thresholds(train["meta_atr"])
            _mark(task_id, stage, t0)

            # 5. Train RF
            stage = "Train Random Forest"
            progress.update(task_id, description=stage)
            t0 = time.perf_counter()
            rf = build_random_forest_pipeline(config.model.random_forest, random_state=config.model.random_state)
            fit_model(rf, X_train, y_train)
            rf_validation = predict_binary(rf, X_validation, threshold=config.model.decision_threshold)
            rf_test = predict_binary(rf, X_test, threshold=config.model.decision_threshold)
            _mark(task_id, stage, t0)

            # 6. Train LR
            stage = "Train Logistic Regression baseline"
            progress.update(task_id, description=stage)
            t0 = time.perf_counter()
            lr = build_logistic_regression_pipeline(config.model)
            fit_model(lr, X_train, y_train)
            lr_validation = predict_binary(lr, X_validation, threshold=config.model.decision_threshold)
            lr_test = predict_binary(lr, X_test, threshold=config.model.decision_threshold)
            _mark(task_id, stage, t0)

            # 7. Evaluate
            stage = "Evaluate models"
            progress.update(task_id, description=stage)
            t0 = time.perf_counter()
            train_class_counts = {name: int((y_train == name).sum()) for name in LABELS}
            majority = MajorityBaseline(train_class_counts)
            majority_validation = np.full(len(validation), majority.probabilities[BUY], dtype=np.float64)
            majority_test = np.full(len(test), majority.probabilities[BUY], dtype=np.float64)

            metrics: dict[str, object] = {
                MODEL_RANDOM_FOREST: {
                    "validation": evaluate_model(y_validation, rf_validation["buy_probability"].to_numpy(), threshold=config.model.decision_threshold, bins=config.model.calibration_bins, atr=validation["meta_atr"], timestamps=validation["timestamp"], volatility_cutoffs=atr_cutoffs),
                    "test": evaluate_model(y_test, rf_test["buy_probability"].to_numpy(), threshold=config.model.decision_threshold, bins=config.model.calibration_bins, atr=test["meta_atr"], timestamps=test["timestamp"], volatility_cutoffs=atr_cutoffs),
                },
                MODEL_LOGISTIC_REGRESSION: {
                    "validation": evaluate_model(y_validation, lr_validation["buy_probability"].to_numpy(), threshold=config.model.decision_threshold, bins=config.model.calibration_bins, atr=validation["meta_atr"], timestamps=validation["timestamp"], volatility_cutoffs=atr_cutoffs),
                    "test": evaluate_model(y_test, lr_test["buy_probability"].to_numpy(), threshold=config.model.decision_threshold, bins=config.model.calibration_bins, atr=test["meta_atr"], timestamps=test["timestamp"], volatility_cutoffs=atr_cutoffs),
                },
                MODEL_MAJORITY: {
                    "validation": {
                        "overall": majority_metrics(y_validation, train_class_counts, threshold=config.model.decision_threshold, bins=config.model.calibration_bins),
                        "by_volatility_regime": {},
                        "by_session": {},
                    },
                    "test": {
                        "overall": majority_metrics(y_test, train_class_counts, threshold=config.model.decision_threshold, bins=config.model.calibration_bins),
                        "by_volatility_regime": {},
                        "by_session": {},
                    },
                },
            }
            # per-split class balance details (written separately; not mixed into model metrics)
            split_balance = {
                "train": {"BUY": int((y_train == BUY).sum()), "SELL": int((y_train == SELL).sum())},
                "validation": {"BUY": int((y_validation == BUY).sum()), "SELL": int((y_validation == SELL).sum())},
                "test": {"BUY": int((y_test == BUY).sum()), "SELL": int((y_test == SELL).sum())},
            }
            _mark(task_id, stage, t0)

            # 8. Permutation importance (optional)
            importance = random_forest_importance(rf, feature_names)
            if (not args.skip_permutation) and int(config.model.permutation_sample_size) > 0:
                stage = "Permutation importance"
                progress.update(task_id, description=stage)
                t0 = time.perf_counter()
                try:
                    perm = permutation_importance_report(
                        rf,
                        X_validation,
                        y_validation,
                        feature_names,
                        sample_size=config.model.permutation_sample_size,
                        repeats=config.model.permutation_repeats,
                        random_state=config.model.random_state,
                    )
                except Exception as perm_err:
                    # Attempted (not skipped) but failed; record the error and continue so other artifacts are still written.
                    console.print(f"  [yellow]Warning:[/yellow] permutation importance failed: {perm_err}")
                    logger.exception("Permutation importance failed")
                    perm = pd.DataFrame([{"feature": "__error__", "importance_mean": np.nan, "importance_std": np.nan, "error": str(perm_err)}])
                _mark(task_id, stage, t0)
            else:
                if args.skip_permutation:
                    console.print("  [dim]Permutation importance skipped (--skip-permutation).[/dim]")
                perm = pd.DataFrame(columns=["feature", "importance_mean", "importance_std"])

            # 9. Write artifacts
            stage = "Write artifacts & report"
            progress.update(task_id, description=stage)
            t0 = time.perf_counter()

            # predictions
            pred_cols = ["timestamp", "label", "split", "meta_atr", "meta_struct_trend"]
            def _pred_frame(part, rf_pred, lr_pred):
                out = part[pred_cols].copy()
                out["rf_buy_probability"] = rf_pred["buy_probability"].to_numpy()
                out["rf_prediction"] = rf_pred["prediction"].to_numpy()
                out["lr_buy_probability"] = lr_pred["buy_probability"].to_numpy()
                out["lr_prediction"] = lr_pred["prediction"].to_numpy()
                out["majority_buy_probability"] = float(majority.probabilities[BUY])
                out["majority_prediction"] = str(majority.majority)
                out["session"] = session_labels(out["timestamp"])
                out["volatility_regime"] = volatility_regimes(out["meta_atr"], atr_cutoffs)
                return out

            pred_val = _pred_frame(validation, rf_validation, lr_validation)
            pred_test = _pred_frame(test, rf_test, lr_test)
            pred_path = experiment_dir / "predictions.parquet"
            pd.concat([pred_val, pred_test], ignore_index=True).to_parquet(pred_path, index=False)

            # models
            rf_meta = model_metadata(MODEL_RANDOM_FOREST, config.model, feature_names)
            lr_meta = model_metadata(MODEL_LOGISTIC_REGRESSION, config.model, feature_names)
            save_model(experiment_dir / "models" / "random_forest.joblib", rf, feature_names, metadata=rf_meta, threshold=config.model.decision_threshold)
            save_model(experiment_dir / "models" / "logistic_regression.joblib", lr, feature_names, metadata=lr_meta, threshold=config.model.decision_threshold)

            # metrics / tables (names aligned with pipeline outputs)
            write_json(experiment_dir / "training_config.json", config.to_dict())
            write_json(experiment_dir / "config_used.json", config.to_dict())
            write_json(experiment_dir / "dataset_statistics.json", dataset)
            write_json(experiment_dir / "label_statistics.json", dict(label_result.statistics))
            write_json(experiment_dir / "label_distribution.json", dict(label_result.statistics))
            write_json(experiment_dir / "exclusion_statistics.json", {
                "status_counts": label_result.statistics.get("status_counts", {}),
                "class_counts": label_result.statistics.get("class_counts", {}),
                "by_split": split_stats.get("exclusion_status_by_split", {}),
            })
            write_json(experiment_dir / "split_statistics.json", split_stats)
            write_json(experiment_dir / "split_balance.json", split_balance)
            write_json(experiment_dir / "metrics.json", metrics)
            # per-split per-model metrics + comparison table
            table_rows = _metrics_table(metrics)
            write_json(experiment_dir / "metrics" / "comparison_table.json", table_rows)
            pd.DataFrame(table_rows).to_csv(experiment_dir / "metrics" / "metrics_table.csv", index=False)
            for model_name, splits_m in metrics.items():
                if not isinstance(splits_m, dict):
                    continue
                for split_name, bundle in splits_m.items():
                    if isinstance(bundle, dict) and "overall" in bundle:
                        write_json(experiment_dir / "metrics" / f"{split_name}_{model_name}.json", bundle)
            importance.to_csv(experiment_dir / "feature_importance.csv", index=False)
            if not perm.empty:
                perm.to_csv(experiment_dir / "permutation_importance.csv", index=False)
            # logistic coefficients
            try:
                coef = lr.named_steps["model"].coef_
                pd.DataFrame({"feature": feature_names, "coefficient": np.asarray(coef).reshape(-1)}).sort_values(
                    "coefficient", key=lambda v: v.abs(), ascending=False
                ).to_csv(experiment_dir / "logistic_coefficients.csv", index=False)
            except Exception:
                pass
            # calibration
            calibration = {}
            for model_name, splits_m in metrics.items():
                if not isinstance(splits_m, dict):
                    continue
                calibration[model_name] = {}
                for split_name, bundle in splits_m.items():
                    if isinstance(bundle, dict) and "overall" in bundle:
                        calibration[model_name][split_name] = bundle["overall"].get("calibration")
                        cal = bundle["overall"].get("calibration")
                        if isinstance(cal, list):
                            pd.DataFrame(cal).to_csv(experiment_dir / "calibration" / f"{model_name}_{split_name}_calibration.csv", index=False)
            write_json(experiment_dir / "calibration" / "calibration_report.json", calibration)
            # schema + reproducibility
            schema = {"feature_count": len(feature_names), "features": [str(f) for f in feature_names]}
            write_json(experiment_dir / "feature_schema.json", schema)
            model_meta = {
                "experiment_name": config.experiment_name,
                "models": {MODEL_RANDOM_FOREST: rf_meta, MODEL_LOGISTIC_REGRESSION: lr_meta},
                "train_class_counts": train_class_counts,
                "split_rows": {"train": int(len(train)), "validation": int(len(validation)), "test": int(len(test))},
                "limitation": "BUY/SELL probabilities describe learned historical outcomes; not a guarantee of future profitability.",
            }
            write_json(experiment_dir / "model_metadata.json", model_meta)
            write_json(experiment_dir / "reproducibility.json", _reproducibility(data_paths, config))

            report_path = _write_report(experiment_dir, config, dataset, label_result.statistics, split_stats, metrics, importance)

            elapsed = time.perf_counter() - started
            manifest = {
                "experiment_name": config.experiment_name,
                "experiment_dir": str(experiment_dir),
                "elapsed_seconds": round(elapsed, 3),
                "rows_used": int(dataset["rows_used"]),
                "feature_count": len(feature_names),
                "artifacts": {
                    "report": str(report_path.name),
                    "metrics": "metrics.json",
                    "predictions": "predictions.parquet",
                    "rf_model": "models/random_forest.joblib",
                    "lr_model": "models/logistic_regression.joblib",
                },
            }
            write_json(experiment_dir / "manifest.json", manifest)
            _mark(task_id, stage, t0)

            progress.update(task_id, description="Done")

    except KeyboardInterrupt:
        console.print("\n[bold red]Interrupted.[/bold red] Partial outputs may exist in:")
        console.print(f"  {experiment_dir}")
        return 130
    except Exception as e:
        console.print(f"\n[bold red]Training failed:[/bold red] {e}")
        console.print(f"[dim]Partial outputs (if any): {experiment_dir}[/dim]")
        raise

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - started
    console.print()
    console.print(Panel.fit(f"[bold green]Training complete[/bold green]  •  total time {_fmt_seconds(elapsed)}", border_style="green"))

    # metrics summary table
    summary = Table(title="Results (key metrics)", box=box.SIMPLE_HEAVY)
    summary.add_column("Model", style="bold")
    summary.add_column("Split")
    summary.add_column("Accuracy", justify="right")
    summary.add_column("Macro F1", justify="right")
    summary.add_column("ROC-AUC", justify="right")
    summary.add_column("Log loss", justify="right")
    summary.add_column("Brier", justify="right")

    def _g(d, *keys):
        for k in keys:
            if not isinstance(d, dict):
                return None
            d = d.get(k)
        return d

    def _fmt(v):
        try:
            if v is None:
                return "n/a"
            if isinstance(v, float) and np.isnan(v):
                return "n/a"
            return f"{float(v):.4f}"
        except Exception:
            return "n/a"

    for model_name, label in [
        (MODEL_RANDOM_FOREST, "Random Forest"),
        (MODEL_LOGISTIC_REGRESSION, "LogReg baseline"),
        (MODEL_MAJORITY, "Majority baseline"),
    ]:
        for split_name in ("validation", "test"):
            bundle = _g(metrics, model_name, split_name)
            m = bundle.get("overall") if isinstance(bundle, dict) and isinstance(bundle.get("overall"), dict) else bundle
            if not isinstance(m, dict):
                continue
            summary.add_row(
                label, split_name,
                _fmt(m.get("accuracy")),
                _fmt(m.get("macro_f1")),
                _fmt(m.get("roc_auc")),
                _fmt(m.get("log_loss")),
                _fmt(m.get("brier_score")),
            )
    console.print(summary)

    # stage timings
    timing = Table(title="Stage timings", box=box.SIMPLE)
    timing.add_column("Stage")
    timing.add_column("Time", justify="right")
    for name, dt in stage_times.items():
        timing.add_row(name, _fmt_seconds(dt))
    timing.add_row("[bold]Total[/bold]", f"[bold]{_fmt_seconds(elapsed)}[/bold]")
    console.print(timing)

    console.print()
    console.print(f"[bold]Experiment folder:[/bold] {experiment_dir}")
    console.print(f"[bold]Report:[/bold]            {experiment_dir / 'report.md'}")
    console.print(f"[bold]Metrics:[/bold]           {experiment_dir / 'metrics.json'}")
    console.print(f"[bold]RF model:[/bold]          {experiment_dir / 'models' / 'random_forest.joblib'}")
    console.print()
    console.print("[dim]Note: classification metrics do NOT imply profitability or a tradable edge.[/dim]")
    return 0


def main() -> int:
    args = _parse_args()
    # make relative paths resolve from repo root (nice when launched elsewhere)
    os.chdir(REPO_ROOT)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
