"""End-to-end binary Random Forest training orchestration.

The pipeline loads the immutable dataset, builds causal features, creates
binary triple-barrier labels, applies chronological purged splits, trains the
Random Forest and Logistic Regression baseline, evaluates both, and writes a
complete experiment directory.

The full historical dataset is never trained on automatically by tests.  The
Colab notebook and CLI invoke this module manually.
"""

from __future__ import annotations

import json
import logging
import platform
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import DataPaths, TrainingConfig
from .data import (
    dataset_statistics,
    load_training_frame,
    source_fingerprint,
)
from .evaluation import (
    evaluate_model,
    majority_metrics,
    metrics_by_group,
    session_labels,
    volatility_thresholds,
    volatility_regimes,
)
from .features import BUY, LABELS, SELL, build_features, feature_schema_dict
from .labels import build_labels
from .models import (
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
from .splits import (
    PURGED,
    TEST,
    TRAIN,
    UNLABELED,
    VALIDATION,
    assign_chronological_splits,
)

LOGGER_NAME = "bonzo.training"


@dataclass
class TrainingResult:
    experiment_dir: Path
    config: TrainingConfig
    dataset_statistics: Mapping[str, Any]
    label_statistics: Mapping[str, Any]
    split_statistics: Mapping[str, Any]
    metrics: Mapping[str, Any]
    feature_importance: pd.DataFrame
    permutation_importance: pd.DataFrame
    artifacts: list[str] = field(default_factory=list)


def _configure_logging(experiment_dir: Path) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%dT%H:%M:%SZ"
    )
    file_handler = logging.FileHandler(
        experiment_dir / "training_log.txt", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def _package_version(name: str) -> str | None:
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:  # pragma: no cover - metadata is optional
        return None


def _reproducibility(paths: DataPaths, config: TrainingConfig) -> dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "pyarrow": _package_version("pyarrow"),
            "scikit-learn": _package_version("scikit-learn"),
            "joblib": _package_version("joblib"),
        },
        "random_state": int(config.random_state),
        "model_random_state": int(config.model.random_state),
        "inputs": {
            "source": source_fingerprint(paths.source),
            "atr": source_fingerprint(paths.atr),
            "pivot": source_fingerprint(paths.pivot),
        },
        "note": (
            "Feature generation is deterministic given the input artefacts and "
            "configuration. Random Forest and Logistic Regression use the "
            "configured random state."
        ),
    }


def _status_by_split(work: pd.DataFrame) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    split_values = work["split"].astype(str)
    status_values = work["label_status"].astype(str)
    for split in (TRAIN, VALIDATION, TEST, PURGED, UNLABELED):
        mask = split_values == split
        if not mask.any():
            result[split] = {}
            continue
        result[split] = {
            str(key): int(value)
            for key, value in status_values[mask].value_counts().sort_index().items()
        }
    return result


def _metrics_table(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_name, splits in metrics.items():
        for split_name, bundle in splits.items():
            overall = bundle["overall"]
            rows.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "rows": overall["rows"],
                    "accuracy": overall["accuracy"],
                    "macro_f1": overall["macro_f1"],
                    "buy_precision": overall["buy"]["precision"],
                    "buy_recall": overall["buy"]["recall"],
                    "sell_precision": overall["sell"]["precision"],
                    "sell_recall": overall["sell"]["recall"],
                    "roc_auc": overall["roc_auc"],
                    "pr_auc": overall["pr_auc"],
                    "log_loss": overall["log_loss"],
                    "brier_score": overall["brier_score"],
                }
            )
    return rows


def _format_metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_report(
    experiment_dir: Path,
    config: TrainingConfig,
    dataset: Mapping[str, Any],
    labels: Mapping[str, Any],
    splits: Mapping[str, Any],
    metrics: Mapping[str, Any],
    feature_importance: pd.DataFrame,
) -> Path:
    table = _metrics_table(metrics)
    lines = [
        "# BONZO binary Random Forest training report",
        "",
        f"Experiment: `{config.experiment_name}`",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "> This report describes a research classifier. Classification metrics do",
        "> **not** establish profitability, expectancy or a tradable edge.",
        "",
        "## Dataset",
        "",
        f"- Rows: {dataset.get('rows'):,}",
        f"- Coverage: {dataset.get('first_timestamp')} -> {dataset.get('last_timestamp')}",
        f"- Gaps: {dataset.get('gaps'):,}",
        f"- Invalid OHLC rows: {dataset.get('invalid_ohlc'):,}",
        "",
        "## Labels",
        "",
        f"- Resolved: {labels.get('resolved'):,}",
        f"- Excluded: {labels.get('excluded'):,}",
        f"- BUY: {labels.get('class_counts', {}).get(BUY):,}",
        f"- SELL: {labels.get('class_counts', {}).get(SELL):,}",
        "",
        "### Exclusion reasons",
        "",
        "| Reason | Count |",
        "|---|---:|",
    ]
    for reason, count in labels.get("status_counts", {}).items():
        lines.append(f"| `{reason}` | {int(count):,} |")
    lines.extend(
        [
            "",
            "## Splits",
            "",
            "| Split | Rows | Fraction of eligible |",
            "|---|---:|---:|",
        ]
    )
    for name in (TRAIN, VALIDATION, TEST, PURGED):
        count = int(splits.get("counts", {}).get(name, 0))
        fraction = float(splits.get("fractions_of_eligible", {}).get(name, 0.0))
        lines.append(f"| {name} | {count:,} | {fraction:.4%} |")
    lines.extend(
        [
            "",
            f"Purge bars: {splits.get('boundaries', {}).get('purge_bars')}",
            f"Embargo bars: {splits.get('boundaries', {}).get('embargo_bars')}",
            "",
            "## Evaluation",
            "",
            "| Model | Split | Rows | Accuracy | Macro F1 | ROC-AUC | PR-AUC | Log loss | Brier |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in table:
        lines.append(
            "| {model} | {split} | {rows:,} | {accuracy} | {macro_f1} | "
            "{roc_auc} | {pr_auc} | {log_loss} | {brier_score} |".format(
                **{
                    **row,
                    "accuracy": _format_metric(row["accuracy"]),
                    "macro_f1": _format_metric(row["macro_f1"]),
                    "roc_auc": _format_metric(row["roc_auc"]),
                    "pr_auc": _format_metric(row["pr_auc"]),
                    "log_loss": _format_metric(row["log_loss"]),
                    "brier_score": _format_metric(row["brier_score"]),
                }
            )
        )
    lines.extend(
        [
            "",
            "## Top Random Forest features",
            "",
            "| Feature | Normalised importance |",
            "|---|---:|",
        ]
    )
    for row in feature_importance.head(20).itertuples(index=False):
        lines.append(
            f"| `{row.feature}` | {float(row.normalised_importance):.5f} |"
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- BUY and SELL are statistical classes, not trade instructions.",
            "- Ambiguous same-candle barrier touches and unresolved outcomes are",
            "  excluded; they are not assigned a class.",
            "- The model is trained on one instrument and one timeframe.",
            "- Past classification performance is not a guarantee of future returns.",
            "",
        ]
    )
    path = experiment_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_training(
    paths: DataPaths,
    config: TrainingConfig,
    *,
    limit_rows: int | None = None,
    skip_permutation: bool = False,
) -> TrainingResult:
    """Run one complete experiment and write all required artifacts."""

    experiment_dir = Path(paths.output_dir)
    if experiment_dir.exists():
        # Only reuse a directory if it is empty.  A previous experiment must not
        # be silently overwritten.
        if any(experiment_dir.iterdir()):
            raise FileExistsError(
                f"experiment directory is not empty: {experiment_dir}. "
                "Use a new experiment name or remove the old directory."
            )
    experiment_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("models", "metrics", "calibration"):
        (experiment_dir / subdir).mkdir(parents=True, exist_ok=True)

    logger = _configure_logging(experiment_dir)
    logger.info("Starting experiment %s", config.experiment_name)
    started = time.perf_counter()

    logger.info("Reading and aligning source, ATR and pivot artefacts")
    frame = load_training_frame(
        paths, expected_bar_minutes=config.labels.expected_bar_minutes
    )
    full_rows = len(frame)
    if limit_rows is not None:
        limit_rows = int(limit_rows)
        if limit_rows < 1:
            raise ValueError("limit_rows must be >= 1")
        frame = frame.iloc[:limit_rows].copy()
        logger.info(
            "Limited input to first %s of %s rows for this run",
            f"{len(frame):,}",
            f"{full_rows:,}",
        )
    dataset = dataset_statistics(frame)
    dataset["full_source_rows"] = int(full_rows)
    dataset["rows_used"] = int(len(frame))
    logger.info("Dataset validated: %s rows used", f"{len(frame):,}")

    logger.info("Building causal features")
    features = build_features(frame, config.features).astype(np.float32)
    feature_names = list(features.columns)
    logger.info(
        "Built %s features (%.1f MiB)",
        len(feature_names),
        float(features.memory_usage(deep=True).sum() / 1_048_576),
    )

    logger.info("Building triple-barrier labels")
    label_result = build_labels(frame, config.labels)
    labels = label_result.labels
    logger.info(
        "Labels: %s resolved, %s excluded",
        f"{label_result.statistics['resolved']:,}",
        f"{label_result.statistics['excluded']:,}",
    )

    meta = pd.DataFrame(
        {
            "timestamp": frame["timestamp"].to_numpy(),
            "meta_atr": pd.to_numeric(
                frame[config.labels.atr_column], errors="coerce"
            ).to_numpy(dtype=np.float64),
            "meta_struct_trend": frame["struct_trend"].astype(str).to_numpy(),
            "meta_atr_trend": frame["atr_trend"].astype(str).to_numpy()
            if "atr_trend" in frame
            else "",
        },
        index=frame.index,
    )
    work = pd.concat([features, labels, meta], axis=1)
    del features, labels, frame

    logger.info("Assigning chronological purged splits")
    split_result = assign_chronological_splits(
        work, config.split, label_horizon=config.labels.horizon
    )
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
    logger.info(
        "Split rows: train=%s validation=%s test=%s",
        f"{len(train):,}",
        f"{len(validation):,}",
        f"{len(test):,}",
    )

    atr_cutoffs = volatility_thresholds(train["meta_atr"])
    logger.info("Train-only volatility cutoffs: %s", atr_cutoffs)

    logger.info("Training Random Forest (primary model)")
    rf = build_random_forest_pipeline(
        config.model.random_forest, random_state=config.model.random_state
    )
    fit_model(rf, X_train, y_train)
    rf_validation = predict_binary(
        rf, X_validation, threshold=config.model.decision_threshold
    )
    rf_test = predict_binary(rf, X_test, threshold=config.model.decision_threshold)

    logger.info("Training Logistic Regression baseline")
    lr = build_logistic_regression_pipeline(config.model)
    fit_model(lr, X_train, y_train)
    lr_validation = predict_binary(
        lr, X_validation, threshold=config.model.decision_threshold
    )
    lr_test = predict_binary(lr, X_test, threshold=config.model.decision_threshold)

    train_class_counts = {
        name: int((y_train == name).sum()) for name in LABELS
    }
    majority = MajorityBaseline(train_class_counts)
    majority_validation = np.full(
        len(validation), majority.probabilities[BUY], dtype=np.float64
    )
    majority_test = np.full(
        len(test), majority.probabilities[BUY], dtype=np.float64
    )

    logger.info("Evaluating models")
    metrics: dict[str, Any] = {
        MODEL_RANDOM_FOREST: {
            "validation": evaluate_model(
                y_validation,
                rf_validation["buy_probability"].to_numpy(),
                threshold=config.model.decision_threshold,
                bins=config.model.calibration_bins,
                atr=validation["meta_atr"],
                timestamps=validation["timestamp"],
                volatility_cutoffs=atr_cutoffs,
            ),
            "test": evaluate_model(
                y_test,
                rf_test["buy_probability"].to_numpy(),
                threshold=config.model.decision_threshold,
                bins=config.model.calibration_bins,
                atr=test["meta_atr"],
                timestamps=test["timestamp"],
                volatility_cutoffs=atr_cutoffs,
            ),
        },
        MODEL_LOGISTIC_REGRESSION: {
            "validation": evaluate_model(
                y_validation,
                lr_validation["buy_probability"].to_numpy(),
                threshold=config.model.decision_threshold,
                bins=config.model.calibration_bins,
                atr=validation["meta_atr"],
                timestamps=validation["timestamp"],
                volatility_cutoffs=atr_cutoffs,
            ),
            "test": evaluate_model(
                y_test,
                lr_test["buy_probability"].to_numpy(),
                threshold=config.model.decision_threshold,
                bins=config.model.calibration_bins,
                atr=test["meta_atr"],
                timestamps=test["timestamp"],
                volatility_cutoffs=atr_cutoffs,
            ),
        },
        MODEL_MAJORITY: {
            "validation": {
                "overall": majority_metrics(
                    y_validation,
                    train_class_counts,
                    threshold=config.model.decision_threshold,
                    bins=config.model.calibration_bins,
                ),
                "by_volatility_regime": metrics_by_group(
                    y_validation,
                    majority_validation,
                    volatility_regimes(validation["meta_atr"], atr_cutoffs),
                ),
                "by_session": metrics_by_group(
                    y_validation,
                    majority_validation,
                    session_labels(validation["timestamp"]),
                ),
            },
            "test": {
                "overall": majority_metrics(
                    y_test,
                    train_class_counts,
                    threshold=config.model.decision_threshold,
                    bins=config.model.calibration_bins,
                ),
                "by_volatility_regime": metrics_by_group(
                    y_test,
                    majority_test,
                    volatility_regimes(test["meta_atr"], atr_cutoffs),
                ),
                "by_session": metrics_by_group(
                    y_test,
                    majority_test,
                    session_labels(test["timestamp"]),
                ),
            },
        },
    }

    logger.info("Computing feature importance")
    importance = random_forest_importance(rf, feature_names)
    if skip_permutation or config.model.permutation_sample_size == 0:
        permutation = pd.DataFrame(
            columns=["feature", "importance_mean", "importance_std"]
        )
    else:
        logger.info("Computing permutation importance on the validation split")
        permutation = permutation_importance_report(
            rf,
            X_validation,
            y_validation,
            feature_names,
            sample_size=config.model.permutation_sample_size,
            repeats=config.model.permutation_repeats,
            random_state=config.model.random_state,
        )
    coef = lr.named_steps["model"].coef_
    logistic_coefficients = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": np.asarray(coef).reshape(-1),
        }
    ).sort_values("coefficient", key=lambda values: values.abs(), ascending=False)

    logger.info("Writing experiment artifacts")
    artifacts: list[str] = []

    def record(path: Path) -> Path:
        artifacts.append(str(path.relative_to(experiment_dir)))
        return path

    record(write_json(experiment_dir / "training_config.json", config.to_dict()))
    record(
        write_json(
            experiment_dir / "reproducibility.json",
            _reproducibility(paths, config),
        )
    )
    record(write_json(experiment_dir / "dataset_statistics.json", dataset))
    record(
        write_json(
            experiment_dir / "label_distribution.json",
            label_result.statistics,
        )
    )
    record(
        write_json(
            experiment_dir / "exclusion_statistics.json",
            {
                "status_counts": label_result.statistics["status_counts"],
                "class_counts": label_result.statistics["class_counts"],
                "by_split": split_stats["exclusion_status_by_split"],
            },
        )
    )
    record(
        write_json(
            experiment_dir / "feature_schema.json",
            {
                "feature_count": len(feature_names),
                "features": feature_schema_dict(config.features),
            },
        )
    )
    record(write_json(experiment_dir / "split_statistics.json", split_stats))
    for model_name, splits in metrics.items():
        for split_name, bundle in splits.items():
            record(
                write_json(
                    experiment_dir
                    / "metrics"
                    / f"{split_name}_{model_name}.json",
                    bundle,
                )
            )
    record(
        write_json(
            experiment_dir / "metrics" / "comparison_table.json",
            _metrics_table(metrics),
        )
    )
    calibration = {
        model_name: {
            split_name: bundle["overall"]["calibration"]
            for split_name, bundle in splits.items()
        }
        for model_name, splits in metrics.items()
    }
    record(write_json(experiment_dir / "calibration" / "calibration_report.json", calibration))

    importance_path = experiment_dir / "feature_importance.csv"
    importance.to_csv(importance_path, index=False)
    record(importance_path)
    permutation_path = experiment_dir / "permutation_importance.csv"
    permutation.to_csv(permutation_path, index=False)
    record(permutation_path)
    coefficient_path = experiment_dir / "logistic_coefficients.csv"
    logistic_coefficients.to_csv(coefficient_path, index=False)
    record(coefficient_path)

    model_meta = {
        "experiment_name": config.experiment_name,
        "models": {
            MODEL_RANDOM_FOREST: model_metadata(
                MODEL_RANDOM_FOREST, config.model, feature_names
            ),
            MODEL_LOGISTIC_REGRESSION: model_metadata(
                MODEL_LOGISTIC_REGRESSION, config.model, feature_names
            ),
        },
        "train_class_counts": train_class_counts,
        "split_rows": {
            TRAIN: int(len(train)),
            VALIDATION: int(len(validation)),
            TEST: int(len(test)),
        },
        "limitation": (
            "BUY/SELL probabilities describe the learned historical outcome; "
            "they are not guarantee of future profitability."
        ),
    }
    record(write_json(experiment_dir / "model_metadata.json", model_meta))

    rf_path = save_model(
        experiment_dir / "models" / "random_forest.joblib",
        rf,
        feature_names,
        metadata=model_meta["models"][MODEL_RANDOM_FOREST],
        threshold=config.model.decision_threshold,
    )
    record(rf_path)
    lr_path = save_model(
        experiment_dir / "models" / "logistic_regression.joblib",
        lr,
        feature_names,
        metadata=model_meta["models"][MODEL_LOGISTIC_REGRESSION],
        threshold=config.model.decision_threshold,
    )
    record(lr_path)

    record(
        _write_report(
            experiment_dir,
            config,
            dataset,
            label_result.statistics,
            split_stats,
            metrics,
            importance,
        )
    )

    elapsed = time.perf_counter() - started
    logger.info("Experiment complete in %.2f seconds", elapsed)
    record(
        write_json(
            experiment_dir / "run_summary.json",
            {
                "experiment_name": config.experiment_name,
                "elapsed_seconds": elapsed,
                "rows_used": int(len(work)),
                "train_rows": int(len(train)),
                "validation_rows": int(len(validation)),
                "test_rows": int(len(test)),
                "feature_count": len(feature_names),
                "artifacts": artifacts,
            },
        )
    )

    return TrainingResult(
        experiment_dir=experiment_dir,
        config=config,
        dataset_statistics=dataset,
        label_statistics=label_result.statistics,
        split_statistics=split_stats,
        metrics=metrics,
        feature_importance=importance,
        permutation_importance=permutation,
        artifacts=artifacts,
    )


def create_experiment_dir(
    base: str | Path, experiment_name: str, seed: int
) -> Path:
    """Return a fresh timestamped experiment directory."""

    base_path = Path(base)
    base_path.mkdir(parents=True, exist_ok=True)
    safe = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in experiment_name.strip()
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = base_path / f"{safe}_{stamp}_{int(seed)}"
    suffix = 1
    while candidate.exists():
        candidate = base_path / f"{safe}_{stamp}_{int(seed)}_{suffix:02d}"
        suffix += 1
    return candidate


def clear_experiment_dir(path: str | Path) -> None:
    """Remove a previous experiment directory.  Used by explicit CLI requests."""

    target = Path(path)
    if target.exists():
        shutil.rmtree(target)
