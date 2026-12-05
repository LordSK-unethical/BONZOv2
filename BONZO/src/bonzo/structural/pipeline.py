"""End-to-end orchestration for the four-class structural-leg experiment.

The pipeline is deliberately separate from the binary training pipeline.  It
writes a new timestamped experiment directory and never overwrites an existing
run.  The full dataset is never trained on by the test suite; this module is
invoked explicitly by the CLI or a notebook.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from bonzo.training.config import SplitConfig

from . import plots, reports
from .config import (
    LABEL_BY_ORIGIN,
    LEG_COMPLETED,
    LEG_INVALIDATED,
    LEG_UNRESOLVED,
    STRUCTURAL_CLASSES,
    StructuralConfig,
    class_mapping,
)
from .data import StructuralPaths, load_structural_frame, prefix_for_cut
from .evaluation import (
    baseline_report,
    calibration_tables,
    event_level_report,
    multiclass_metrics,
    temporal_report,
)
from .features import build_structural_features
from .labels import build_causal_state, build_structural_labels
from .model import (
    StructuralLegModel,
    build_structural_random_forest,
    fit_structural_model,
    model_metadata,
    predict_labels,
    predict_proba_aligned,
    random_forest_importance,
    rule_baseline,
    save_structural_model,
    write_json,
)
from .splits import assign_structural_splits, split_integrity_report

LOGGER_NAME = "bonzo.structural"


@dataclass
class StructuralResult:
    experiment_dir: Path
    config: StructuralConfig
    dataset_statistics: Mapping[str, Any]
    label_diagnostics: Mapping[str, Any]
    split_statistics: Mapping[str, Any]
    evaluation: Mapping[str, Any]
    artifacts: list[str]


def create_experiment_dir(
    root: str | Path, name: str, seed: int
) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = Path(root) / f"{name}_{stamp}_{int(seed)}"
    if target.exists():
        target = Path(root) / f"{name}_{stamp}_{int(seed)}_{time.time_ns()}"
    target.mkdir(parents=True, exist_ok=False)
    return target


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


def _reproducibility(paths: StructuralPaths, config: StructuralConfig) -> dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: _package_version(name)
            for name in (
                "numpy",
                "pandas",
                "pyarrow",
                "scikit-learn",
                "joblib",
                "matplotlib",
            )
        },
        "random_state": int(config.random_state),
        "model_random_state": int(config.model.random_state),
        "inputs": paths.fingerprints(),
        "note": (
            "Labels use the complete historical pivot sequence; features use only "
            "pivots whose confirmation bar is at or before the candle. Feature "
            "generation is deterministic given the inputs and configuration."
        ),
    }


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audit_label_invariants(
    labels: pd.DataFrame,
    legs: pd.DataFrame,
    raw_pivots: pd.DataFrame,
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    def record(name: str, passed: bool, detail: str) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}

    valid = labels["label"].isin(STRUCTURAL_CLASSES)
    observed = set(labels.loc[valid, "label"].astype(str).unique())
    record(
        "four_class_only",
        observed.issubset(set(STRUCTURAL_CLASSES)),
        f"observed={sorted(observed)}",
    )

    if not legs.empty:
        mapped = legs["label"].astype(str).eq(
            legs["origin_class"].map(LABEL_BY_ORIGIN).fillna("")
        )
        valid_origin = legs["origin_class"].isin(set(LABEL_BY_ORIGIN))
        mapping_ok = bool((mapped[valid_origin]).all())
        record(
            "transition_mapping",
            mapping_ok,
            "HL->HH, HH->HL, LH->LL, LL->LH for every four-class leg",
        )
        confirm_lookup = raw_pivots.set_index("raw_id")["confirm_index"]
        expected_start = legs["origin_raw_id"].map(confirm_lookup)
        start_ok = bool(
            expected_start.notna().all()
            and (
                expected_start.to_numpy(dtype=np.int64)
                == legs["start_index"].to_numpy(dtype=np.int64)
            ).all()
        )
        record(
            "leg_start_is_confirmation_bar",
            start_ok,
            "start_index equals the origin raw pivot's confirm_index for every leg",
        )

        outcome_ok = True
        for row in legs.itertuples(index=False):
            if row.outcome == LEG_COMPLETED:
                outcome_ok &= str(row.actual_destination) == str(row.expected_destination)
            elif row.outcome == LEG_INVALIDATED:
                outcome_ok &= str(row.actual_destination) != str(row.expected_destination)
            elif row.outcome == LEG_UNRESOLVED:
                # A leg is UNRESOLVED either because it is truncated at the
                # dataset boundary (no following accepted point) or because its
                # origin has no expected destination (unclassified or
                # equal-extreme origin). Both cases are legitimate audit states,
                # never a completed/invalidated transition.
                outcome_ok &= (
                    int(row.next_origin_confirm_index) < 0
                    or str(row.expected_destination) == ""
                )
        record(
            "outcome_consistent_with_next_point",
            outcome_ok,
            "COMPLETED/INVALIDATED match the next accepted destination; "
            "UNRESOLVED has no following accepted point or no expected destination",
        )

        final = legs.iloc[-1]
        record(
            "final_leg_unresolved",
            str(final["outcome"]) == LEG_UNRESOLVED,
            f"final leg outcome={final['outcome']}",
        )
        record(
            "end_not_before_start",
            bool((legs["end_index"] >= legs["start_index"]).all()),
            "end_index >= start_index for every leg",
        )
    else:
        record("transition_mapping", False, "no legs were reconstructed")

    lag = (
        pd.to_numeric(raw_pivots["confirm_index"], errors="coerce")
        - pd.to_numeric(raw_pivots["pivot_index"], errors="coerce")
    )
    record(
        "confirmation_delay",
        bool((lag == 2).all()),
        f"confirm_index - pivot_index in {sorted(lag.unique().tolist())}",
    )
    if "confirm_time" in raw_pivots.columns and "pivot_time" in raw_pivots.columns:
        times = pd.to_datetime(
            raw_pivots["confirm_time"], utc=True
        ).to_numpy(dtype="datetime64[ms]")
        extremes = pd.to_datetime(
            raw_pivots["pivot_time"], utc=True
        ).to_numpy(dtype="datetime64[ms]")
        record(
            "confirmation_after_extreme",
            bool((times >= extremes).all()),
            "confirm_time >= pivot_time for every raw pivot",
        )

    # One label per leg.
    per_leg = labels.loc[labels["leg_id"] >= 0].groupby("leg_id")["label"].nunique()
    record(
        "one_label_per_leg",
        bool((per_leg == 1).all()),
        f"max distinct labels per leg = {int(per_leg.max()) if len(per_leg) else 0}",
    )
    invalid_span = valid & (
        labels["label_end_index"].to_numpy(dtype=np.int64) < np.arange(len(labels))
    )
    record(
        "label_end_after_row",
        not bool(invalid_span.any()),
        f"violations={int(invalid_span.sum())}",
    )
    return {"checks": checks}


def _compare_feature_prefix(
    left: pd.DataFrame, right: pd.DataFrame, rows: int
) -> tuple[float, int]:
    """Column-wise comparison that avoids materialising large float64 copies."""

    if left.shape[1] != right.shape[1]:
        raise ValueError("feature matrices have different widths")
    if len(left) < rows or len(right) < rows:
        raise ValueError("feature matrices are shorter than the comparison window")
    max_diff = 0.0
    nan_mismatch = 0
    for column in left.columns:
        a = pd.to_numeric(left[column].iloc[:rows], errors="coerce").to_numpy(
            dtype=np.float64
        )
        b = pd.to_numeric(right[column].iloc[:rows], errors="coerce").to_numpy(
            dtype=np.float64
        )
        finite_a = np.isfinite(a)
        finite_b = np.isfinite(b)
        nan_mismatch += int(np.count_nonzero(finite_a != finite_b))
        both = finite_a & finite_b
        if both.any():
            max_diff = max(max_diff, float(np.max(np.abs(a[both] - b[both]))))
    return max_diff, nan_mismatch


def _prefix_invariance(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    raw_pivots: pd.DataFrame,
    config: StructuralConfig,
    logger: logging.Logger,
    cuts: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Rebuild features on truncated / future-mutated prefixes and compare."""

    n = len(frame)
    if cuts is None:
        cuts = [max(2000, int(n * fraction)) for fraction in (0.30, 0.60, 0.85)]
    cuts = [int(cut) for cut in cuts if 2000 <= int(cut) <= n]
    results: list[dict[str, Any]] = []
    feature_names = list(features.columns)
    for cut in cuts:
        truncated, pivots = prefix_for_cut(frame, raw_pivots, cut)
        prefix_features, _ = build_structural_features(
            truncated, pivots, config.features
        )
        max_diff, nan_mismatch = _compare_feature_prefix(
            features, prefix_features, cut
        )
        delivered = bool(max_diff <= 1e-6 and nan_mismatch == 0)
        results.append(
            {
                "cut": int(cut),
                "rows": int(cut),
                "columns": len(feature_names),
                "max_abs_difference": max_diff,
                "nan_mismatch": nan_mismatch,
                "passed": delivered,
            }
        )
        logger.info(
            "Prefix invariance cut=%s rows=%s max_abs_diff=%.3g pass=%s",
            f"{cut:,}", f"{cut:,}", max_diff, delivered,
        )
    return results


def _future_mutation_check(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    raw_pivots: pd.DataFrame,
    config: StructuralConfig,
    logger: logging.Logger,
    *,
    cut_fraction: float = 0.60,
    seed: int = 42,
) -> dict[str, Any]:
    """Mutate future candles and prove earlier feature values are unchanged."""

    n = len(frame)
    cut = max(2000, int(n * cut_fraction))
    if cut >= n:
        cut = n - 1
    mutated = frame.copy()
    rng = np.random.default_rng(seed)
    future = mutated.iloc[cut:].copy()
    for column in ("open", "high", "low", "close", "volume", "atr_14"):
        if column in future.columns:
            values = pd.to_numeric(future[column], errors="coerce").to_numpy(dtype=np.float64)
            factor = rng.uniform(0.5, 1.5, size=len(values))
            mutated.loc[mutated.index[cut:], column] = values * factor
    pivots = raw_pivots.loc[
        raw_pivots["confirm_index"].to_numpy(dtype=np.int64) < cut
    ].reset_index(drop=True)
    mutated_features, _ = build_structural_features(
        mutated, pivots, config.features
    )
    max_diff, nan_mismatch = _compare_feature_prefix(
        features, mutated_features, cut
    )
    passed = bool(max_diff <= 1e-6 and nan_mismatch == 0)
    logger.info(
        "Future-mutation invariance cut=%s max_abs_diff=%.3g pass=%s",
        f"{cut:,}", max_diff, passed,
    )
    return {
        "cut": int(cut),
        "rows_compared": int(cut),
        "columns": int(features.shape[1]),
        "max_abs_difference": max_diff,
        "nan_mismatch": nan_mismatch,
        "passed": passed,
    }


def _label_actual_code(labels: pd.DataFrame) -> np.ndarray:
    code = {"HH": 2.0, "HL": 1.0, "LH": -1.0, "LL": -2.0, "": np.nan}
    return labels["leg_actual_destination"].map(code).to_numpy(dtype=np.float64)


def run_structural_experiment(
    paths: StructuralPaths,
    config: StructuralConfig | None = None,
    *,
    limit_rows: int | None = None,
    preflight_only: bool = False,
    skip_plots: bool = False,
    prefix_cuts: Sequence[int] | None = None,
) -> StructuralResult:
    """Run one complete structural-leg experiment and write all artifacts."""

    config = config or StructuralConfig()
    experiment_dir = Path(paths.output_dir)
    if experiment_dir.exists() and any(experiment_dir.iterdir()):
        raise FileExistsError(
            f"experiment directory is not empty: {experiment_dir}. Use a new run."
        )
    experiment_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("models", "metrics", "calibration", "plots", "data"):
        (experiment_dir / subdir).mkdir(parents=True, exist_ok=True)

    logger = _configure_logging(experiment_dir)
    started = time.perf_counter()
    logger.info("Starting structural-leg experiment %s", config.experiment_name)

    frame, raw, dataset = load_structural_frame(
        paths, expected_bar_minutes=config.labels.expected_bar_minutes
    )
    if limit_rows is not None:
        limit_rows = int(limit_rows)
        if limit_rows < 1:
            raise ValueError("limit_rows must be >= 1")
        frame = frame.iloc[:limit_rows].copy()
        raw = raw.loc[
            raw["confirm_index"].to_numpy(dtype=np.int64) < len(frame)
        ].reset_index(drop=True)
        # The saved accepted/sequence flags describe the *full* pivot series.
        # They are not meaningful once the candles are truncated, so they are
        # dropped before label construction. Unlimited (real) runs retain and
        # verify them against the rebuilt sequence.
        drop = [
            name
            for name in ("accepted", "structural_sequence")
            if name in raw.columns
        ]
        if drop:
            raw = raw.drop(columns=drop)
        dataset["rows_used"] = int(len(frame))
        dataset["raw_pivots_used"] = int(len(raw))
        logger.info("Limited input to %s rows (smoke run)", f"{len(frame):,}")
    else:
        dataset["rows_used"] = int(len(frame))
        dataset["raw_pivots_used"] = int(len(raw))
    logger.info("Loaded %s candles and %s raw pivots", f"{len(frame):,}", f"{len(raw):,}")

    logger.info("Building structural labels from the historical pivot sequence")
    label_result = build_structural_labels(frame, raw, config.labels)
    labels = label_result.labels
    legs = label_result.legs
    logger.info(
        "Labels: %s legs, %s labelled rows",
        f"{len(legs):,}", f"{label_result.diagnostics['labelled_rows']:,}",
    )

    logger.info("Building causal feature matrix")
    features, manifest = build_structural_features(frame, raw, config.features)
    logger.info(
        "Built %s features for %s rows (%.1f MiB)",
        features.shape[1], f"{features.shape[0]:,}",
        float(features.memory_usage(deep=True).sum() / 1_048_576),
    )

    invariant = _audit_label_invariants(labels, legs, raw)
    labels_valid = labels["label"].isin(STRUCTURAL_CLASSES)
    feature_array = features.to_numpy(dtype=np.float32)
    feature_array = np.where(np.isfinite(feature_array), feature_array, np.nan)
    actual_code = _label_actual_code(labels)
    correlations: list[float] = []
    for column in range(features.shape[1]):
        values = feature_array[labels_valid, column].astype(np.float64)
        target = actual_code[labels_valid]
        valid = np.isfinite(values) & np.isfinite(target)
        if valid.sum() < 100:
            continue
        left = values[valid] - values[valid].mean()
        right = target[valid] - target[valid].mean()
        denominator = float(np.sqrt((left * left).sum() * (right * right).sum()))
        if denominator > 0:
            correlations.append(abs(float((left * right).sum() / denominator)))
    max_label_correlation = max(correlations) if correlations else None
    del feature_array, actual_code

    logger.info("Running prefix and future-mutation leakage checks")
    prefix_checks = _prefix_invariance(
        frame, features, raw, config, logger, cuts=prefix_cuts
    )
    mutation_check = _future_mutation_check(frame, features, raw, config, logger)

    forbidden = [
        name
        for name in features.columns
        if name.startswith("struct_")
        or name in {"label", "leg_id", "leg_outcome", "leg_actual_destination"}
    ]
    checks = dict(invariant["checks"])
    checks["no_forbidden_feature_columns"] = {
        "passed": not forbidden,
        "detail": f"forbidden={forbidden}",
    }
    checks["prefix_invariance"] = {
        "passed": all(item["passed"] for item in prefix_checks),
        "detail": f"{sum(item['passed'] for item in prefix_checks)}/{len(prefix_checks)} cuts identical",
    }
    checks["future_candle_mutation_invariance"] = {
        "passed": mutation_check["passed"],
        "detail": (
            f"mutated candles from row {mutation_check['cut']:,}; earlier features "
            f"max abs difference {mutation_check['max_abs_difference']:.3g}"
        ),
    }
    all_passed = all(item["passed"] for item in checks.values())
    audit: dict[str, Any] = {
        "checks": checks,
        "prefix_checks": prefix_checks,
        "future_mutation": mutation_check,
        "feature_count": int(features.shape[1]),
        "forbidden_columns": forbidden,
        "label_columns_in_features": [
            name for name in features.columns if "label" in name.lower()
        ],
        "max_label_correlation": max_label_correlation,
        "conclusion": (
            "All label and leakage invariants passed. Features are invariant to "
            "future candles, so the model can be trained on causal inputs."
            if all_passed
            else "One or more leakage guards failed. Training must not proceed."
        ),
    }
    if not all_passed and not preflight_only:
        write_json(experiment_dir / "preflight_audit.json", audit)
        raise RuntimeError("leakage audit failed; refusing to train")

    # Training and artifact writing use float32 to keep the 1.7M-row matrix
    # compact; the audit above deliberately compared full-precision values.
    features = features.astype(np.float32)

    # ---- Preflight reports and examples are written before any training.
    (experiment_dir / "structural_label_specification.md").write_text(
        reports.structural_label_specification(config.labels), encoding="utf-8"
    )
    (experiment_dir / "label_validation_report.md").write_text(
        reports.label_validation_report(label_result), encoding="utf-8"
    )
    (experiment_dir / "feature_specification.md").write_text(
        reports.feature_specification(manifest, config.features), encoding="utf-8"
    )
    (experiment_dir / "leakage_audit_report.md").write_text(
        reports.leakage_audit_report(audit), encoding="utf-8"
    )
    write_json(experiment_dir / "label_diagnostics.json", label_result.diagnostics)
    write_json(experiment_dir / "feature_manifest.json", {"features": manifest})
    write_json(
        experiment_dir / "class_mapping.json",
        class_mapping(),
    )
    write_json(
        experiment_dir / "class_distribution.json",
        {
            "leg_class_counts": label_result.diagnostics.get("class_counts", {}),
            "row_class_counts": label_result.diagnostics.get("row_class_counts", {}),
            "row_class_fractions": label_result.diagnostics.get("row_class_fractions", {}),
            "outcome_by_class": label_result.diagnostics.get("outcome_by_class", {}),
        },
    )
    write_json(experiment_dir / "preflight_audit.json", audit)
    if not skip_plots:
        logger.info("Writing structural-leg example figures")
        plots.structural_leg_examples(
            frame, labels, raw, experiment_dir / "plots", count=4
        )

    if preflight_only:
        artifact_paths = sorted(
            str(path.relative_to(experiment_dir))
            for path in experiment_dir.rglob("*")
            if path.is_file() and path.name != "training_log.txt"
        )
        write_json(
            experiment_dir / "preflight_summary.json",
            {
                "all_checks_passed": all_passed,
                "checks": checks,
                "runtime_seconds": float(time.perf_counter() - started),
                "artifacts": artifact_paths,
            },
        )
        logger.info("Preflight complete; training was not run")
        return StructuralResult(
            experiment_dir=experiment_dir,
            config=config,
            dataset_statistics=dataset,
            label_diagnostics=label_result.diagnostics,
            split_statistics={},
            evaluation={},
            artifacts=artifact_paths,
        )

    # ---- Splits and training.
    logger.info("Assigning chronological structural purge/embargo splits")
    split_result = assign_structural_splits(labels, config.split)
    split = split_result.split.to_numpy()
    split_stats = dict(split_result.statistics)
    split_checks = split_integrity_report(labels, split_result)
    split_stats["integrity"] = split_checks
    audit["purge_bars"] = split_result.purge_bars
    audit["embargo_bars"] = split_result.embargo_bars
    audit["split_checks"] = split_checks.get("checks", {})
    # The leakage report is written again here so its split-isolation section
    # reflects the real purge/embargo once the splits have been assigned.
    (experiment_dir / "leakage_audit_report.md").write_text(
        reports.leakage_audit_report(audit), encoding="utf-8"
    )
    if not all(split_checks.get("checks", {}).values()):
        write_json(experiment_dir / "preflight_audit.json", audit)
        raise RuntimeError("split integrity check failed")

    train_mask = split == "train"
    validation_mask = split == "validation"
    test_mask = split == "test"
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise RuntimeError("one or more structural splits are empty")

    label_values = labels["label"].astype(object).astype(str).to_numpy()
    y_train = label_values[train_mask]
    y_validation = label_values[validation_mask]
    y_test = label_values[test_mask]
    X_train = features.loc[train_mask]
    X_validation = features.loc[validation_mask]
    X_test = features.loc[test_mask]
    logger.info(
        "Split rows: train=%s validation=%s test=%s",
        f"{len(X_train):,}", f"{len(X_validation):,}", f"{len(X_test):,}",
    )

    atr = pd.to_numeric(frame["atr_14"], errors="coerce").to_numpy(dtype=np.float64)
    from bonzo.training.evaluation import volatility_thresholds

    atr_cutoffs = volatility_thresholds(atr[train_mask])
    logger.info("Train-only ATR volatility cutoffs: %s", atr_cutoffs)

    logger.info("Training four-class Random Forest")
    rf = build_structural_random_forest(
        config.model.random_forest, random_state=config.model.random_state
    )
    fit_structural_model(rf, X_train, y_train)
    logger.info("Random Forest fitted; scoring validation and test")
    proba_validation = predict_proba_aligned(rf, X_validation)
    proba_test = predict_proba_aligned(rf, X_test)

    baseline_validation, baseline_validation_available = rule_baseline(
        features.loc[validation_mask, "causal_last_pivot_class_code"].to_numpy()
    )
    baseline_test, baseline_test_available = rule_baseline(
        features.loc[test_mask, "causal_last_pivot_class_code"].to_numpy()
    )
    train_class_counts = {
        name: int(np.count_nonzero(y_train == name)) for name in STRUCTURAL_CLASSES
    }

    logger.info("Evaluating models")
    metrics_validation = multiclass_metrics(
        y_validation, proba_validation, bins=config.model.calibration_bins
    )
    metrics_test = multiclass_metrics(
        y_test, proba_test, bins=config.model.calibration_bins
    )
    baseline_validation_report = baseline_report(
        y_validation,
        proba_validation,
        baseline_validation,
        baseline_available=baseline_validation_available,
        train_class_counts=train_class_counts,
        bins=config.model.calibration_bins,
    )
    baseline_test_report = baseline_report(
        y_test,
        proba_test,
        baseline_test,
        baseline_available=baseline_test_available,
        train_class_counts=train_class_counts,
        bins=config.model.calibration_bins,
    )
    event_test = event_level_report(
        y_test,
        proba_test,
        labels.loc[test_mask, "leg_id"].to_numpy(),
        labels.loc[test_mask, "leg_outcome"].to_numpy(),
        labels.loc[test_mask, "leg_origin_class"].to_numpy(),
    )
    event_table = pd.DataFrame(event_test.pop("leg_table", []))
    temporal_test = temporal_report(
        y_test,
        proba_test,
        frame.loc[test_mask, "timestamp"].to_numpy(),
        labels.loc[test_mask, "leg_id"].to_numpy(),
        labels.loc[test_mask, "leg_outcome"].to_numpy(),
        labels.loc[test_mask, "leg_origin_class"].to_numpy(),
        bins=config.model.calibration_bins,
        atr=atr[test_mask],
        volatility_cutoffs=atr_cutoffs,
    )
    evaluation: dict[str, Any] = {
        "random_forest": {
            "validation": metrics_validation,
            "test": metrics_test,
        },
        "baseline_validation": baseline_validation_report,
        "baseline_test": baseline_test_report,
        "event_test": event_test,
        "temporal_test": temporal_test,
        "calibration": {
            "validation": calibration_tables(
                y_validation, proba_validation, bins=config.model.calibration_bins
            ),
            "test": calibration_tables(
                y_test, proba_test, bins=config.model.calibration_bins
            ),
        },
    }

    logger.info("Computing feature importance")
    importance = random_forest_importance(rf, list(features.columns))
    importance.to_csv(experiment_dir / "feature_importance.csv", index=False)
    if not skip_plots:
        logger.info("Writing evaluation figures")
        plots.confusion_matrix_figure(
            metrics_test["confusion_matrix"]["rows_true_cols_predicted"],
            STRUCTURAL_CLASSES,
            experiment_dir / "plots" / "confusion_matrix_test.png",
            title="Test confusion matrix (row-normalised)",
        )
        plots.feature_importance_figure(
            importance, experiment_dir / "plots" / "feature_importance.png"
        )
        plots.per_class_metrics_figure(
            metrics_test, experiment_dir / "plots" / "per_class_metrics_test.png"
        )
        plots.temporal_figure(
            temporal_test, experiment_dir / "plots" / "temporal_performance_test.png"
        )
        plots.probability_figures(
            proba_test, y_test, experiment_dir / "plots" / "probability_distributions_test.png"
        )
        prediction_frame = pd.DataFrame(
            {
                "prediction": predict_labels(proba_test),
            }
        )
        plots.example_outcome_figure(
            frame.loc[test_mask].reset_index(drop=True),
            labels.loc[test_mask].reset_index(drop=True),
            prediction_frame,
            experiment_dir / "plots",
        )

    logger.info("Writing machine-readable artifacts")
    artifacts: list[str] = []

    def record(path: Path) -> Path:
        artifacts.append(str(path.relative_to(experiment_dir)))
        return path

    record(write_json(experiment_dir / "training_config.json", config.to_dict()))
    record(write_json(experiment_dir / "reproducibility.json", _reproducibility(paths, config)))
    record(write_json(experiment_dir / "dataset_statistics.json", dataset))
    record(write_json(experiment_dir / "split_statistics.json", split_stats))
    record(write_json(experiment_dir / "preflight_audit.json", audit))
    record(write_json(experiment_dir / "metrics" / "validation_random_forest.json", metrics_validation))
    record(write_json(experiment_dir / "metrics" / "test_random_forest.json", metrics_test))
    record(write_json(experiment_dir / "metrics" / "validation_baseline.json", baseline_validation_report))
    record(write_json(experiment_dir / "metrics" / "test_baseline.json", baseline_test_report))
    record(write_json(experiment_dir / "metrics" / "event_test.json", event_test))
    record(write_json(experiment_dir / "metrics" / "temporal_test.json", temporal_test))
    record(write_json(experiment_dir / "calibration" / "calibration_report.json", evaluation["calibration"]))
    comparison = [
        {
            "model": "random_forest",
            "split": "validation",
            "rows": metrics_validation["rows"],
            "accuracy": metrics_validation["accuracy"],
            "balanced_accuracy": metrics_validation["balanced_accuracy"],
            "macro_f1": metrics_validation["macro_f1"],
            "log_loss": metrics_validation["log_loss"],
            "multiclass_brier": metrics_validation["multiclass_brier"],
        },
        {
            "model": "random_forest",
            "split": "test",
            "rows": metrics_test["rows"],
            "accuracy": metrics_test["accuracy"],
            "balanced_accuracy": metrics_test["balanced_accuracy"],
            "macro_f1": metrics_test["macro_f1"],
            "log_loss": metrics_test["log_loss"],
            "multiclass_brier": metrics_test["multiclass_brier"],
        },
    ]
    record(write_json(experiment_dir / "metrics" / "comparison_table.json", comparison))

    classification_metadata = model_metadata(
        config=config,
        feature_names=list(features.columns),
        train_rows=int(train_mask.sum()),
        train_class_counts=train_class_counts,
        extra={
            "purge_bars": split_result.purge_bars,
            "embargo_bars": split_result.embargo_bars,
            "split_statistics": split_stats,
            "label_diagnostics": {
                key: label_result.diagnostics[key]
                for key in (
                    "legs",
                    "four_class_legs",
                    "completed_legs",
                    "invalidated_legs",
                    "unresolved_legs",
                    "labelled_rows",
                    "unlabelled_rows",
                )
                if key in label_result.diagnostics
            },
        },
    )
    record(write_json(experiment_dir / "models" / "training_metadata.json", classification_metadata))
    record(
        save_structural_model(
            experiment_dir / "models" / "random_forest.joblib",
            rf,
            list(features.columns),
            metadata=classification_metadata,
        )
    )
    record(write_json(experiment_dir / "models" / "feature_manifest.json", {"features": manifest}))
    record(write_json(experiment_dir / "models" / "class_mapping.json", class_mapping()))

    timestamp = frame["timestamp"].astype(str).to_numpy()

    labeled_columns = [
        "leg_id",
        "label",
        "leg_origin_type",
        "leg_origin_class",
        "leg_origin_price",
        "leg_origin_index",
        "leg_origin_confirm_index",
        "leg_expected_destination",
        "leg_actual_destination",
        "leg_outcome",
        "leg_start_index",
        "leg_end_index",
        "leg_bars",
        "leg_elapsed",
        "leg_progress",
        "label_end_index",
        "label_bars",
        "label_exclusion_reason",
        "gap_before_flag",
        "leg_has_gap",
        "leg_gap_count",
    ]
    labeled = labels.loc[:, labeled_columns].copy()
    labeled.insert(0, "timestamp", timestamp)
    labeled.insert(1, "split", split)
    labeled_path = experiment_dir / "data" / "structural_labels.parquet"
    labeled.to_parquet(labeled_path, index=False, compression="zstd")
    record(labeled_path)

    feature_export = features.copy()
    feature_export.insert(0, "timestamp", timestamp)
    feature_export.insert(1, "split", split)
    feature_export.insert(2, "label", label_values)
    feature_path = experiment_dir / "data" / "structural_features.parquet"
    feature_export.to_parquet(feature_path, index=False, compression="zstd")
    record(feature_path)

    def prediction_frame(proba, mask, baseline_prediction, baseline_available, split_name):
        frame_out = pd.DataFrame(
            {
                "timestamp": timestamp[mask],
                "leg_id": labels.loc[mask, "leg_id"].to_numpy(),
                "label": label_values[mask],
                "leg_outcome": labels.loc[mask, "leg_outcome"].to_numpy(),
                "leg_origin_class": labels.loc[mask, "leg_origin_class"].to_numpy(),
                "prediction": predict_labels(proba),
                "confidence": proba.max(axis=1),
                "baseline_prediction": baseline_prediction,
                "baseline_available": baseline_available,
                "correct": predict_labels(proba) == label_values[mask],
                "split": split_name,
            }
        )
        for index, name in enumerate(STRUCTURAL_CLASSES):
            frame_out[f"probability_{name}"] = proba[:, index]
        return frame_out

    validation_predictions = prediction_frame(
        proba_validation, validation_mask, baseline_validation, baseline_validation_available, "validation"
    )
    test_predictions = prediction_frame(
        proba_test, test_mask, baseline_test, baseline_test_available, "test"
    )
    validation_path = experiment_dir / "data" / "predictions_validation.parquet"
    test_path = experiment_dir / "data" / "predictions_test.parquet"
    validation_predictions.to_parquet(validation_path, index=False, compression="zstd")
    test_predictions.to_parquet(test_path, index=False, compression="zstd")
    record(validation_path)
    record(test_path)
    if not event_table.empty:
        event_path = experiment_dir / "metrics" / "event_test_legs.parquet"
        event_table.to_parquet(event_path, index=False, compression="zstd")
        record(event_path)

    # Reports that depend on the trained model.
    runtime_seconds = float(time.perf_counter() - started)
    (experiment_dir / "training_report.md").write_text(
        reports.training_report(
            config,
            dataset,
            label_result.diagnostics,
            split_stats,
            comparison,
            baseline_test_report,
            importance,
            runtime_seconds,
        ),
        encoding="utf-8",
    )
    (experiment_dir / "evaluation_report.md").write_text(
        reports.evaluation_report(evaluation), encoding="utf-8"
    )
    artifacts.extend(
        [
            "structural_label_specification.md",
            "label_validation_report.md",
            "feature_specification.md",
            "leakage_audit_report.md",
            "training_report.md",
            "evaluation_report.md",
            "feature_importance.csv",
        ]
    )
    if not skip_plots:
        artifacts.extend(
            str(path.relative_to(experiment_dir))
            for path in sorted((experiment_dir / "plots").glob("*.png"))
        )
    artifacts = sorted(set(artifacts))
    (experiment_dir / "executive_summary.md").write_text(
        reports.executive_summary(
            config,
            dataset,
            label_result.diagnostics,
            split_stats,
            evaluation,
            audit,
            runtime_seconds,
            artifacts,
        ),
        encoding="utf-8",
    )
    artifacts = sorted(set(artifacts + ["executive_summary.md"]))

    # Checksums for every written artifact except the checksum file itself.
    checksum_lines = []
    for path in sorted(experiment_dir.rglob("*")):
        if path.is_file() and path.name not in {"checksums.sha256", "training_log.txt"}:
            checksum_lines.append(f"{_sha256(path)}  {path.relative_to(experiment_dir)}")
    (experiment_dir / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    artifacts.append("checksums.sha256")
    write_json(
        experiment_dir / "artifact_manifest.json",
        {"artifacts": sorted(set(artifacts)), "runtime_seconds": runtime_seconds},
    )

    logger.info("Experiment complete in %.1f s", runtime_seconds)
    return StructuralResult(
        experiment_dir=experiment_dir,
        config=config,
        dataset_statistics=dataset,
        label_diagnostics=label_result.diagnostics,
        split_statistics=split_stats,
        evaluation=evaluation,
        artifacts=sorted(set(artifacts + ["artifact_manifest.json", "checksums.sha256"])),
    )
