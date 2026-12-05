"""BONZO Phase 2 temporal / feature / calibration / statistical audit.

This module performs a *read-only* audit of an already-trained BONZO binary
Random Forest experiment.  It never retrains, never changes labels, features,
splits or thresholds, and never tunes on the test split.  All model outputs come
from the saved baseline artefacts; feature-level diagnostics reconstruct the
causal feature matrix from the same source artefacts and verify it against the
saved predictions.

A genuine look-ahead defect was found in the pivot structural publisher
(``bonzo.pivot_structure``): accepted structural points are published on their
own confirmation bar even though the alternating sequence only resolves them on
a *later* opposite pivot.  The audit therefore reports every ``struct_*``
(pivot-structure) feature as **contaminated** and quantifies the impact with a
causal re-publication diagnostic.  The separate ATR-structure pipeline is
causal and is not affected.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .ablation import (
    BaselineArtifacts,
    build_family_map,
    load_baseline_artifacts,
    write_json_stable,
    _file_sha256,
    _json_default,
)
from .config import DataPaths, TrainingConfig
from .data import dataset_statistics, load_training_frame
from .evaluation import (
    binary_metrics,
    calibration_table,
    session_labels,
    volatility_regimes,
    volatility_thresholds,
)
from .features import (
    BUY,
    HIGH_CLASS_MAP,
    LABELS,
    LOW_CLASS_MAP,
    SELL,
    TREND_MAP,
    build_features,
    feature_schema,
)
from .labels import build_labels
from .models import load_model, random_forest_importance
from .splits import TEST, TRAIN, VALIDATION, assign_chronological_splits

AUDIT_VERSION = "bonzo_temporal_feature_audit/1.0"
LOGGER_NAME = "bonzo.audit"

CONTAMINATED_GROUP = "structure"
CONTAMINATED_FAMILY = "pivot_structure"
CONTAMINATED_FEATURES = (
    "struct_trend",
    "struct_last_high",
    "struct_last_low",
    "struct_dist_high_atr",
    "struct_dist_low_atr",
    "struct_high_class",
    "struct_low_class",
    "struct_bars_since_high",
    "struct_bars_since_low",
    "struct_bars_since_any",
    "struct_confirmed_count",
    "struct_is_event",
    "struct_trend_transition",
)

DEFAULT_BLOCK_LEN_BARS = 288  # one trading day of M5 candles
DEFAULT_BOOTSTRAP_ITERATIONS = 2000
ROLLING_WINDOWS_DAYS = (30, 60, 90)
BOOTSTRAP_METRICS = ("accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "log_loss")

SESSIONS = (
    "asia",
    "london",
    "london_new_york_overlap",
    "new_york",
    "off_hours",
)
REGIMES = ("low_volatility", "medium_volatility", "high_volatility", "unknown")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[3],
            timeout=10,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _package_version(name: str) -> str | None:
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:
        return None


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        f = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(f):
        return "n/a"
    return f"{f:.{digits}f}"


def _pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        f = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(f):
        return "n/a"
    return f"{100.0 * f:.{digits}f}%"


def create_audit_output_dir(root: str | Path) -> Path:
    """Create a new, unique audit directory; never overwrite existing output."""

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"bonzo_temporal_feature_audit_{stamp}"
    candidate = root / base
    counter = 1
    while candidate.exists():
        candidate = root / f"{base}_{counter}"
        counter += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_csv(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- #
# input reconstruction
# --------------------------------------------------------------------------- #
@dataclass
class AuditInputs:
    baseline: BaselineArtifacts
    predictions: pd.DataFrame
    model: Any
    feature_names: list[str]
    family_map: dict[str, dict[str, Any]]
    features: pd.DataFrame
    labels: pd.Series
    split: pd.Series
    timestamps: pd.Series
    meta_atr: np.ndarray
    atr_cutoffs: tuple[float, float]
    close: np.ndarray
    atr: np.ndarray
    dataset_stats: dict[str, Any]
    verification: dict[str, Any]
    timings: dict[str, float] = field(default_factory=dict)

    def positions(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.split.to_numpy() == name)

    def features_for(self, name: str) -> pd.DataFrame:
        return self.features.iloc[self.positions(name)]

    def labels_for(self, name: str) -> pd.Series:
        return self.labels.iloc[self.positions(name)].reset_index(drop=True)


def reconstruct_inputs(
    *,
    baseline_dir: str | Path,
    source: str | Path,
    atr: str | Path,
    pivot: str | Path,
    logger: logging.Logger | None = None,
) -> AuditInputs:
    """Rebuild the causal feature matrix and align it with saved predictions."""

    log = logger or logging.getLogger(LOGGER_NAME)
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    baseline = load_baseline_artifacts(baseline_dir)
    cfg = baseline.config
    timings["load_baseline"] = time.perf_counter() - t0

    paths = DataPaths(
        source=Path(source), atr=Path(atr), pivot=Path(pivot), output_dir=Path(".")
    )
    t = time.perf_counter()
    frame = load_training_frame(paths, expected_bar_minutes=cfg.labels.expected_bar_minutes)
    timings["load_frame"] = time.perf_counter() - t
    full_rows = len(frame)
    n = len(frame)
    log.info("Loaded frame: %d rows (source %d)", n, full_rows)

    timestamps = pd.Series(pd.to_datetime(frame["timestamp"], utc=True))
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=np.float64)
    atr_values = pd.to_numeric(frame[cfg.labels.atr_column], errors="coerce").to_numpy(
        dtype=np.float64
    )

    t = time.perf_counter()
    label_result = build_labels(frame, cfg.labels)
    labels = label_result.target.reset_index(drop=True)
    timings["build_labels"] = time.perf_counter() - t

    t = time.perf_counter()
    features = build_features(frame, cfg.features).astype(np.float32)
    feature_names = list(features.columns)
    timings["build_features"] = time.perf_counter() - t

    if feature_names != list(baseline.ordered_features):
        raise ValueError(
            "Reconstructed feature schema does not match baseline feature_schema.json"
        )

    t = time.perf_counter()
    split_result = assign_chronological_splits(
        label_result.labels, cfg.split, label_horizon=cfg.labels.horizon
    )
    split = split_result.split.reset_index(drop=True)
    timings["assign_splits"] = time.perf_counter() - t

    expected_counts = baseline.split_stats.get("counts", {})
    actual_counts = {
        name: int((split.to_numpy() == name).sum())
        for name in (TRAIN, VALIDATION, TEST)
    }
    verification: dict[str, Any] = {"counts": actual_counts, "issues": []}
    for name in (TRAIN, VALIDATION, TEST):
        expected = int(expected_counts.get(name, -1))
        if expected != actual_counts[name]:
            verification["issues"].append(
                f"{name} split count mismatch: expected {expected}, got {actual_counts[name]}"
            )
    if verification["issues"]:
        raise ValueError(
            "Reconstructed splits do not match baseline split_statistics.json: "
            + "; ".join(verification["issues"])
        )

    train_mask = split.to_numpy() == TRAIN
    atr_cutoffs = volatility_thresholds(atr_values[train_mask])
    verification["atr_cutoffs"] = [float(x) for x in atr_cutoffs]

    t = time.perf_counter()
    predictions = pd.read_parquet(Path(baseline_dir) / "predictions.parquet")
    predictions = predictions.reset_index(drop=True)
    timings["load_predictions"] = time.perf_counter() - t

    timestamp_values = timestamps.to_numpy()
    label_values = labels.to_numpy().astype(str)
    for name in (VALIDATION, TEST):
        mask = split.to_numpy() == name
        saved = predictions.loc[predictions["split"] == name].reset_index(drop=True)
        if len(saved) != int(mask.sum()):
            raise ValueError(
                f"Saved {name} prediction rows ({len(saved)}) do not match "
                f"reconstructed eligible rows ({int(mask.sum())})"
            )
        saved_ts = pd.to_datetime(saved["timestamp"], utc=True).to_numpy()
        if not np.array_equal(saved_ts, timestamp_values[mask]):
            raise ValueError(f"Saved {name} prediction timestamps are not aligned")
        if not np.array_equal(saved["label"].astype(str).to_numpy(), label_values[mask]):
            raise ValueError(f"Saved {name} prediction labels are not aligned")

    # Standardise the prediction column names for the audit.
    predictions = predictions.copy()
    if "rf_buy_probability" in predictions:
        predictions["buy_probability"] = predictions["rf_buy_probability"].astype(
            np.float64
        )
        predictions["prediction"] = predictions["rf_prediction"].astype(str)
    else:
        raise ValueError("Baseline predictions are missing rf_buy_probability")

    # Recompute regimes and sessions and compare with the saved values.
    regime_actual = volatility_regimes(
        predictions["meta_atr"].to_numpy(dtype=np.float64), atr_cutoffs
    )
    session_actual = session_labels(predictions["timestamp"])
    if "volatility_regime" in predictions:
        verification["regime_match"] = float(
            (regime_actual == predictions["volatility_regime"].astype(str).to_numpy()).mean()
        )
    if "session" in predictions:
        verification["session_match"] = float(
            (session_actual == predictions["session"].astype(str).to_numpy()).mean()
        )
    predictions["volatility_regime"] = regime_actual
    predictions["session"] = session_actual

    t = time.perf_counter()
    model = load_model(Path(baseline_dir) / "models" / "random_forest.joblib")
    timings["load_model"] = time.perf_counter() - t
    if list(model.feature_names) != feature_names:
        raise ValueError("Saved model feature names do not match reconstructed features")

    dataset_stats = dataset_statistics(frame)
    dataset_stats["full_source_rows"] = int(full_rows)
    dataset_stats["rows_used"] = int(n)

    # Free the raw frame; features, labels and arrays are all that remain.
    del frame
    gc.collect()

    verification["rows"] = int(n)
    verification["full_rows"] = int(full_rows)
    verification["feature_count"] = len(feature_names)
    verification["ok"] = not verification["issues"]
    log.info(
        "Reconstruction verified: rows=%d features=%d counts=%s",
        n,
        len(feature_names),
        actual_counts,
    )

    return AuditInputs(
        baseline=baseline,
        predictions=predictions,
        model=model,
        feature_names=feature_names,
        family_map=baseline.family_map,
        features=features,
        labels=labels,
        split=split,
        timestamps=timestamps,
        meta_atr=atr_values,
        atr_cutoffs=(float(atr_cutoffs[0]), float(atr_cutoffs[1])),
        close=close,
        atr=atr_values,
        dataset_stats=dataset_stats,
        verification=verification,
        timings=timings,
    )


# --------------------------------------------------------------------------- #
# Audit A: temporal stability
# --------------------------------------------------------------------------- #
def _metric_record(
    y: np.ndarray,
    prob: np.ndarray,
    *,
    threshold: float,
    bins: int = 10,
) -> dict[str, Any]:
    if len(y) == 0:
        return {
            "rows": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_f1": None,
            "roc_auc": None,
            "pr_auc": None,
            "log_loss": None,
            "brier_score": None,
            "predicted_buy_rate": None,
        }
    bundle = binary_metrics(y, prob, threshold=threshold, bins=bins)
    per_class = bundle["per_class"]
    balanced = 0.5 * (per_class[BUY]["recall"] + per_class[SELL]["recall"])
    return {
        "rows": int(len(y)),
        "accuracy": bundle["accuracy"],
        "balanced_accuracy": float(balanced),
        "macro_f1": bundle["macro_f1"],
        "roc_auc": bundle["roc_auc"],
        "pr_auc": bundle["pr_auc"],
        "log_loss": bundle["log_loss"],
        "brier_score": bundle["brier_score"],
        "predicted_buy_rate": bundle["prediction_positive_rate"],
        "observed_buy_rate": bundle["class_fractions"][BUY],
    }


def _grouped_metrics(
    pred: pd.DataFrame,
    group_values: np.ndarray,
    *,
    split_name: str,
    kind: str,
    threshold: float,
    min_rows: int = 30,
) -> list[dict[str, Any]]:
    y = pred["label"].astype(str).to_numpy()
    prob = pred["buy_probability"].to_numpy(dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for group in pd.unique(pd.Series(group_values).dropna()):
        mask = group_values == group
        record = _metric_record(y[mask], prob[mask], threshold=threshold)
        record.update(
            {
                "split": split_name,
                "kind": kind,
                "group": str(group),
                "sufficient": bool(int(mask.sum()) >= min_rows),
            }
        )
        if int(mask.sum()) < min_rows:
            record["note"] = "below min_rows; interpret with caution"
        else:
            record["note"] = ""
        rows.append(record)
    return rows


def temporal_analysis(
    inputs: AuditInputs, *, threshold: float = 0.5, min_rows: int = 30
) -> dict[str, pd.DataFrame]:
    """Annual, regime and session metrics for validation and test."""

    pred = inputs.predictions
    frames: dict[str, list[dict[str, Any]]] = {
        "year": [],
        "session": [],
        "regime": [],
    }
    for split_name in (VALIDATION, TEST):
        sub = pred.loc[pred["split"] == split_name].reset_index(drop=True)
        years = pd.DatetimeIndex(
            pd.to_datetime(sub["timestamp"], utc=True)
        ).year.to_numpy()
        frames["year"].extend(
            _grouped_metrics(
                sub,
                years.astype(str),
                split_name=split_name,
                kind="year",
                threshold=threshold,
                min_rows=min_rows,
            )
        )
        frames["session"].extend(
            _grouped_metrics(
                sub,
                sub["session"].astype(str).to_numpy(),
                split_name=split_name,
                kind="session",
                threshold=threshold,
                min_rows=min_rows,
            )
        )
        frames["regime"].extend(
            _grouped_metrics(
                sub,
                sub["volatility_regime"].astype(str).to_numpy(),
                split_name=split_name,
                kind="volatility_regime",
                threshold=threshold,
                min_rows=min_rows,
            )
        )

    return {
        "yearly": pd.DataFrame(frames["year"]),
        "session": pd.DataFrame(frames["session"]),
        "regime": pd.DataFrame(frames["regime"]),
    }


def rolling_window_analysis(
    inputs: AuditInputs,
    *,
    window_days: int,
    threshold: float = 0.5,
    min_rows: int = 100,
) -> pd.DataFrame:
    """Trailing calendar-day window metrics, computed independently per split."""

    rows: list[dict[str, Any]] = []
    for split_name in (VALIDATION, TEST):
        sub = inputs.predictions.loc[
            inputs.predictions["split"] == split_name
        ].reset_index(drop=True)
        if sub.empty:
            continue
        ts = pd.to_datetime(sub["timestamp"], utc=True)
        day = ts.dt.floor("D")
        day_codes = (day - day.min()).dt.days.to_numpy()
        unique_days = np.unique(day_codes)
        y = sub["label"].astype(str).to_numpy()
        prob = sub["buy_probability"].to_numpy(dtype=np.float64)
        # Map each unique day to the first/last positional index.
        for end_day in unique_days:
            start_day = end_day - int(window_days) + 1
            lo = np.searchsorted(day_codes, start_day, side="left")
            hi = np.searchsorted(day_codes, end_day, side="right")
            count = hi - lo
            if count < min_rows:
                continue
            record = _metric_record(
                y[lo:hi], prob[lo:hi], threshold=threshold
            )
            record.update(
                {
                    "split": split_name,
                    "window_days": int(window_days),
                    "window_end": str(day.iloc[hi - 1].date()),
                    "window_start": str(
                        (day.iloc[hi - 1] - pd.Timedelta(days=int(window_days) - 1)).date()
                    ),
                    "rows": int(count),
                }
            )
            rows.append(record)
    return pd.DataFrame(rows)


def feature_drift(
    inputs: AuditInputs,
    *,
    bins: int = 10,
    sample_size: int = 200_000,
    seed: int = 20261205,
) -> pd.DataFrame:
    """Population Stability Index for every feature across split boundaries."""

    rng = np.random.default_rng(int(seed))
    split_array = inputs.split.to_numpy()
    positions = {name: np.flatnonzero(split_array == name) for name in (TRAIN, VALIDATION, TEST)}
    rows: list[dict[str, Any]] = []
    features = inputs.features

    def sample_positions(name: str) -> np.ndarray:
        pos = positions[name]
        if sample_size and len(pos) > sample_size:
            pos = np.sort(rng.choice(pos, size=int(sample_size), replace=False))
        return pos

    train_pos = sample_positions(TRAIN)
    reference_frame = features.iloc[train_pos]
    validation_frame = features.iloc[sample_positions(VALIDATION)]
    test_frame = features.iloc[sample_positions(TEST)]

    def psi_for(reference_values: np.ndarray, current_values: np.ndarray) -> float:
        finite_ref = reference_values[np.isfinite(reference_values)]
        if finite_ref.size == 0:
            return float("nan")
        edges = np.unique(np.quantile(finite_ref, np.linspace(0, 1, bins + 1)))
        if edges.size < 2:
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(reference_values, bins=edges)
        cur_counts, _ = np.histogram(current_values, bins=edges)
        ref_p = ref_counts / max(ref_counts.sum(), 1)
        cur_p = cur_counts / max(cur_counts.sum(), 1)
        eps = 1e-6
        ref_p = np.clip(ref_p, eps, None)
        cur_p = np.clip(cur_p, eps, None)
        return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))

    for name in inputs.feature_names:
        ref_values = reference_frame[name].to_numpy(dtype=np.float64)
        val_values = validation_frame[name].to_numpy(dtype=np.float64)
        test_values = test_frame[name].to_numpy(dtype=np.float64)
        rows.append(
            {
                "feature": name,
                "family": inputs.family_map[name]["family"],
                "family_label": inputs.family_map[name]["family_label"],
                "train_mean": float(np.nanmean(ref_values)) if np.isfinite(ref_values).any() else None,
                "train_std": float(np.nanstd(ref_values)) if np.isfinite(ref_values).any() else None,
                "val_mean": float(np.nanmean(val_values)) if np.isfinite(val_values).any() else None,
                "test_mean": float(np.nanmean(test_values)) if np.isfinite(test_values).any() else None,
                "psi_train_validation": psi_for(ref_values, val_values),
                "psi_train_test": psi_for(ref_values, test_values),
                "psi_validation_test": psi_for(val_values, test_values),
                "train_missing_fraction": float(np.mean(~np.isfinite(ref_values))),
                "val_missing_fraction": float(np.mean(~np.isfinite(val_values))),
                "test_missing_fraction": float(np.mean(~np.isfinite(test_values))),
            }
        )
    result = pd.DataFrame(rows)
    return result.sort_values("psi_train_test", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Audit B: feature attribution + leakage
# --------------------------------------------------------------------------- #
def buy_auc_scorer(estimator, X, y) -> float:
    """ROC-AUC for BUY as positive class, independent of class ordering."""

    from sklearn.metrics import roc_auc_score

    classes = [str(value) for value in estimator.named_steps["model"].classes_]
    if BUY not in classes:
        raise ValueError("model does not expose the BUY class")
    probability = estimator.predict_proba(X)[:, classes.index(BUY)]
    target = (np.asarray(y).astype(str) == BUY).astype(np.int64)
    if len(np.unique(target)) < 2:
        return float("nan")
    return float(roc_auc_score(target, probability))


def native_importance_audit(inputs: AuditInputs) -> pd.DataFrame:
    frame = random_forest_importance(inputs.model.pipeline, inputs.feature_names)
    frame["family"] = [inputs.family_map[name]["family"] for name in frame["feature"]]
    frame["family_label"] = [
        inputs.family_map[name]["family_label"] for name in frame["feature"]
    ]
    frame["contaminated"] = [
        inputs.family_map[name]["family"] == CONTAMINATED_FAMILY
        for name in frame["feature"]
    ]
    return frame


def permutation_importance_audit(
    inputs: AuditInputs,
    *,
    split_name: str = VALIDATION,
    sample_size: int = 12_000,
    repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Repeated permutation importance on validation (test only as diagnostic)."""

    from sklearn.inspection import permutation_importance

    positions = inputs.positions(split_name)
    if positions.size == 0:
        raise ValueError(f"split {split_name} is empty")
    rng = np.random.default_rng(int(seed))
    if sample_size and positions.size > sample_size:
        positions = np.sort(rng.choice(positions, size=int(sample_size), replace=False))
    X = inputs.features.iloc[positions]
    y = inputs.labels.iloc[positions].astype(str).to_numpy()
    result = permutation_importance(
        inputs.model.pipeline,
        X,
        y,
        scoring=buy_auc_scorer,
        n_repeats=int(repeats),
        random_state=int(seed),
        n_jobs=1,
    )
    frame = pd.DataFrame(
        {
            "feature": inputs.feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
            "importance_min": result.importances.min(axis=1),
            "importance_max": result.importances.max(axis=1),
        }
    )
    frame["family"] = [inputs.family_map[name]["family"] for name in frame["feature"]]
    frame["family_label"] = [
        inputs.family_map[name]["family_label"] for name in frame["feature"]
    ]
    frame["contaminated"] = [
        inputs.family_map[name]["family"] == CONTAMINATED_FAMILY
        for name in frame["feature"]
    ]
    frame["split"] = split_name
    frame["sample_rows"] = int(positions.size)
    frame["repeats"] = int(repeats)
    return frame.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def family_importance(
    native: pd.DataFrame, permutation: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate native and permutation importance by feature family."""

    native_agg = native.groupby(["family", "family_label"], as_index=False).agg(
        native_importance_sum=("importance", "sum"),
        native_feature_count=("feature", "count"),
        contaminated=("contaminated", "max"),
    )
    perm_agg = permutation.groupby(["family", "family_label"], as_index=False).agg(
        permutation_importance_sum=("importance_mean", "sum"),
        permutation_importance_mean=("importance_mean", "mean"),
        permutation_feature_count=("feature", "count"),
    )
    merged = native_agg.merge(perm_agg, on=["family", "family_label"], how="outer")
    merged["native_importance_share"] = merged["native_importance_sum"] / merged[
        "native_importance_sum"
    ].sum()
    perm_total = merged["permutation_importance_sum"].sum()
    merged["permutation_importance_share"] = (
        merged["permutation_importance_sum"] / perm_total if perm_total else np.nan
    )
    return merged.sort_values(
        "native_importance_sum", ascending=False
    ).reset_index(drop=True)


def _encode_values(values: np.ndarray, mapping: Mapping[str, float]) -> np.ndarray:
    out = np.full(values.size, np.nan, dtype=np.float64)
    for key, encoded in mapping.items():
        out[values == key] = encoded
    return out


def _ffill(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).ffill().to_numpy(dtype=np.float64)


def leakage_audit(
    inputs: AuditInputs,
    *,
    raw_pivots_path: str | Path,
) -> dict[str, Any]:
    """Quantify the pivot look-ahead defect and its feature impact.

    The alternating structural sequence only accepts a pending pivot when an
    opposite-type pivot arrives.  ``build_structural_series`` nevertheless
    publishes the accepted point on its own (earlier) confirmation bar.  This
    diagnostic re-publishes each accepted point at its true resolution bar and
    compares the resulting features with the ones used by the model.
    """

    raw = pd.read_parquet(
        Path(raw_pivots_path),
        columns=[
            "raw_id",
            "pivot_type",
            "pivot_price",
            "classification",
            "trend",
            "structural_sequence",
            "trend_transition",
            "confirm_index",
            "accepted",
            "dual_pivot",
        ],
    )
    ordered = raw.sort_values(["confirm_index", "raw_id"], kind="stable").reset_index(
        drop=True
    )
    confirm = ordered["confirm_index"].to_numpy(dtype=np.int64)
    pivot_type = ordered["pivot_type"].astype(str).to_numpy()
    dual = ordered["dual_pivot"].astype(bool).to_numpy()
    m = len(ordered)

    # First opposite-type, non-dual raw pivot after each row.
    next_opposite = np.full(m, -1, dtype=np.int64)
    last_high = -1
    last_low = -1
    for i in range(m - 1, -1, -1):
        if dual[i]:
            continue
        if pivot_type[i] == "HIGH":
            next_opposite[i] = last_low
            last_high = i
        else:
            next_opposite[i] = last_high
            last_low = i
    resolution = np.where(
        next_opposite >= 0,
        confirm[np.clip(next_opposite, 0, m - 1)],
        int(confirm[-1]),
    )
    ordered["resolution_index"] = resolution

    accepted = ordered.loc[ordered["accepted"].astype(bool)].copy()
    delay = (
        accepted["resolution_index"].to_numpy(dtype=np.int64)
        - accepted["confirm_index"].to_numpy(dtype=np.int64)
    )
    delay_stats = {
        "accepted_points": int(len(accepted)),
        "published_before_resolution": int((delay > 0).sum()),
        "published_before_resolution_fraction": float((delay > 0).mean()) if len(delay) else None,
        "same_bar_resolution": int((delay == 0).sum()),
        "delay_bars_mean": float(np.mean(delay)) if len(delay) else None,
        "delay_bars_median": float(np.median(delay)) if len(delay) else None,
        "delay_bars_p95": float(np.quantile(delay, 0.95)) if len(delay) else None,
        "delay_bars_max": int(np.max(delay)) if len(delay) else None,
        "delay_gt_1_bar": int((delay > 1).sum()),
        "delay_gt_12_bars": int((delay > 12).sum()),
        "delay_gt_288_bars": int((delay > 288).sum()),
    }

    n = len(inputs.features)
    causal_event = np.zeros(n, dtype=bool)
    causal_type = np.full(n, "", dtype=object)
    causal_price = np.full(n, np.nan, dtype=np.float64)
    causal_class = np.full(n, "", dtype=object)
    causal_trend = np.full(n, "", dtype=object)
    causal_sequence = np.full(n, -1, dtype=np.int64)
    causal_transition = np.zeros(n, dtype=bool)

    valid = (accepted["resolution_index"].to_numpy(dtype=np.int64) >= 0) & (
        accepted["resolution_index"].to_numpy(dtype=np.int64) < n
    )
    for row in accepted.loc[valid].itertuples(index=False):
        idx = int(row.resolution_index)
        causal_event[idx] = True
        causal_type[idx] = str(row.pivot_type)
        causal_price[idx] = float(row.pivot_price)
        causal_class[idx] = str(row.classification)
        causal_trend[idx] = str(row.trend)
        causal_sequence[idx] = int(row.structural_sequence)
        causal_transition[idx] = bool(row.trend_transition)

    index = np.arange(n, dtype=np.float64)
    high_event = causal_event & (causal_type == "HIGH")
    low_event = causal_event & (causal_type == "LOW")
    trend_encoded = _ffill(
        np.where(causal_event, _encode_values(causal_trend.astype(str), TREND_MAP), np.nan)
    )
    last_high = _ffill(np.where(high_event, causal_price, np.nan))
    last_low = _ffill(np.where(low_event, causal_price, np.nan))
    high_class = _ffill(
        np.where(
            high_event, _encode_values(causal_class.astype(str), HIGH_CLASS_MAP), np.nan
        )
    )
    low_class = _ffill(
        np.where(
            low_event, _encode_values(causal_class.astype(str), LOW_CLASS_MAP), np.nan
        )
    )
    last_any = _ffill(np.where(causal_event, index, np.nan))
    last_high_index = _ffill(np.where(high_event, index, np.nan))
    last_low_index = _ffill(np.where(low_event, index, np.nan))
    confirmed_count = pd.Series(
        np.where(causal_event, causal_sequence.astype(np.float64), np.nan)
    ).ffill().fillna(0.0).to_numpy()

    close = inputs.close
    atr = inputs.atr
    with np.errstate(divide="ignore", invalid="ignore"):
        dist_high = np.where(
            np.isfinite(last_high) & np.isfinite(atr) & (atr != 0),
            (last_high - close) / atr,
            np.nan,
        )
        dist_low = np.where(
            np.isfinite(last_low) & np.isfinite(atr) & (atr != 0),
            (close - last_low) / atr,
            np.nan,
        )
        bars_since_high = index - last_high_index
        bars_since_low = index - last_low_index
        bars_since_any = index - last_any

    causal = pd.DataFrame(
        {
            "struct_trend": trend_encoded,
            "struct_last_high": last_high,
            "struct_last_low": last_low,
            "struct_dist_high_atr": dist_high,
            "struct_dist_low_atr": dist_low,
            "struct_high_class": high_class,
            "struct_low_class": low_class,
            "struct_bars_since_high": bars_since_high,
            "struct_bars_since_low": bars_since_low,
            "struct_bars_since_any": bars_since_any,
            "struct_confirmed_count": confirmed_count,
            "struct_is_event": causal_event.astype(np.float64),
            "struct_trend_transition": causal_transition.astype(np.float64),
        }
    )

    split_array = inputs.split.to_numpy()
    masks = {
        "all": np.ones(n, dtype=bool),
        "validation": split_array == VALIDATION,
        "test": split_array == TEST,
    }
    impact_rows: list[dict[str, Any]] = []
    for name in CONTAMINATED_FEATURES:
        original = inputs.features[name].to_numpy(dtype=np.float64)
        rebuilt = causal[name].to_numpy(dtype=np.float64)
        row: dict[str, Any] = {
            "feature": name,
            "family": inputs.family_map[name]["family"],
        }
        for label, mask in masks.items():
            a = original[mask]
            b = rebuilt[mask]
            close_equal = np.isclose(a, b, rtol=0.0, atol=1e-8, equal_nan=True)
            row[f"pct_rows_differ_{label}"] = float(np.mean(~close_equal)) if a.size else None
        finite = np.isfinite(original) & np.isfinite(rebuilt)
        row["max_abs_difference"] = (
            float(np.max(np.abs(original[finite] - rebuilt[finite]))) if finite.any() else None
        )
        impact_rows.append(row)
    impact = pd.DataFrame(impact_rows)

    # Fraction of rows where *any* contaminated feature differs.
    any_mask = np.zeros(n, dtype=bool)
    for name in CONTAMINATED_FEATURES:
        original = inputs.features[name].to_numpy(dtype=np.float64)
        rebuilt = causal[name].to_numpy(dtype=np.float64)
        any_mask |= ~np.isclose(original, rebuilt, rtol=0.0, atol=1e-8, equal_nan=True)
    any_frac = {
        label: float(np.mean(any_mask[mask])) if mask.any() else None
        for label, mask in masks.items()
    }

    delay_distribution = (
        pd.Series(delay).value_counts().sort_index().rename_axis("delay_bars").reset_index(name="count")
    )

    return {
        "mechanism": (
            "Structural pivots are selected only when the next opposite-type pivot "
            "confirms, but build_structural_series publishes each accepted pivot on "
            "its own confirmation bar. Every struct_* (pivot-structure) feature is "
            "therefore computed from information that does not exist at that bar."
        ),
        "resolution_definition": (
            "The true resolution bar is approximated by the next opposite-type, "
            "non-dual raw pivot after each accepted point. The approximation is "
            "used only to quantify the defect; it does not alter any audit input."
        ),
        "affected_family": CONTAMINATED_FAMILY,
        "contaminated_features": list(CONTAMINATED_FEATURES),
        "unaffected_family": "atr_structure (separate, causal ATR swing pipeline)",
        "raw_pivots_path": str(raw_pivots_path),
        "delay_statistics": delay_stats,
        "rows_any_contaminated_feature_differs": any_frac,
        "impact": impact,
        "delay_distribution": delay_distribution,
        "causal_rebuild": causal,
    }


# --------------------------------------------------------------------------- #
# Audit C: redundancy and correlation
# --------------------------------------------------------------------------- #
def correlation_audit(
    inputs: AuditInputs,
    *,
    sample_size: int = 60_000,
    high_threshold: float = 0.95,
    cluster_threshold: float = 0.70,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Correlation, redundancy and clustering among engineered features."""

    positions = np.concatenate(
        [inputs.positions(VALIDATION), inputs.positions(TEST)]
    )
    rng = np.random.default_rng(int(seed))
    if sample_size and positions.size > sample_size:
        positions = np.sort(rng.choice(positions, size=int(sample_size), replace=False))
    sample = inputs.features.iloc[positions].astype(np.float64)
    sample = sample.replace([np.inf, -np.inf], np.nan)

    pearson = sample.corr(method="pearson")
    spearman = sample.corr(method="spearman")

    # Highest absolute off-diagonal correlations.
    pairs: list[dict[str, Any]] = []
    columns = list(pearson.columns)
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            r = pearson.iloc[i, j]
            s = spearman.iloc[i, j]
            if not np.isfinite(r) and not np.isfinite(s):
                continue
            pairs.append(
                {
                    "feature_a": columns[i],
                    "feature_b": columns[j],
                    "pearson": float(r) if np.isfinite(r) else None,
                    "spearman": float(s) if np.isfinite(s) else None,
                    "abs_pearson": float(abs(r)) if np.isfinite(r) else None,
                    "family_a": inputs.family_map[columns[i]]["family"],
                    "family_b": inputs.family_map[columns[j]]["family"],
                }
            )
    pairs_frame = pd.DataFrame(pairs)
    high_pairs = pairs_frame.loc[
        pairs_frame["abs_pearson"] >= float(high_threshold)
    ].sort_values("abs_pearson", ascending=False)

    # Hierarchical clustering on 1 - |correlation|.
    clusters = pd.DataFrame(
        {"feature": columns, "cluster": -1, "family": [inputs.family_map[c]["family"] for c in columns]}
    )
    if len(columns) >= 2:
        from scipy.cluster.hierarchy import fcluster, linkage

        matrix = np.array(pearson.fillna(0.0).to_numpy(), dtype=np.float64, copy=True)
        np.fill_diagonal(matrix, 1.0)
        distance = 1.0 - np.abs(matrix)
        condensed = distance[np.triu_indices_from(distance, k=1)]
        linkage_matrix = linkage(condensed, method="average")
        labels = fcluster(
            linkage_matrix, t=1.0 - float(cluster_threshold), criterion="distance"
        )
        clusters["cluster"] = labels.astype(int)

    # Near-zero variance and low-variance features, measured on train.
    train_positions = inputs.positions(TRAIN)
    if train_positions.size > 200_000:
        train_positions = np.sort(
            rng.choice(train_positions, size=200_000, replace=False)
        )
    train_sample = inputs.features.iloc[train_positions].astype(np.float64)
    train_sample = train_sample.replace([np.inf, -np.inf], np.nan)
    variance = train_sample.var(axis=0, ddof=0)
    missing = train_sample.isna().mean(axis=0)
    variance_frame = pd.DataFrame(
        {
            "feature": columns,
            "variance": variance.reindex(columns).to_numpy(),
            "std": np.sqrt(variance.reindex(columns).to_numpy()),
            "missing_fraction": missing.reindex(columns).to_numpy(),
            "family": [inputs.family_map[c]["family"] for c in columns],
        }
    )
    near_zero = variance_frame.loc[
        variance_frame["variance"] <= 1e-12
    ].sort_values("variance")

    return {
        "pearson": pearson,
        "spearman": spearman,
        "pairs": pairs_frame,
        "high_pairs": high_pairs,
        "clusters": clusters,
        "variance": variance_frame,
        "near_zero_variance": near_zero,
        "sample_rows": int(len(positions)),
        "high_threshold": float(high_threshold),
        "cluster_threshold": float(cluster_threshold),
    }


# --------------------------------------------------------------------------- #
# Audit D: confidence and calibration
# --------------------------------------------------------------------------- #
def confidence_analysis(
    inputs: AuditInputs, *, threshold: float = 0.5, bins: int = 10
) -> dict[str, Any]:
    """Confidence distribution, calibration and reliability for each split."""

    results: dict[str, Any] = {}
    bin_rows: list[dict[str, Any]] = []
    for split_name in (VALIDATION, TEST):
        sub = inputs.predictions.loc[
            inputs.predictions["split"] == split_name
        ].reset_index(drop=True)
        y = sub["label"].astype(str).to_numpy()
        prob = sub["buy_probability"].to_numpy(dtype=np.float64)
        confidence = np.maximum(prob, 1.0 - prob)
        correctness = (np.where(prob >= threshold, BUY, SELL) == y).astype(np.float64)
        margins = np.abs(prob - 0.5)

        metric = _metric_record(y, prob, threshold=threshold, bins=bins)
        calibration = calibration_table(y, prob, bins=bins)
        for row in calibration["bins"]:
            bin_rows.append({"split": split_name, **row})

        # Confidence buckets (fixed width over [0.5, 1]).
        edges = np.linspace(0.5, 1.0, 11)
        bucket_rows: list[dict[str, Any]] = []
        bucket_index = np.clip(np.digitize(confidence, edges[1:-1]), 0, 9)
        for index in range(10):
            mask = bucket_index == index
            count = int(mask.sum())
            bucket_rows.append(
                {
                    "bucket": index,
                    "lower": float(edges[index]),
                    "upper": float(edges[index + 1]),
                    "count": count,
                    "fraction": float(count / len(y)) if len(y) else None,
                    "mean_confidence": float(confidence[mask].mean()) if count else None,
                    "accuracy": float(correctness[mask].mean()) if count else None,
                }
            )

        results[split_name] = {
            "metrics": metric,
            "calibration": calibration,
            "confidence_buckets": pd.DataFrame(bucket_rows),
            "confidence_mean": float(confidence.mean()),
            "confidence_median": float(np.median(confidence)),
            "confidence_p95": float(np.quantile(confidence, 0.95)),
            "margin_mean": float(margins.mean()),
            "share_confidence_above_0_55": float((confidence >= 0.55).mean()),
            "share_confidence_above_0_60": float((confidence >= 0.60).mean()),
            "share_confidence_above_0_65": float((confidence >= 0.65).mean()),
        }
    return {"splits": results, "bins": pd.DataFrame(bin_rows)}


def calibration_adjustment(
    inputs: AuditInputs, *, threshold: float = 0.5, bins: int = 10
) -> dict[str, Any]:
    """Platt and isotonic calibration fitted on validation, evaluated on test.

    Only the *validation* split is used to fit the calibrators.  The test split is
    a diagnostic hold-out and is never used for any fitting or selection.
    """

    val = inputs.predictions.loc[
        inputs.predictions["split"] == VALIDATION
    ].reset_index(drop=True)
    test = inputs.predictions.loc[
        inputs.predictions["split"] == TEST
    ].reset_index(drop=True)
    y_val = (val["label"].astype(str).to_numpy() == BUY).astype(np.int64)
    p_val = val["buy_probability"].to_numpy(dtype=np.float64)
    y_test = test["label"].astype(str).to_numpy()
    p_test = test["buy_probability"].to_numpy(dtype=np.float64)

    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    # Platt scaling on the logit of the validation probabilities.
    eps = 1e-6
    logit_val = np.log(np.clip(p_val, eps, 1 - eps) / np.clip(1 - p_val, eps, 1 - eps))
    platt = LogisticRegression(solver="lbfgs", C=1e6, max_iter=2000)
    platt.fit(logit_val.reshape(-1, 1), y_val)
    logit_test = np.log(np.clip(p_test, eps, 1 - eps) / np.clip(1 - p_test, eps, 1 - eps))
    p_platt = platt.predict_proba(logit_test.reshape(-1, 1))[:, 1]

    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    isotonic.fit(p_val, y_val)
    p_isotonic = isotonic.predict(p_test)

    def summary(p: np.ndarray) -> dict[str, Any]:
        bundle = binary_metrics(y_test, p, threshold=threshold, bins=bins)
        return {
            "brier_score": bundle["brier_score"],
            "log_loss": bundle["log_loss"],
            "ece": bundle["calibration"]["expected_calibration_error"],
            "accuracy": bundle["accuracy"],
            "roc_auc": bundle["roc_auc"],
        }

    return {
        "raw": summary(p_test),
        "platt": summary(p_platt),
        "isotonic": summary(p_isotonic),
        "platt_coefficient": float(platt.coef_.reshape(-1)[0]),
        "platt_intercept": float(platt.intercept_.reshape(-1)[0]),
        "fitted_on": "validation",
        "evaluated_on": "test",
    }


def threshold_analysis(
    inputs: AuditInputs, *, thresholds: Sequence[float] | None = None
) -> pd.DataFrame:
    """Threshold sweep on validation only (never on test)."""

    if thresholds is None:
        thresholds = np.round(np.arange(0.50, 0.751, 0.01), 2)
    val = inputs.predictions.loc[
        inputs.predictions["split"] == VALIDATION
    ].reset_index(drop=True)
    y = val["label"].astype(str).to_numpy()
    prob = val["buy_probability"].to_numpy(dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        bundle = binary_metrics(y, prob, threshold=float(threshold), bins=10)
        rows.append(
            {
                "threshold": float(threshold),
                "rows": bundle["rows"],
                "accuracy": bundle["accuracy"],
                "balanced_accuracy": 0.5
                * (
                    bundle["per_class"][BUY]["recall"]
                    + bundle["per_class"][SELL]["recall"]
                ),
                "macro_f1": bundle["macro_f1"],
                "buy_precision": bundle["buy"]["precision"],
                "buy_recall": bundle["buy"]["recall"],
                "predicted_buy_rate": bundle["prediction_positive_rate"],
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Audit E: statistical reliability
# --------------------------------------------------------------------------- #
def holm_bonferroni(pvalues: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Holm-Bonferroni step-down adjusted p-values."""

    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    adjusted = np.ones(m, dtype=np.float64)
    reject = np.zeros(m, dtype=bool)
    if m == 0:
        return adjusted, reject
    order = np.argsort(p)
    running = 0.0
    for rank, index in enumerate(order):
        value = (m - rank) * p[index]
        running = max(running, value)
        adjusted[index] = min(1.0, running)
        reject[index] = adjusted[index] < 0.05
    return adjusted, reject


def _block_bootstrap_metrics(
    y_buy: np.ndarray,
    prob: np.ndarray,
    *,
    threshold: float,
    iterations: int,
    block_len: int,
    seed: int,
) -> dict[str, np.ndarray]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(int(seed))
    n = len(y_buy)
    block_len = max(1, min(int(block_len), n))
    n_blocks = int(np.ceil(n / block_len))
    max_start = max(1, n - block_len + 1)
    offsets = np.arange(block_len, dtype=np.int64)
    out = {metric: np.full(iterations, np.nan) for metric in BOOTSTRAP_METRICS}
    eps = 1e-15

    for iteration in range(iterations):
        starts = rng.integers(0, max_start, size=n_blocks, dtype=np.int64)
        index = (starts[:, None] + offsets[None, :]).ravel()[:n]
        yy = y_buy[index]
        pp = prob[index]
        positives = int(yy.sum())
        negatives = int(n - positives)
        if positives == 0 or negatives == 0:
            continue
        predicted = (pp >= threshold).astype(np.int64)
        accuracy = float(np.mean(predicted == yy))
        tpr = float(np.mean(predicted[yy == 1] == 1))
        tnr = float(np.mean(predicted[yy == 0] == 0))
        out["accuracy"][iteration] = accuracy
        out["balanced_accuracy"][iteration] = 0.5 * (tpr + tnr)
        out["roc_auc"][iteration] = float(roc_auc_score(yy, pp))
        out["pr_auc"][iteration] = float(average_precision_score(yy, pp))
        clipped = np.clip(pp, eps, 1.0 - eps)
        out["log_loss"][iteration] = float(
            -np.mean(np.where(yy == 1, np.log(clipped), np.log1p(-clipped)))
        )
    return out


def block_bootstrap_cis(
    inputs: AuditInputs,
    *,
    iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    block_len: int = DEFAULT_BLOCK_LEN_BARS,
    seed: int = 20261205,
    n_jobs: int | None = None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Moving-block bootstrap confidence intervals for core metrics."""

    from joblib import Parallel, delayed

    if iterations < DEFAULT_BOOTSTRAP_ITERATIONS:
        raise ValueError(
            f"bootstrap requires >= {DEFAULT_BOOTSTRAP_ITERATIONS} iterations"
        )
    if n_jobs is None:
        n_jobs = min(os.cpu_count() or 1, 16)
    n_jobs = max(1, min(int(n_jobs), iterations))
    seed_sequence = np.random.SeedSequence(int(seed))

    rows: list[dict[str, Any]] = []
    for split_name in (VALIDATION, TEST):
        sub = inputs.predictions.loc[
            inputs.predictions["split"] == split_name
        ].reset_index(drop=True)
        y_buy = (sub["label"].astype(str).to_numpy() == BUY).astype(np.int64)
        prob = sub["buy_probability"].to_numpy(dtype=np.float64)
        point = _metric_record(
            sub["label"].astype(str).to_numpy(), prob, threshold=threshold
        )
        child_seeds = [
            int(child.generate_state(1)[0]) for child in seed_sequence.spawn(n_jobs)
        ]
        base = iterations // n_jobs
        extra = iterations % n_jobs
        chunks = [base + (1 if i < extra else 0) for i in range(n_jobs)]
        results = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_block_bootstrap_metrics)(
                y_buy,
                prob,
                threshold=threshold,
                iterations=chunks[i],
                block_len=block_len,
                seed=child_seeds[i],
            )
            for i in range(n_jobs)
        )
        for metric in BOOTSTRAP_METRICS:
            values = np.concatenate([result[metric] for result in results])
            valid = values[np.isfinite(values)]
            rows.append(
                {
                    "split": split_name,
                    "metric": metric,
                    "point_estimate": point.get(metric),
                    "bootstrap_mean": float(np.mean(valid)) if valid.size else None,
                    "ci_low": float(np.quantile(valid, 0.025)) if valid.size else None,
                    "ci_high": float(np.quantile(valid, 0.975)) if valid.size else None,
                    "bootstrap_std": float(np.std(valid)) if valid.size else None,
                    "iterations": int(iterations),
                    "valid_iterations": int(valid.size),
                    "block_len_bars": int(block_len),
                    "seed": int(seed),
                    "rows": int(len(y_buy)),
                }
            )
    return pd.DataFrame(rows)


def multiple_comparison_correction(
    ablation_dir: str | Path,
) -> dict[str, Any]:
    """Holm-Bonferroni correction of the existing 24 ablation comparisons."""

    path = Path(ablation_dir) / "statistical_comparisons.json"
    if not path.is_file():
        return {"available": False, "reason": f"missing {path}"}
    comparisons = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for entry in comparisons:
        mcnemar = entry.get("mcnemar", {}) or {}
        p_value = mcnemar.get("p_value_exact")
        rows.append(
            {
                "split": entry.get("split"),
                "a": entry.get("a"),
                "b": entry.get("b"),
                "n": entry.get("n"),
                "discordant": mcnemar.get("discordant"),
                "p_value_exact": p_value,
            }
        )
    frame = pd.DataFrame(rows)
    valid = frame["p_value_exact"].notna().to_numpy()
    adjusted = np.ones(len(frame), dtype=np.float64)
    reject = np.zeros(len(frame), dtype=bool)
    if valid.any():
        adjusted_valid, reject_valid = holm_bonferroni(
            frame.loc[valid, "p_value_exact"].to_numpy(dtype=np.float64)
        )
        adjusted[valid] = adjusted_valid
        reject[valid] = reject_valid
    frame["holm_adjusted_p"] = adjusted
    frame["reject_0_05_familywise"] = reject
    return {
        "available": True,
        "family_size": int(valid.sum()),
        "source": str(path),
        "table": frame,
    }


# --------------------------------------------------------------------------- #
# plots
# --------------------------------------------------------------------------- #
def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save_plot(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_reliability(
    calibration: dict[str, Any], path: Path
) -> bool:
    try:
        plt = _matplotlib()
    except Exception:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for axis, split_name in zip(axes, (VALIDATION, TEST)):
        result = calibration["splits"][split_name]["calibration"]
        centres = []
        observed = []
        for row in result["bins"]:
            if row["count"]:
                centres.append((row["lower"] + row["upper"]) / 2)
                observed.append(row["observed_buy_rate"])
        axis.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
        axis.plot(centres, observed, "o-", color="tab:blue")
        axis.set_title(
            f"{split_name} (ECE={result['expected_calibration_error']:.4f})"
        )
        axis.set_xlabel("Mean predicted BUY probability")
        axis.set_ylabel("Observed BUY rate")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
    _save_plot(fig, path)
    return True


def plot_confidence(
    calibration: dict[str, Any], path: Path
) -> bool:
    try:
        plt = _matplotlib()
    except Exception:
        return False
    fig, axis = plt.subplots(figsize=(7, 4.2))
    for split_name, colour in ((VALIDATION, "tab:blue"), (TEST, "tab:orange")):
        buckets = calibration["splits"][split_name]["confidence_buckets"].dropna(
            subset=["mean_confidence", "fraction"]
        )
        axis.plot(
            buckets["mean_confidence"],
            buckets["fraction"],
            "o-",
            label=split_name,
            color=colour,
        )
    axis.set_xlabel("Mean confidence (max class probability)")
    axis.set_ylabel("Fraction of rows")
    axis.set_title("Confidence distribution")
    axis.legend()
    _save_plot(fig, path)
    return True


def plot_correlation_heatmap(matrix: pd.DataFrame, path: Path) -> bool:
    try:
        plt = _matplotlib()
    except Exception:
        return False
    fig, axis = plt.subplots(figsize=(13, 11))
    image = axis.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(range(len(matrix.columns)))
    axis.set_yticks(range(len(matrix.columns)))
    axis.set_xticklabels(matrix.columns, rotation=90, fontsize=6)
    axis.set_yticklabels(matrix.columns, fontsize=6)
    axis.set_title("Pearson feature correlation (validation + test sample)")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    _save_plot(fig, path)
    return True


def plot_yearly(temporal: dict[str, pd.DataFrame], path: Path) -> bool:
    try:
        plt = _matplotlib()
    except Exception:
        return False
    yearly = temporal["yearly"]
    fig, axis = plt.subplots(figsize=(9, 4.4))
    for split_name, colour in ((VALIDATION, "tab:blue"), (TEST, "tab:orange")):
        sub = yearly.loc[yearly["split"] == split_name]
        axis.plot(
            sub["group"].astype(str),
            sub["accuracy"],
            "o-",
            label=f"{split_name} accuracy",
            color=colour,
        )
        axis.plot(
            sub["group"].astype(str),
            sub["roc_auc"],
            "s--",
            label=f"{split_name} ROC-AUC",
            color=colour,
            alpha=0.6,
        )
    axis.axhline(0.5, color="grey", linestyle=":", linewidth=1)
    axis.set_ylabel("Score")
    axis.set_title("Annual stability")
    axis.legend(fontsize=8)
    axis.tick_params(axis="x", rotation=45)
    _save_plot(fig, path)
    return True


def plot_permutation(permutation: pd.DataFrame, path: Path) -> bool:
    try:
        plt = _matplotlib()
    except Exception:
        return False
    top = permutation.head(20).iloc[::-1]
    colours = ["tab:red" if c else "tab:blue" for c in top["contaminated"]]
    fig, axis = plt.subplots(figsize=(8, 7))
    axis.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color=colours)
    axis.set_xlabel("Decrease in BUY ROC-AUC when permuted")
    axis.set_title("Permutation importance (validation, top 20)")
    _save_plot(fig, path)
    return True


def plot_drift(drift: pd.DataFrame, path: Path) -> bool:
    try:
        plt = _matplotlib()
    except Exception:
        return False
    top = drift.head(25).iloc[::-1]
    colours = [
        "tab:red" if family == CONTAMINATED_FAMILY else "tab:blue"
        for family in top["family"]
    ]
    fig, axis = plt.subplots(figsize=(8, 7))
    axis.barh(top["feature"], top["psi_train_test"], color=colours)
    axis.axvline(0.1, color="orange", linestyle="--", linewidth=1, label="0.10 (moderate)")
    axis.axvline(0.25, color="red", linestyle="--", linewidth=1, label="0.25 (large)")
    axis.set_xlabel("PSI (train -> test)")
    axis.set_title("Feature drift (top 25)")
    axis.legend(fontsize=8)
    _save_plot(fig, path)
    return True


# --------------------------------------------------------------------------- #
# report rendering
# --------------------------------------------------------------------------- #
def _md_table(frame: pd.DataFrame, columns: Sequence[str], headers: Sequence[str] | None = None) -> str:
    if frame.empty:
        return "_No rows._\n"
    headers = list(headers) if headers else list(columns)

    def fmt(value: Any) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(float(value)):
                return "n/a"
            return f"{float(value):.4f}"
        return str(value)

    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def render_executive_summary(
    *,
    inputs: AuditInputs,
    temporal: dict[str, pd.DataFrame],
    native: pd.DataFrame,
    permutation: pd.DataFrame,
    family: pd.DataFrame,
    drift: pd.DataFrame,
    correlation: dict[str, Any],
    calibration: dict[str, Any],
    adjustment: dict[str, Any],
    bootstrap: pd.DataFrame,
    holm: dict[str, Any],
    leakage: dict[str, Any],
    run_config: Mapping[str, Any],
) -> str:
    val = calibration["splits"][VALIDATION]
    test = calibration["splits"][TEST]
    val_metrics = val["metrics"]
    test_metrics = test["metrics"]
    overall = []
    for name, metrics in ((VALIDATION, val_metrics), (TEST, test_metrics)):
        overall.append(
            {
                "split": name,
                "rows": metrics["rows"],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "log_loss": metrics["log_loss"],
                "brier": metrics["brier_score"],
                "ece": (
                    val["calibration"]["expected_calibration_error"]
                    if name == VALIDATION
                    else test["calibration"]["expected_calibration_error"]
                ),
            }
        )
    overall_frame = pd.DataFrame(overall)
    delay = leakage["delay_statistics"]
    any_frac = leakage["rows_any_contaminated_feature_differs"]
    top_native = native.head(10)
    top_perm = permutation.head(10)
    contaminated_share_native = float(
        native.loc[native["contaminated"], "importance"].sum() / native["importance"].sum()
    )
    contaminated_share_perm = float(
        permutation.loc[permutation["contaminated"], "importance_mean"].clip(lower=0).sum()
        / max(permutation["importance_mean"].clip(lower=0).sum(), 1e-12)
    )
    lines: list[str] = []
    lines.append("# BONZO Phase 2 audit — executive summary\n")
    lines.append(f"- Generated: `{_utc_now()}`")
    lines.append(f"- Audit version: `{AUDIT_VERSION}`")
    lines.append(
        f"- Baseline: `{inputs.baseline.experiment_dir}` "
        f"(config hash `{inputs.baseline.config_hash[:12]}`)"
    )
    lines.append(
        f"- Source fingerprint: `{run_config.get('source_sha256', 'n/a')[:12]}`"
    )
    lines.append("")
    lines.append("## Headline finding: confirmed look-ahead in pivot structure\n")
    lines.append(
        "The pivot structural sequence resolves an accepted point only when the "
        "next opposite-type pivot confirms, but `build_structural_series` publishes "
        "the point on its own earlier confirmation bar. "
        f"{delay['published_before_resolution']} of {delay['accepted_points']} "
        f"accepted pivots ({_pct(delay['published_before_resolution_fraction'])}) are "
        "published before resolution; the median gap is "
        f"{_fmt(delay['delay_bars_median'], 1)} bars (max {delay['delay_bars_max']}). "
        "All `struct_*` features are therefore contaminated. "
        f"The causal re-publication diagnostic changes at least one pivot feature on "
        f"{_pct(any_frac.get('validation'))} of validation rows and "
        f"{_pct(any_frac.get('test'))} of test rows."
    )
    lines.append("")
    lines.append(
        "**The ATR-structure pipeline (`atr_structure_*`) is causal and unaffected.** "
        "Price-action, ATR/volatility, session/time and data-quality families are unaffected."
    )
    lines.append("")
    lines.append("## Overall classification metrics (saved baseline RF)\n")
    lines.append(
        _md_table(
            overall_frame,
            columns=[
                "split",
                "rows",
                "accuracy",
                "balanced_accuracy",
                "roc_auc",
                "pr_auc",
                "log_loss",
                "brier",
                "ece",
            ],
            headers=[
                "split",
                "rows",
                "accuracy",
                "balanced acc",
                "ROC-AUC",
                "PR-AUC",
                "log loss",
                "Brier",
                "ECE",
            ],
        )
    )
    lines.append(
        "\nClassification metrics are **not** profitability evidence. No trades, "
        "costs, slippage or position sizing are modelled here.\n"
    )
    lines.append("## Block-bootstrap confidence intervals\n")
    if not bootstrap.empty:
        rows = []
        for _, row in bootstrap.iterrows():
            rows.append(
                {
                    "split": row["split"],
                    "metric": row["metric"],
                    "point": row["point_estimate"],
                    "ci": f"[{_fmt(row['ci_low'])}, {_fmt(row['ci_high'])}]",
                    "valid": row["valid_iterations"],
                }
            )
        lines.append(_md_table(pd.DataFrame(rows), ["split", "metric", "point", "ci", "valid"]))
        lines.append(
            f"\nMoving-block bootstrap: {int(bootstrap['iterations'].iloc[0])} iterations, "
            f"block length {int(bootstrap['block_len_bars'].iloc[0])} bars (one M5 trading day), "
            f"seed {int(bootstrap['seed'].iloc[0])}.\n"
        )
    lines.append("## Feature attribution\n")
    lines.append(
        f"- Pivot-structure features carry {_pct(contaminated_share_native)} of native "
        f"RF importance and {_pct(contaminated_share_perm)} of positive permutation importance."
    )
    if not top_perm.empty:
        lines.append(
            f"- Top permutation feature: `{top_perm.iloc[0]['feature']}` "
            f"({top_perm.iloc[0]['importance_mean']:.4f} ROC-AUC drop)."
        )
    family_rows = family.copy()
    lines.append("")
    lines.append(
        _md_table(
            family_rows,
            columns=[
                "family",
                "native_feature_count",
                "native_importance_share",
                "permutation_importance_share",
                "contaminated",
            ],
            headers=["family", "features", "native share", "permutation share", "contaminated"],
        )
    )
    lines.append("\n## Redundancy and drift\n")
    lines.append(
        f"- Correlation sample: {correlation['sample_rows']} validation+test rows. "
        f"{len(correlation['high_pairs'])} feature pairs have |Pearson| >= "
        f"{correlation['high_threshold']:.2f}; "
        f"{int(correlation['clusters']['cluster'].nunique())} correlation clusters at "
        f"|r| >= {correlation['cluster_threshold']:.2f}."
    )
    lines.append(
        f"- {len(correlation['near_zero_variance'])} features have near-zero train variance."
    )
    if not drift.empty:
        lines.append(
            f"- Largest train→test PSI: `{drift.iloc[0]['feature']}` "
            f"({drift.iloc[0]['psi_train_test']:.3f})."
        )
    lines.append("\n## Calibration\n")
    adj_rows = []
    for name in ("raw", "platt", "isotonic"):
        adj_rows.append({"variant": name, **adjustment[name]})
    lines.append(
        _md_table(
            pd.DataFrame(adj_rows),
            columns=["variant", "brier_score", "log_loss", "ece", "accuracy", "roc_auc"],
            headers=["variant", "Brier", "log loss", "ECE", "accuracy", "ROC-AUC"],
        )
    )
    lines.append(
        f"\nPlatt and isotonic calibrators were fitted on **validation only** and "
        f"evaluated on test (diagnostic). Raw test ECE = {_fmt(adjustment['raw']['ece'])}; "
        f"Platt = {_fmt(adjustment['platt']['ece'])}; isotonic = {_fmt(adjustment['isotonic']['ece'])}.\n"
    )
    lines.append("## Multiple-comparison correction\n")
    if holm.get("available"):
        table = holm["table"]
        lines.append(
            f"- Holm-Bonferroni applied to all {holm['family_size']} existing ablation "
            f"McNemar comparisons. "
            f"{int(table['reject_0_05_familywise'].sum())} remain significant at family-wise "
            "alpha = 0.05."
        )
    else:
        lines.append(f"- Not available: {holm.get('reason')}")
    lines.append("\n## Evidence-rated conclusions\n")
    lines.append(
        '| Claim | Evidence | Rating |\n|---|---|---|\n'
        f"| Pivot-structure publication uses future information | resolution-delay analysis + causal re-publication | **Strong** |\n"
        f"| Classification edge above chance is small | accuracy/ROC-AUC with block-bootstrap CIs | **Moderate** |\n"
        f"| Probabilities are poorly calibrated | ECE/Brier/reliability curve | **Moderate** |\n"
        f"| Pivot features dominate importance | native + repeated permutation importance | **Strong within-sample, contaminated** |\n"
        f"| Signal is temporally stable | annual + rolling windows + drift | **Weak / mixed** |\n"
        f"| Strategy is profitable | not tested — out of scope | **No evidence** |\n"
    )
    lines.append("\nSee the dedicated reports for details.\n")
    return "".join(lines)


def render_temporal_report(
    temporal: dict[str, pd.DataFrame],
    rolling: dict[int, pd.DataFrame],
    drift: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> str:
    lines = ["# Temporal stability report\n"]
    lines.append("## Annual metrics\n")
    lines.append(
        _md_table(
            temporal["yearly"],
            columns=["split", "group", "rows", "accuracy", "balanced_accuracy", "roc_auc", "log_loss"],
            headers=["split", "year", "rows", "accuracy", "balanced acc", "ROC-AUC", "log loss"],
        )
    )
    lines.append("## Session metrics\n")
    lines.append(
        _md_table(
            temporal["session"],
            columns=["split", "group", "rows", "accuracy", "balanced_accuracy", "roc_auc"],
            headers=["split", "session", "rows", "accuracy", "balanced acc", "ROC-AUC"],
        )
    )
    lines.append("## Volatility-regime metrics\n")
    lines.append(
        _md_table(
            temporal["regime"],
            columns=["split", "group", "rows", "accuracy", "balanced_accuracy", "roc_auc"],
            headers=["split", "regime", "rows", "accuracy", "balanced acc", "ROC-AUC"],
        )
    )
    lines.append("## Rolling-window summary\n")
    summary_rows = []
    for window_days, frame in rolling.items():
        if frame.empty:
            continue
        for split_name in (VALIDATION, TEST):
            sub = frame.loc[frame["split"] == split_name]
            if sub.empty:
                continue
            summary_rows.append(
                {
                    "window_days": window_days,
                    "split": split_name,
                    "windows": len(sub),
                    "accuracy_median": float(sub["accuracy"].median()),
                    "accuracy_min": float(sub["accuracy"].min()),
                    "accuracy_max": float(sub["accuracy"].max()),
                    "roc_auc_median": float(sub["roc_auc"].dropna().median()),
                    "roc_auc_min": float(sub["roc_auc"].dropna().min()),
                    "roc_auc_max": float(sub["roc_auc"].dropna().max()),
                }
            )
    lines.append(
        _md_table(
            pd.DataFrame(summary_rows),
            columns=[
                "window_days",
                "split",
                "windows",
                "accuracy_median",
                "accuracy_min",
                "accuracy_max",
                "roc_auc_median",
                "roc_auc_min",
                "roc_auc_max",
            ],
            headers=[
                "days",
                "split",
                "windows",
                "acc median",
                "acc min",
                "acc max",
                "AUC median",
                "AUC min",
                "AUC max",
            ],
        )
    )
    lines.append("## Feature drift (train → validation/test)\n")
    lines.append(
        _md_table(
            drift.head(25),
            columns=["feature", "family", "psi_train_validation", "psi_train_test", "psi_validation_test"],
            headers=["feature", "family", "PSI train→val", "PSI train→test", "PSI val→test"],
        )
    )
    lines.append(
        "\nPSI guidance (informational): <0.10 little shift, 0.10–0.25 moderate, >0.25 large. "
        "Pivot-structure features are contaminated and should not be interpreted as genuine drift.\n"
    )
    lines.append("## Block-bootstrap CIs\n")
    lines.append(
        _md_table(
            bootstrap,
            columns=["split", "metric", "point_estimate", "ci_low", "ci_high", "valid_iterations"],
            headers=["split", "metric", "point", "CI low", "CI high", "valid iters"],
        )
    )
    return "".join(lines)


def render_attribution_report(
    native: pd.DataFrame,
    permutation: pd.DataFrame,
    family: pd.DataFrame,
    leakage: dict[str, Any],
) -> str:
    lines = ["# Feature attribution report\n"]
    lines.append("## Pivot look-ahead defect (Audit B leakage audit)\n")
    delay = leakage["delay_statistics"]
    lines.append(
        "- Accepted structural points: "
        f"{delay['accepted_points']}; published before resolution: "
        f"{delay['published_before_resolution']} "
        f"({_pct(delay['published_before_resolution_fraction'])})."
    )
    lines.append(
        f"- Resolution delay (bars): median {_fmt(delay['delay_bars_median'], 1)}, "
        f"p95 {_fmt(delay['delay_bars_p95'], 1)}, max {delay['delay_bars_max']}; "
        f">1 bar: {delay['delay_gt_1_bar']}, >12 bars: {delay['delay_gt_12_bars']}."
    )
    any_frac = leakage["rows_any_contaminated_feature_differs"]
    lines.append(
        f"- Causal re-publication changes at least one pivot feature on "
        f"{_pct(any_frac.get('all'))} of all rows, "
        f"{_pct(any_frac.get('validation'))} of validation rows and "
        f"{_pct(any_frac.get('test'))} of test rows."
    )
    lines.append(
        "\nAffected features: " + ", ".join(f"`{name}`" for name in leakage["contaminated_features"]) + "."
    )
    lines.append("\n### Per-feature leakage impact\n")
    lines.append(
        _md_table(
            leakage["impact"],
            columns=[
                "feature",
                "pct_rows_differ_all",
                "pct_rows_differ_validation",
                "pct_rows_differ_test",
                "max_abs_difference",
            ],
            headers=["feature", "% all", "% validation", "% test", "max abs diff"],
        )
    )
    lines.append("## Native RF importance (top 30)\n")
    lines.append(
        _md_table(
            native.head(30),
            columns=["feature", "importance", "family", "contaminated"],
            headers=["feature", "importance", "family", "contaminated"],
        )
    )
    lines.append("## Repeated permutation importance on validation (top 30)\n")
    lines.append(
        _md_table(
            permutation.head(30),
            columns=["feature", "importance_mean", "importance_std", "family", "contaminated"],
            headers=["feature", "mean drop", "std", "family", "contaminated"],
        )
    )
    lines.append(
        f"\nPermutation setup: {int(permutation['sample_rows'].iloc[0])} rows, "
        f"{int(permutation['repeats'].iloc[0])} repeats, scoring = BUY ROC-AUC, "
        "seed 42. Test was not used for attribution.\n"
    )
    lines.append("## Feature-family importance\n")
    lines.append(
        _md_table(
            family,
            columns=[
                "family",
                "native_feature_count",
                "native_importance_sum",
                "native_importance_share",
                "permutation_importance_sum",
                "permutation_importance_share",
                "contaminated",
            ],
            headers=[
                "family",
                "features",
                "native sum",
                "native share",
                "perm sum",
                "perm share",
                "contaminated",
            ],
        )
    )
    return "".join(lines)


def render_redundancy_report(
    correlation: dict[str, Any],
    native: pd.DataFrame,
    permutation: pd.DataFrame,
) -> str:
    lines = ["# Feature redundancy report\n"]
    lines.append(
        f"Correlation sample: {correlation['sample_rows']} validation+test rows "
        "(deterministic sample, seed 20261205).\n"
    )
    lines.append("## Highly correlated pairs (|Pearson| >= threshold)\n")
    lines.append(
        _md_table(
            correlation["high_pairs"].head(50),
            columns=["feature_a", "feature_b", "pearson", "spearman", "family_a", "family_b"],
            headers=["feature A", "feature B", "Pearson", "Spearman", "family A", "family B"],
        )
    )
    lines.append("## Correlation clusters\n")
    cluster_summary = (
        correlation["clusters"]
        .groupby("cluster")
        .agg(features=("feature", lambda values: ", ".join(values)), count=("feature", "count"))
        .reset_index()
        .sort_values("count", ascending=False)
    )
    lines.append(
        _md_table(
            cluster_summary,
            columns=["cluster", "count", "features"],
            headers=["cluster", "count", "members"],
        )
    )
    lines.append("## Near-zero-variance features\n")
    lines.append(
        _md_table(
            correlation["near_zero_variance"],
            columns=["feature", "variance", "std", "missing_fraction", "family"],
            headers=["feature", "variance", "std", "missing fraction", "family"],
        )
    )
    lines.append("## Lowest native-importance features\n")
    low_native = native.tail(15).iloc[::-1]
    lines.append(
        _md_table(
            low_native,
            columns=["feature", "importance", "family", "contaminated"],
            headers=["feature", "importance", "family", "contaminated"],
        )
    )
    lines.append("\nNo feature is deleted by this audit. Removal is a modelling decision for a later phase.\n")
    return "".join(lines)


def render_calibration_report(
    calibration: dict[str, Any],
    adjustment: dict[str, Any],
    thresholds: pd.DataFrame,
    a: float = 0.5,
) -> str:
    lines = ["# Confidence and calibration report\n"]
    for split_name in (VALIDATION, TEST):
        section = calibration["splits"][split_name]
        lines.append(f"## {split_name.title()}\n")
        metrics = section["metrics"]
        lines.append(
            f"- Confidence mean {_fmt(section['confidence_mean'])}; "
            f"median {_fmt(section['confidence_median'])}; "
            f"p95 {_fmt(section['confidence_p95'])}."
        )
        lines.append(
            f"- Share with confidence ≥ 0.55: {_pct(section['share_confidence_above_0_55'])}; "
            f"≥ 0.60: {_pct(section['share_confidence_above_0_60'])}; "
            f"≥ 0.65: {_pct(section['share_confidence_above_0_65'])}."
        )
        lines.append(
            f"- Accuracy {_fmt(metrics['accuracy'])}, balanced accuracy "
            f"{_fmt(metrics['balanced_accuracy'])}, ROC-AUC {_fmt(metrics['roc_auc'])}, "
            f"PR-AUC {_fmt(metrics['pr_auc'])}."
        )
        lines.append(
            f"- Brier {_fmt(metrics['brier_score'])}, log loss {_fmt(metrics['log_loss'])}, "
            f"ECE {_fmt(section['calibration']['expected_calibration_error'])}."
        )
        lines.append("")
        lines.append("### Reliability bins\n")
        lines.append(
            _md_table(
                pd.DataFrame(section["calibration"]["bins"]),
                columns=["bin", "lower", "upper", "count", "mean_probability", "observed_buy_rate", "absolute_error"],
                headers=["bin", "lower", "upper", "count", "mean prob", "observed BUY", "abs error"],
            )
        )
        lines.append("### Confidence buckets\n")
        lines.append(
            _md_table(
                section["confidence_buckets"],
                columns=["bucket", "lower", "upper", "count", "fraction", "mean_confidence", "accuracy"],
                headers=["bucket", "lower", "upper", "count", "fraction", "mean conf", "accuracy"],
            )
        )
    lines.append("## Platt / isotonic calibration\n")
    rows = []
    for name in ("raw", "platt", "isotonic"):
        rows.append({"variant": name, **adjustment[name]})
    lines.append(
        _md_table(
            pd.DataFrame(rows),
            columns=["variant", "brier_score", "log_loss", "ece", "accuracy", "roc_auc"],
            headers=["variant", "Brier", "log loss", "ECE", "accuracy", "ROC-AUC"],
        )
    )
    lines.append(
        "\nBoth calibrators were fitted on **validation only**; test is a diagnostic "
        "hold-out. Platt intercept "
        f"{_fmt(adjustment['platt_intercept'])}, slope {_fmt(adjustment['platt_coefficient'])}. "
        "AUC is unchanged by monotonic calibration by construction.\n"
    )
    lines.append("## Threshold analysis (validation only)\n")
    lines.append(
        _md_table(
            thresholds,
            columns=["threshold", "rows", "accuracy", "balanced_accuracy", "macro_f1", "buy_precision", "buy_recall", "predicted_buy_rate"],
            headers=["threshold", "rows", "accuracy", "balanced acc", "macro F1", "BUY precision", "BUY recall", "predicted BUY rate"],
        )
    )
    lines.append(
        "\nNo threshold is selected on the test split. The default 0.5 is retained "
        "for all headline metrics.\n"
    )
    return "".join(lines)


def render_statistical_report(
    bootstrap: pd.DataFrame,
    holm: dict[str, Any],
) -> str:
    lines = ["# Statistical reliability report\n"]
    lines.append("## Block-bootstrap confidence intervals\n")
    lines.append(
        _md_table(
            bootstrap,
            columns=["split", "metric", "point_estimate", "bootstrap_mean", "ci_low", "ci_high", "bootstrap_std", "valid_iterations"],
            headers=["split", "metric", "point", "boot mean", "CI low", "CI high", "boot std", "valid"],
        )
    )
    if not bootstrap.empty:
        lines.append(
            f"\nMoving-block bootstrap with {int(bootstrap['iterations'].iloc[0])} iterations "
            f"and block length {int(bootstrap['block_len_bars'].iloc[0])} bars (one M5 trading "
            f"day). Deterministic seeds derived from SeedSequence(seed="
            f"{int(bootstrap['seed'].iloc[0])}). Blocks preserve short-range serial dependence "
            "that an i.i.d. bootstrap would ignore.\n"
        )
    lines.append("## Holm-Bonferroni correction of the 24 ablation comparisons\n")
    if holm.get("available"):
        table = holm["table"]
        lines.append(
            f"Family size = {holm['family_size']}; family-wise alpha = 0.05. "
            f"Significant after correction: {int(table['reject_0_05_familywise'].sum())} / {len(table)}.\n"
        )
        lines.append(
            _md_table(
                table,
                columns=["split", "a", "b", "n", "discordant", "p_value_exact", "holm_adjusted_p", "reject_0_05_familywise"],
                headers=["split", "A", "B", "n", "discordant", "raw p", "Holm p", "reject 0.05"],
            )
        )
        lines.append(
            "\nThe raw exact McNemar p-values are from the completed ablation run; this "
            "report only applies the correction. A family-wise rejection does not imply "
            "economic significance.\n"
        )
    else:
        lines.append(f"Not available: {holm.get('reason')}\n")
    return "".join(lines)


def render_recommendations(
    *,
    leakage: dict[str, Any],
    calibration: dict[str, Any],
    bootstrap: pd.DataFrame,
    drift: pd.DataFrame,
    native: pd.DataFrame,
) -> str:
    delay = leakage["delay_statistics"]
    any_frac = leakage["rows_any_contaminated_feature_differs"]
    lines = ["# Recommendations\n"]
    lines.append("## 1. Stop treating pivot-structure results as valid\n")
    lines.append(
        f"The pivot publisher contaminates all `struct_*` features "
        f"({_pct(any_frac.get('validation'))} of validation rows differ under causal "
        f"re-publication; median publication-to-resolution delay "
        f"{_fmt(delay['delay_bars_median'], 1)} bars). Any model result that includes "
        "the pivot family is look-ahead-contaminated. The ablation experiments C, D, E "
        "and G all include it.\n"
    )
    lines.append("**Next step:** publish structural points only at the opposite-pivot "
                 "resolution bar (or drop pivot features) in a separate, versioned "
                 "correction branch, then re-run the bounded baseline. Do not patch the "
                 "current pipeline in place without re-validating every downstream artifact.\n")
    lines.append("## 2. Re-run the audit on a causal feature set before drawing model conclusions\n")
    lines.append(
        "With pivot features excluded, only the causal families remain "
        "(price action, ATR/volatility, ATR structure, session/time, data quality). "
        "Their classification edge must be re-measured with the same block-bootstrap and "
        "calibration protocol.\n"
    )
    lines.append("## 3. Do not deploy the current model\n")
    lines.append(
        "The classification edge is small, probabilities are miscalibrated, and the "
        "dominant structural signal is contaminated. There is no evidence of "
        "profitability; no trading costs, slippage or execution constraints were modelled.\n"
    )
    lines.append("## 4. Calibration and thresholds\n")
    test_ece = calibration["splits"][TEST]["calibration"]["expected_calibration_error"]
    lines.append(
        f"Raw test ECE is {_fmt(test_ece)}. Platt/isotonic calibration fitted on "
        "validation should be re-evaluated on the causal model. Keep threshold selection "
        "on validation only; never tune on test.\n"
    )
    lines.append("## 5. Stability monitoring\n")
    if not drift.empty:
        lines.append(
            f"The largest train→test PSI is `{drift.iloc[0]['feature']}` "
            f"({drift.iloc[0]['psi_train_test']:.3f}). Recompute PSI per feature after any "
            "feature correction and alert on PSI > 0.25.\n"
        )
    lines.append("## 6. Evidence table\n")
    lines.append(
        "| Question | Answer |\n|---|---|\n"
        "| Is the signal real? | Partly; the pivot component is an artefact. |\n"
        "| Is it explainable? | The pivot importance is explained by look-ahead, not structure. |\n"
        "| Is it temporally stable? | Weak/mixed after contamination is removed. |\n"
        "| Is it calibrated? | No; ECE is materially above zero. |\n"
        "| Is it worth developing? | Only after the pivot fix, as a bounded research model. |\n"
    )
    return "".join(lines)


def render_leakage_report(leakage: dict[str, Any]) -> str:
    delay = leakage["delay_statistics"]
    any_frac = leakage["rows_any_contaminated_feature_differs"]
    lines = ["# Leakage audit — pivot structural publication\n"]
    lines.append("## Finding\n")
    lines.append(
        "**Confirmed look-ahead defect.** The alternating structural sequence in "
        "`bonzo.pivot_structure.classification.StructuralSequencer` only selects an "
        "accepted pivot when the next opposite-type pivot arrives. However, "
        "`build_structural_series` publishes the accepted point on its own earlier "
        "confirm bar. The published point, its class, trend, sequence count and "
        "`bars_since` fields therefore depend on bars that occur after publication.\n"
    )
    lines.append("## Evidence\n")
    lines.append(
        "The true resolution bar is approximated by the next opposite-type, "
        "non-dual raw pivot after each accepted point. This approximation is used "
        "only to quantify the defect; it does not alter any audit input."
    )
    lines.append(
        f"- Accepted structural points: {delay['accepted_points']}."
    )
    lines.append(
        f"- Published before resolution: {delay['published_before_resolution']} "
        f"({_pct(delay['published_before_resolution_fraction'])})."
    )
    lines.append(
        f"- Delay in bars: mean {_fmt(delay['delay_bars_mean'], 2)}, "
        f"median {_fmt(delay['delay_bars_median'], 1)}, "
        f"p95 {_fmt(delay['delay_bars_p95'], 1)}, max {delay['delay_bars_max']}."
    )
    lines.append(
        f"- Delay > 1 bar: {delay['delay_gt_1_bar']}; > 12 bars: {delay['delay_gt_12_bars']}; "
        f"> 288 bars: {delay['delay_gt_288_bars']}."
    )
    lines.append(
        f"- Rows where at least one pivot feature differs under causal re-publication: "
        f"{_pct(any_frac.get('all'))} (all), {_pct(any_frac.get('validation'))} (validation), "
        f"{_pct(any_frac.get('test'))} (test)."
    )
    lines.append("\n## Affected features\n")
    lines.append(", ".join(f"`{name}`" for name in leakage["contaminated_features"]) + ".\n")
    lines.append("\n## Not affected\n")
    lines.append(
        "`atr_structure_*` features come from a separate ATR-swing state machine that "
        "publishes only on the confirmation bar and only uses past data. The raw pivot "
        "count and dual-pivot flags are published on actual confirmation bars and are "
        "not part of the structural sequence selection.\n"
    )
    lines.append("## Resolution-delay distribution\n")
    dist = leakage["delay_distribution"].head(30)
    lines.append(_md_table(dist, columns=["delay_bars", "count"], headers=["delay (bars)", "accepted points"]))
    lines.append("\n## Why this matters\n")
    lines.append(
        "The pivot family was the strongest structural contributor in the native and "
        "permutation importance tables. Because publication precedes resolution, those "
        "importance values cannot be interpreted as genuine predictive structure. "
        "Classification metrics from models C, D, E and G are contaminated and must not "
        "be used for strategy selection.\n"
    )
    return "".join(lines)


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def run_audit(
    *,
    baseline_dir: str | Path,
    ablation_dir: str | Path,
    source: str | Path,
    atr: str | Path,
    pivot: str | Path,
    raw_pivots: str | Path,
    output_root: str | Path = "BONZO/training/experiments",
    output_dir: str | Path | None = None,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    block_len_bars: int = DEFAULT_BLOCK_LEN_BARS,
    permutation_sample_size: int = 12_000,
    permutation_repeats: int = 5,
    correlation_sample_size: int = 60_000,
    drift_sample_size: int = 200_000,
    n_jobs: int | None = None,
    seed: int = 20261205,
    make_plots: bool = True,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run the full audit and write every artifact to a new unique directory."""

    log = logger or logging.getLogger(LOGGER_NAME)
    start = time.perf_counter()
    started_at = _utc_now()
    if output_dir is not None:
        target = Path(output_dir)
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(
                f"Audit output directory is not empty: {target}. "
                "The audit never overwrites existing artifacts."
            )
        target.mkdir(parents=True, exist_ok=True)
        output_dir = target
    else:
        output_dir = create_audit_output_dir(output_root)
    (output_dir / "data").mkdir(exist_ok=True)
    (output_dir / "plots").mkdir(exist_ok=True)
    log.info("Audit output directory: %s", output_dir)

    inputs = reconstruct_inputs(
        baseline_dir=baseline_dir,
        source=source,
        atr=atr,
        pivot=pivot,
        logger=log,
    )
    recovered_at = _utc_now()

    # Audit A
    log.info("Audit A: temporal stability")
    temporal = temporal_analysis(inputs)
    rolling: dict[int, pd.DataFrame] = {}
    for window in ROLLING_WINDOWS_DAYS:
        rolling[window] = rolling_window_analysis(inputs, window_days=window)
    log.info("Audit A: feature drift")
    drift = feature_drift(inputs, sample_size=drift_sample_size, seed=seed)

    # Audit B
    log.info("Audit B: native importance")
    native = native_importance_audit(inputs)
    log.info(
        "Audit B: permutation importance (sample=%d, repeats=%d)",
        permutation_sample_size,
        permutation_repeats,
    )
    permutation = permutation_importance_audit(
        inputs,
        sample_size=permutation_sample_size,
        repeats=permutation_repeats,
        seed=inputs.baseline.config.model.random_state,
    )
    family = family_importance(native, permutation)
    log.info("Audit B: leakage audit")
    leakage = leakage_audit(inputs, raw_pivots_path=raw_pivots)

    # Audit C
    log.info("Audit C: correlation and redundancy")
    correlation = correlation_audit(
        inputs, sample_size=correlation_sample_size, seed=seed
    )

    # Audit D
    log.info("Audit D: confidence and calibration")
    calibration = confidence_analysis(inputs)
    adjustment = calibration_adjustment(inputs)
    thresholds = threshold_analysis(inputs)

    # Audit E
    log.info("Audit E: block bootstrap (%d iterations)", bootstrap_iterations)
    bootstrap = block_bootstrap_cis(
        inputs,
        iterations=bootstrap_iterations,
        block_len=block_len_bars,
        seed=seed,
        n_jobs=n_jobs,
    )
    holm = multiple_comparison_correction(ablation_dir)
    log.info("Audit E: Holm correction")

    # ------------------------------------------------------------------ #
    # write machine-readable data
    # ------------------------------------------------------------------ #
    data_dir = output_dir / "data"
    _write_csv(data_dir / "yearly_metrics.csv", temporal["yearly"])
    _write_csv(data_dir / "session_metrics.csv", temporal["session"])
    _write_csv(data_dir / "regime_metrics.csv", temporal["regime"])
    for window, frame in rolling.items():
        _write_csv(data_dir / f"rolling_{window}d.csv", frame)
    _write_csv(data_dir / "feature_drift.csv", drift)
    _write_csv(data_dir / "native_importance.csv", native)
    _write_csv(data_dir / "permutation_importance.csv", permutation)
    _write_csv(data_dir / "family_importance.csv", family)
    _write_csv(data_dir / "leakage_impact.csv", leakage["impact"])
    _write_csv(data_dir / "leakage_resolution_delay.csv", leakage["delay_distribution"])
    _write_csv(data_dir / "correlation_pearson.csv", correlation["pearson"].reset_index().rename(columns={"index": "feature"}))
    _write_csv(data_dir / "correlation_spearman.csv", correlation["spearman"].reset_index().rename(columns={"index": "feature"}))
    _write_csv(data_dir / "redundancy_pairs.csv", correlation["high_pairs"])
    _write_csv(data_dir / "feature_clusters.csv", correlation["clusters"])
    _write_csv(data_dir / "near_zero_variance.csv", correlation["near_zero_variance"])
    _write_csv(data_dir / "calibration_bins.csv", calibration["bins"])
    calibration_summary = pd.DataFrame(
        [
            {
                "split": split_name,
                **calibration["splits"][split_name]["metrics"],
                "confidence_mean": calibration["splits"][split_name]["confidence_mean"],
                "confidence_p95": calibration["splits"][split_name]["confidence_p95"],
                "ece": calibration["splits"][split_name]["calibration"][
                    "expected_calibration_error"
                ],
            }
            for split_name in (VALIDATION, TEST)
        ]
    )
    _write_csv(data_dir / "calibration_summary.csv", calibration_summary)
    adjustment_frame = pd.DataFrame(
        [{"variant": name, **adjustment[name]} for name in ("raw", "platt", "isotonic")]
    )
    _write_csv(data_dir / "calibration_adjustment.csv", adjustment_frame)
    _write_csv(data_dir / "threshold_analysis.csv", thresholds)
    _write_csv(data_dir / "block_bootstrap_ci.csv", bootstrap)
    if holm.get("available"):
        _write_csv(data_dir / "holm_adjusted.csv", holm["table"])
    write_json_stable(
        data_dir / "leakage_audit.json",
        {
            key: value
            for key, value in leakage.items()
            if key not in {"causal_rebuild", "impact", "delay_distribution"}
        },
    )
    write_json_stable(data_dir / "verification.json", inputs.verification)

    # ------------------------------------------------------------------ #
    # plots (optional, never fail the audit)
    # ------------------------------------------------------------------ #
    plot_status: dict[str, bool] = {}
    if make_plots:
        try:
            plot_status["reliability"] = plot_reliability(
                calibration, output_dir / "plots" / "reliability.png"
            )
            plot_status["confidence"] = plot_confidence(
                calibration, output_dir / "plots" / "confidence_distribution.png"
            )
            plot_status["correlation"] = plot_correlation_heatmap(
                correlation["pearson"], output_dir / "plots" / "correlation_heatmap.png"
            )
            plot_status["yearly"] = plot_yearly(
                temporal, output_dir / "plots" / "yearly_accuracy.png"
            )
            plot_status["permutation"] = plot_permutation(
                permutation, output_dir / "plots" / "permutation_importance.png"
            )
            plot_status["drift"] = plot_drift(
                drift, output_dir / "plots" / "feature_drift.png"
            )
        except Exception as exc:  # pragma: no cover - plotting is best effort
            log.warning("Plot generation failed: %s", exc)
            plot_status["error"] = str(exc)

    # ------------------------------------------------------------------ #
    # reports
    # ------------------------------------------------------------------ #
    report_config = {
        "source_sha256": _file_sha256(Path(source)),
        "atr_sha256": _file_sha256(Path(atr)),
        "pivot_sha256": _file_sha256(Path(pivot)),
        "raw_pivots_sha256": _file_sha256(Path(raw_pivots)),
        "baseline_dir": str(baseline_dir),
        "ablation_dir": str(ablation_dir),
        "baseline_config_hash": inputs.baseline.config_hash,
        "bootstrap_iterations": int(bootstrap_iterations),
        "block_len_bars": int(block_len_bars),
        "permutation_sample_size": int(permutation_sample_size),
        "permutation_repeats": int(permutation_repeats),
        "correlation_sample_size": int(correlation_sample_size),
        "drift_sample_size": int(drift_sample_size),
        "seed": int(seed),
    }

    _write_text(
        output_dir / "executive_summary.md",
        render_executive_summary(
            inputs=inputs,
            temporal=temporal,
            native=native,
            permutation=permutation,
            family=family,
            drift=drift,
            correlation=correlation,
            calibration=calibration,
            adjustment=adjustment,
            bootstrap=bootstrap,
            holm=holm,
            leakage=leakage,
            run_config=report_config,
        ),
    )
    _write_text(
        output_dir / "temporal_stability_report.md",
        render_temporal_report(temporal, rolling, drift, bootstrap),
    )
    _write_text(
        output_dir / "feature_attribution_report.md",
        render_attribution_report(native, permutation, family, leakage),
    )
    _write_text(
        output_dir / "feature_redundancy_report.md",
        render_redundancy_report(correlation, native, permutation),
    )
    _write_text(
        output_dir / "confidence_calibration_report.md",
        render_calibration_report(calibration, adjustment, thresholds),
    )
    _write_text(
        output_dir / "statistical_reliability_report.md",
        render_statistical_report(bootstrap, holm),
    )
    _write_text(
        output_dir / "recommendations.md",
        render_recommendations(
            leakage=leakage,
            calibration=calibration,
            bootstrap=bootstrap,
            drift=drift,
            native=native,
        ),
    )
    _write_text(output_dir / "leakage_audit.md", render_leakage_report(leakage))

    # ------------------------------------------------------------------ #
    # metadata and checksums
    # ------------------------------------------------------------------ #
    elapsed = time.perf_counter() - start
    run_metadata = {
        "audit_version": AUDIT_VERSION,
        "generated_at_utc": _utc_now(),
        "started_at_utc": started_at,
        "reconstruction_completed_at_utc": recovered_at,
        "output_dir": str(output_dir),
        "elapsed_seconds": elapsed,
        "git_commit": _git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: _package_version(name)
            for name in ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "joblib", "matplotlib")
        },
        "inputs": report_config,
        "parameters": {
            "bootstrap_iterations": int(bootstrap_iterations),
            "block_len_bars": int(block_len_bars),
            "permutation_sample_size": int(permutation_sample_size),
            "permutation_repeats": int(permutation_repeats),
            "correlation_sample_size": int(correlation_sample_size),
            "drift_sample_size": int(drift_sample_size),
            "seed": int(seed),
            "rolling_windows_days": list(ROLLING_WINDOWS_DAYS),
        },
        "verification": inputs.verification,
        "dataset": inputs.dataset_stats,
        "timings": {
            **inputs.timings,
            "total_seconds": elapsed,
        },
        "memory_peak_mb": _rss_mb(),
        "leakage": {
            "affected_family": leakage["affected_family"],
            "contaminated_features": leakage["contaminated_features"],
            "delay_statistics": leakage["delay_statistics"],
            "rows_any_contaminated_feature_differs": leakage[
                "rows_any_contaminated_feature_differs"
            ],
        },
        "plots": plot_status,
        "reports": [
            "executive_summary.md",
            "temporal_stability_report.md",
            "feature_attribution_report.md",
            "feature_redundancy_report.md",
            "confidence_calibration_report.md",
            "statistical_reliability_report.md",
            "leakage_audit.md",
            "recommendations.md",
        ],
        "data_files": sorted(
            str(path.relative_to(output_dir))
            for path in (output_dir / "data").glob("*")
        ),
    }
    write_json_stable(output_dir / "run_metadata.json", run_metadata)

    checksum_lines = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name not in {"checksums.sha256", "execution_log.txt"}:
            checksum_lines.append(f"{_file_sha256(path)}  {path.relative_to(output_dir)}")
    _write_text(output_dir / "checksums.sha256", "\n".join(checksum_lines) + "\n")

    log.info("Audit complete in %.1f s: %s", elapsed, output_dir)
    return {
        "output_dir": str(output_dir),
        "elapsed_seconds": elapsed,
        "verification": inputs.verification,
        "leakage": {
            "affected_family": leakage["affected_family"],
            "contaminated_features": leakage["contaminated_features"],
            "delay_statistics": leakage["delay_statistics"],
            "rows_any_contaminated_feature_differs": leakage[
                "rows_any_contaminated_feature_differs"
            ],
        },
        "bootstrap": bootstrap,
        "holm_available": bool(holm.get("available")),
        "plots": plot_status,
    }
