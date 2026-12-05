"""Feature-ablation experiment runner for BONZO binary RF training.

This module runs controlled ablation experiments where ONLY the selected feature
families differ. Dataset loading, labels, chronological purged splits, model
hyperparameters, seed, and evaluation methodology are held constant and verified
against the original baseline experiment artifacts.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import DataPaths, TrainingConfig
from .data import dataset_statistics, load_training_frame, source_fingerprint
from .evaluation import (
    binary_metrics,
    evaluate_model,
    majority_metrics,
    metrics_by_group,
    session_labels,
    volatility_regimes,
    volatility_thresholds,
)
from .features import BUY, LABELS, SELL, build_features, feature_schema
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
from .pipeline import _metrics_table, _package_version, _reproducibility, _status_by_split, _write_report
from .splits import PURGED, TEST, TRAIN, UNLABELED, VALIDATION, assign_chronological_splits

LOGGER_NAME = "bonzo.ablation"

# Canonical family mapping by feature group from features.feature_schema().
# Group names come from the feature builder: price, atr, structure, atr_structure, session, quality.
GROUP_TO_FAMILY = {
    "price": "price_action",
    "atr": "atr_volatility",
    "structure": "pivot_structure",
    "atr_structure": "atr_structure",
    "session": "session_time",
    "quality": "data_quality",
}
FAMILY_ORDER = [
    "price_action",
    "atr_volatility",
    "pivot_structure",
    "atr_structure",
    "session_time",
    "data_quality",
]
FAMILY_LABELS = {
    "price_action": "Price action",
    "atr_volatility": "ATR / volatility",
    "pivot_structure": "Pivot structure",
    "atr_structure": "ATR structure",
    "session_time": "Session / time",
    "data_quality": "Data quality",
}


@dataclass(frozen=True)
class ExperimentDef:
    experiment_id: str
    name: str
    description: str
    families: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "description": self.description,
            "included_feature_families": list(self.families),
            "included_feature_families_labels": [FAMILY_LABELS[f] for f in self.families],
        }


def default_experiment_defs() -> list[ExperimentDef]:
    return [
        ExperimentDef(
            "A",
            "Price Action Only",
            "Establish predictive performance of raw candle and price-action features.",
            ("price_action",),
        ),
        ExperimentDef(
            "B",
            "Price Action + ATR",
            "Measure contribution of volatility information.",
            ("price_action", "atr_volatility"),
        ),
        ExperimentDef(
            "C",
            "Price Action + Market Structure",
            "Measure contribution of both structural systems.",
            ("price_action", "pivot_structure", "atr_structure"),
        ),
        ExperimentDef(
            "D",
            "Full Feature Set",
            "Reproduce the original 74-feature baseline.",
            (
                "price_action",
                "atr_volatility",
                "pivot_structure",
                "atr_structure",
                "session_time",
                "data_quality",
            ),
        ),
        ExperimentDef(
            "E",
            "Price Action + Pivot Structure",
            "Isolate pivot-structure contribution over price action.",
            ("price_action", "pivot_structure"),
        ),
        ExperimentDef(
            "F",
            "Price Action + ATR Structure",
            "Isolate ATR-structure contribution over price action.",
            ("price_action", "atr_structure"),
        ),
        ExperimentDef(
            "G",
            "No Session/Quality (Structural + Volatility)",
            "Complete feature set without session/time and data-quality features.",
            (
                "price_action",
                "atr_volatility",
                "pivot_structure",
                "atr_structure",
            ),
        ),
    ]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def config_hash(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return _sha256_bytes(raw)


def _stable_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=False, default=_json_default) + "\n"


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def write_json_stable(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_stable_json(payload), encoding="utf-8")
    return target


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_family_map(config: FeatureConfig) -> dict[str, dict[str, Any]]:
    """Map every feature to a family using the actual feature schema (source of truth)."""
    schema = feature_schema(config)
    mapping: dict[str, dict[str, Any]] = {}
    for item in schema:
        if item.group not in GROUP_TO_FAMILY:
            raise ValueError(
                f"Feature '{item.name}' has unknown group '{item.group}'. "
                f"Known groups: {sorted(GROUP_TO_FAMILY)}"
            )
        family = GROUP_TO_FAMILY[item.group]
        if item.name in mapping:
            raise ValueError(f"Duplicate feature in schema: {item.name}")
        mapping[item.name] = {
            "name": item.name,
            "group": item.group,
            "family": family,
            "family_label": FAMILY_LABELS[family],
            "description": item.description,
        }
    # Validate all 74 accounted for and groups covered.
    names = [item.name for item in schema]
    if len(names) != len(set(names)):
        raise ValueError("Feature schema contains duplicate names")
    if sorted(mapping) != sorted(names):
        raise ValueError("Family map does not cover schema exactly")
    return mapping


def resolve_experiment_features(
    defn: ExperimentDef,
    family_map: Mapping[str, Mapping[str, Any]],
    *,
    ordered_features: Sequence[str],
) -> list[str]:
    unknown = [f for f in defn.families if f not in FAMILY_LABELS]
    if unknown:
        raise ValueError(f"Experiment {defn.experiment_id} has unknown families: {unknown}")
    selected = [name for name in ordered_features if family_map[name]["family"] in set(defn.families)]
    if not selected:
        raise ValueError(f"Experiment {defn.experiment_id} selected zero features")
    return selected


def validate_feature_accounting(
    defs: Sequence[ExperimentDef],
    family_map: Mapping[str, Mapping[str, Any]],
    ordered_features: Sequence[str],
    *,
    expected_total: int = 74,
) -> dict[str, Any]:
    names = list(ordered_features)
    if len(names) != expected_total:
        raise ValueError(
            f"Expected exactly {expected_total} features, found {len(names)}. "
            "Refusing to run ablation with unexpected feature inventory."
        )
    if len(names) != len(set(names)):
        raise ValueError("Duplicate feature names in ordered feature list")
    if set(names) != set(family_map.keys()):
        raise ValueError("Family map keys do not match feature list")
    # every feature belongs to exactly one known family
    for name in names:
        fam = family_map[name]["family"]
        if fam not in FAMILY_LABELS:
            raise ValueError(f"Feature {name} mapped to unknown family {fam}")
    # family coverage
    families_present = {family_map[n]["family"] for n in names}
    missing_families = [f for f in FAMILY_ORDER if f not in families_present]
    if missing_families:
        raise ValueError(f"Feature inventory missing families: {missing_families}")
    # experiment coverage checks
    exp_reports = []
    for d in defs:
        feats = resolve_experiment_features(d, family_map, ordered_features=names)
        fams = sorted({family_map[n]["family"] for n in feats})
        exp_reports.append({
            "experiment_id": d.experiment_id,
            "families": list(d.families),
            "feature_count": len(feats),
            "families_present": fams,
        })
    # D must be the full set when present in the suite
    d = next((x for x in defs if x.experiment_id == "D"), None)
    if d is not None:
        d_feats = resolve_experiment_features(d, family_map, ordered_features=names)
        if d_feats != names:
            raise ValueError("Experiment D must contain the full ordered feature set")
    return {
        "total_features": len(names),
        "families": {
            fam: {
                "label": FAMILY_LABELS[fam],
                "count": sum(1 for n in names if family_map[n]["family"] == fam),
                "features": [n for n in names if family_map[n]["family"] == fam],
            }
            for fam in FAMILY_ORDER
        },
        "experiments": exp_reports,
    }


# ---------------------------------------------------------------------------
# Baseline artifact loading / verification
# ---------------------------------------------------------------------------

@dataclass
class BaselineArtifacts:
    experiment_dir: Path
    config: TrainingConfig
    training_config_raw: dict[str, Any]
    split_stats: dict[str, Any]
    model_metadata: dict[str, Any]
    dataset_statistics: dict[str, Any]
    label_statistics: dict[str, Any]
    feature_schema_payload: dict[str, Any]
    ordered_features: list[str]
    family_map: dict[str, dict[str, Any]]

    @property
    def config_hash(self) -> str:
        return config_hash(self.training_config_raw)


def _require_file(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required baseline artifact ({label}): {path}")
    return path


def load_baseline_artifacts(experiment_dir: str | Path) -> BaselineArtifacts:
    root = Path(experiment_dir)
    if not root.exists():
        raise FileNotFoundError(f"Baseline experiment directory not found: {root}")
    training_config_raw = _read_json(_require_file(root / "training_config.json", "training_config.json"))
    config = TrainingConfig.from_dict(training_config_raw)
    split_stats = _read_json(_require_file(root / "split_statistics.json", "split_statistics.json"))
    model_metadata = _read_json(_require_file(root / "model_metadata.json", "model_metadata.json"))
    dataset_stats = _read_json(_require_file(root / "dataset_statistics.json", "dataset_statistics.json"))
    label_stats = _read_json(_require_file(root / "label_statistics.json", "label_statistics.json"))
    feature_schema_payload = _read_json(_require_file(root / "feature_schema.json", "feature_schema.json"))

    ordered_features = list(feature_schema_payload.get("features") or [])
    if not ordered_features:
        raise ValueError("Baseline feature_schema.json missing 'features' list")
    # Validate schema matches config-generated schema exactly.
    expected = [item.name for item in feature_schema(config.features)]
    if ordered_features != expected:
        raise ValueError(
            "Baseline feature_schema.json feature list does not match feature_schema(config.features). "
            "Refusing to continue to avoid feature drift."
        )
    family_map = build_family_map(config.features)
    if set(ordered_features) != set(family_map.keys()):
        raise ValueError("Family map does not match baseline feature schema")
    # Validate split stats contain required boundaries.
    boundaries = split_stats.get("boundaries")
    if not isinstance(boundaries, dict):
        raise ValueError("Baseline split_statistics.json missing boundaries")
    required_boundary_keys = {
        "total_eligible", "purge_bars", "embargo_bars",
        "train_first_row_index", "train_last_row_index",
        "validation_first_row_index", "validation_last_row_index",
        "test_first_row_index", "test_last_row_index",
    }
    missing = sorted(required_boundary_keys - set(boundaries.keys()))
    if missing:
        raise ValueError(f"Baseline split_statistics.json boundaries missing keys: {missing}")
    return BaselineArtifacts(
        experiment_dir=root,
        config=config,
        training_config_raw=training_config_raw,
        split_stats=split_stats,
        model_metadata=model_metadata,
        dataset_statistics=dataset_stats,
        label_statistics=label_stats,
        feature_schema_payload=feature_schema_payload,
        ordered_features=ordered_features,
        family_map=family_map,
    )


def verify_baseline_reproducibility(
    baseline: BaselineArtifacts,
    *,
    frame: pd.DataFrame,
    label_result,
    split_result,
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Assert the in-memory dataset/labels/splits/features match the baseline artifacts."""
    errors: list[str] = []

    # Features
    if list(feature_names) != baseline.ordered_features:
        errors.append("Generated feature list differs from baseline feature_schema.json")
    if len(feature_names) != 74:
        errors.append(f"Generated feature count is {len(feature_names)}, expected 74")

    # Dataset basic identity
    ds = baseline.dataset_statistics
    if int(ds.get("rows", -1)) != len(frame):
        errors.append(f"Row count mismatch: baseline={ds.get('rows')} actual={len(frame)}")
    if ds.get("first_timestamp") and str(ds.get("first_timestamp")) != str(pd.Timestamp(frame["timestamp"].iloc[0])):
        # tolerate formatting differences by comparing parsed timestamps
        try:
            if pd.Timestamp(ds["first_timestamp"]) != pd.Timestamp(frame["timestamp"].iloc[0]):
                errors.append("first_timestamp mismatch vs baseline")
        except Exception:
            errors.append("Could not parse baseline first_timestamp")
    if ds.get("last_timestamp"):
        try:
            if pd.Timestamp(ds["last_timestamp"]) != pd.Timestamp(frame["timestamp"].iloc[-1]):
                errors.append("last_timestamp mismatch vs baseline")
        except Exception:
            errors.append("Could not parse baseline last_timestamp")

    # Label identity
    ls = baseline.label_statistics
    actual_ls = label_result.statistics
    for key in ("rows", "resolved", "excluded"):
        if int(ls.get(key, -1)) != int(actual_ls.get(key, -2)):
            errors.append(f"label_statistics.{key} mismatch: baseline={ls.get(key)} actual={actual_ls.get(key)}")
    for cls in ("BUY", "SELL"):
        b = int((ls.get("class_counts") or {}).get(cls, -1))
        a = int((actual_ls.get("class_counts") or {}).get(cls, -2))
        if b != a:
            errors.append(f"label class count {cls} mismatch: baseline={b} actual={a}")

    # Split identity
    bs = baseline.split_stats
    as_ = split_result.statistics
    for key in ("counts", "boundaries"):
        bval = bs.get(key)
        aval = as_.get(key)
        # normalize ints
        if json.loads(_stable_json(bval)) != json.loads(_stable_json(aval)):
            errors.append(f"split_statistics.{key} mismatch vs baseline")
    # explicit boundary checks
    bb = bs.get("boundaries", {})
    ab = as_.get("boundaries", {})
    for k in [
        "total_eligible", "purge_bars", "embargo_bars",
        "train_first_row_index", "train_last_row_index",
        "validation_first_row_index", "validation_last_row_index",
        "test_first_row_index", "test_last_row_index",
        "train_label_end_max", "validation_label_end_max",
    ]:
        if k in bb and int(bb[k]) != int(ab.get(k, -999999)):
            errors.append(f"split boundary {k} mismatch: baseline={bb[k]} actual={ab.get(k)}")

    # Purged/unlabeled must not leak into train/val/test
    split = split_result.split.astype(str)
    label_status = pd.Series(label_result.labels["label_status"].astype(str).to_numpy())
    # splits only assigned to labeled rows
    in_split = split.isin([TRAIN, VALIDATION, TEST])
    labeled = label_status.isin([BUY, SELL])
    if bool((in_split & ~labeled).any()):
        errors.append("Found non-labeled rows inside train/validation/test split")
    # Purged rows are labeled but must not appear in train/val/test
    if bool((split == PURGED).any() and (split.isin([TRAIN, VALIDATION, TEST]) & (split == PURGED)).any()):
        errors.append("Purged rows leaked into a split")

    ok = len(errors) == 0
    return {
        "ok": ok,
        "errors": errors,
        "checked": {
            "rows": len(frame),
            "feature_count": len(feature_names),
            "resolved": int(actual_ls.get("resolved", 0)),
            "train": int((split == TRAIN).sum()),
            "validation": int((split == VALIDATION).sum()),
            "test": int((split == TEST).sum()),
            "purged": int((split == PURGED).sum()),
        },
    }


# ---------------------------------------------------------------------------
# Metrics / stats helpers
# ---------------------------------------------------------------------------

def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except Exception:
        return None
    if not math.isfinite(f):
        return None
    return f


def balanced_accuracy_from_overall(overall: Mapping[str, Any]) -> float | None:
    buy = overall.get("buy") or {}
    sell = overall.get("sell") or {}
    br = _safe_float(buy.get("recall"))
    sr = _safe_float(sell.get("recall"))
    if br is None or sr is None:
        return None
    return (br + sr) / 2.0


def extract_primary_metrics(bundle: Mapping[str, Any]) -> dict[str, Any]:
    overall = bundle.get("overall") or {}
    return {
        "rows": overall.get("rows"),
        "accuracy": _safe_float(overall.get("accuracy")),
        "balanced_accuracy": balanced_accuracy_from_overall(overall),
        "macro_f1": _safe_float(overall.get("macro_f1")),
        "weighted_f1": _safe_float(overall.get("weighted_f1")),
        "buy_precision": _safe_float((overall.get("buy") or {}).get("precision")),
        "buy_recall": _safe_float((overall.get("buy") or {}).get("recall")),
        "sell_precision": _safe_float((overall.get("sell") or {}).get("precision")),
        "sell_recall": _safe_float((overall.get("sell") or {}).get("recall")),
        "roc_auc": _safe_float(overall.get("roc_auc")),
        "pr_auc": _safe_float(overall.get("pr_auc")),
        "log_loss": _safe_float(overall.get("log_loss")),
        "brier_score": _safe_float(overall.get("brier_score")),
        "confusion_matrix": overall.get("confusion_matrix"),
    }


def _bootstrap_ci(values: np.ndarray, *, alpha: float = 0.05) -> dict[str, float | None]:
    if values.size == 0:
        return {"low": None, "high": None}
    low = float(np.quantile(values, alpha / 2))
    high = float(np.quantile(values, 1 - alpha / 2))
    return {"low": low, "high": high}


def _score_metric(y_s: np.ndarray, p_s: np.ndarray, *, metric: str, threshold: float) -> float:
    pred = np.where(p_s >= threshold, BUY, SELL)
    if metric == "accuracy":
        return float(np.mean(pred == y_s))
    if metric == "roc_auc":
        if len(set(y_s.tolist())) < 2:
            return float("nan")
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score((y_s == BUY).astype(int), p_s))
    raise ValueError(f"unsupported metric: {metric}")


def _bootstrap_chunk(
    y: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    *,
    metric: str,
    threshold: float,
    seed: int,
    n: int,
    n_iter: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(int(n_iter), dtype=np.float64)
    for i in range(int(n_iter)):
        idx = rng.integers(0, n, size=n)
        out[i] = _score_metric(y[idx], pa[idx], metric=metric, threshold=threshold) - _score_metric(
            y[idx], pb[idx], metric=metric, threshold=threshold
        )
    return out


def paired_bootstrap_delta(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    *,
    metric: str,
    iterations: int = 2000,
    seed: int = 42,
    threshold: float = 0.5,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Bootstrap CI for metric(A)-metric(B) on paired observations."""
    n = len(y_true)
    if n == 0:
        raise ValueError("empty arrays")
    if not (len(y_true) == len(prob_a) == len(prob_b)):
        raise ValueError("paired arrays must have same length")
    y = np.asarray(y_true, dtype=object).astype(str)
    pa = np.asarray(prob_a, dtype=np.float64)
    pb = np.asarray(prob_b, dtype=np.float64)
    iterations = int(iterations)
    n_jobs = int(n_jobs) if n_jobs is not None else 1
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    n_jobs = max(1, min(n_jobs, iterations))

    if n_jobs == 1:
        deltas = _bootstrap_chunk(y, pa, pb, metric=metric, threshold=threshold, seed=int(seed), n=n, n_iter=iterations)
    else:
        from joblib import Parallel, delayed

        ss = np.random.SeedSequence(int(seed))
        child_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(n_jobs)]
        base = iterations // n_jobs
        extra = iterations % n_jobs
        chunks = [base + (1 if i < extra else 0) for i in range(n_jobs)]
        parts = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_bootstrap_chunk)(y, pa, pb, metric=metric, threshold=threshold, seed=child_seeds[i], n=n, n_iter=chunks[i])
            for i in range(n_jobs)
            if chunks[i] > 0
        )
        deltas = np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)

    valid = deltas[np.isfinite(deltas)]
    mean = float(np.mean(valid)) if valid.size else None
    ci = _bootstrap_ci(valid)
    # two-sided p-ish: proportion of bootstrap deltas crossing 0 (not a substitute for formal test)
    if valid.size:
        p_two_sided = float(2 * min(np.mean(valid <= 0), np.mean(valid >= 0)))
    else:
        p_two_sided = None
    return {
        "metric": metric,
        "iterations": int(iterations),
        "n": int(n),
        "mean_delta_a_minus_b": mean,
        "ci_low": ci["low"],
        "ci_high": ci["high"],
        "bootstrap_p_two_sided_approx": p_two_sided,
        "valid_iterations": int(valid.size),
        "n_jobs": int(n_jobs),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    """Paired McNemar test on correctness of two classifiers.

    Uses SciPy's exact two-sided binomial test for numerical stability on large
    discordant counts (the naive math.comb loop can overflow when converted to float).
    """
    y = np.asarray(y_true, dtype=object).astype(str)
    a = np.asarray(pred_a, dtype=object).astype(str)
    b = np.asarray(pred_b, dtype=object).astype(str)
    if not (len(y) == len(a) == len(b)):
        raise ValueError("paired arrays must have same length")
    a_correct = a == y
    b_correct = b == y
    # contingency: [[both correct, a correct b wrong],[a wrong b correct, both wrong]]
    both_correct = int(np.sum(a_correct & b_correct))
    a_only = int(np.sum(a_correct & ~b_correct))  # b wrong, a right
    b_only = int(np.sum(~a_correct & b_correct))  # a wrong, b right
    both_wrong = int(np.sum(~a_correct & ~b_correct))
    n_discordant = a_only + b_only
    result: dict[str, Any] = {
        "n": int(len(y)),
        "both_correct": both_correct,
        "a_correct_b_wrong": a_only,
        "a_wrong_b_correct": b_only,
        "both_wrong": both_wrong,
        "discordant": n_discordant,
    }
    if n_discordant == 0:
        result.update({
            "test": "mcnemar_exact_binomial",
            "statistic": 0.0,
            "statistic_chi2_cc": 0.0,
            "p_value_exact": 1.0,
            "p_value_chi2_cc": 1.0,
            "note": "No discordant pairs; classifiers made identical errors on this sample.",
        })
        return result

    # Exact two-sided binomial test (stable for very large n_discordant).
    from scipy.stats import binomtest

    k = min(a_only, b_only)
    p_exact = float(binomtest(k, n=n_discordant, p=0.5, alternative="two-sided").pvalue)

    # chi-square with continuity correction (reference only)
    chi2_cc = ((abs(a_only - b_only) - 1) ** 2) / n_discordant
    try:
        from scipy.stats import chi2 as chi2_dist

        p_chi2 = float(chi2_dist.sf(chi2_cc, df=1))
    except Exception:
        p_chi2 = None
    result.update({
        "test": "mcnemar_exact_binomial",
        "statistic_chi2_cc": float(chi2_cc),
        "p_value_exact": float(p_exact),
        "p_value_chi2_cc": p_chi2,
        "note": "Exact two-sided binomial p-value reported (scipy.stats.binomtest); chi-square with continuity correction included as reference.",
    })
    return result


def compare_predictions(
    *,
    name_a: str,
    name_b: str,
    y_true: np.ndarray,
    prob_a: np.ndarray,
    pred_a: np.ndarray,
    prob_b: np.ndarray,
    pred_b: np.ndarray,
    iterations: int,
    seed: int,
    threshold: float = 0.5,
    n_jobs: int = 1,
) -> dict[str, Any]:
    out = {
        "a": name_a,
        "b": name_b,
        "n": int(len(y_true)),
        "bootstrap_iterations": int(iterations),
        "bootstrap_seed": int(seed),
        "threshold": float(threshold),
    }
    out["accuracy_delta_bootstrap"] = paired_bootstrap_delta(y_true, prob_a, prob_b, metric="accuracy", iterations=iterations, seed=seed, threshold=threshold, n_jobs=n_jobs)
    out["roc_auc_delta_bootstrap"] = paired_bootstrap_delta(y_true, prob_a, prob_b, metric="roc_auc", iterations=iterations, seed=seed + 1, threshold=threshold, n_jobs=n_jobs)
    out["mcnemar"] = mcnemar_test(y_true, pred_a, pred_b)
    return out


# ---------------------------------------------------------------------------
# Core execution
# ---------------------------------------------------------------------------

@dataclass
class PreparedData:
    frame: pd.DataFrame
    features_all: pd.DataFrame
    label_result: Any
    split_result: Any
    work: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    feature_names_all: list[str]
    atr_cutoffs: tuple[float, ...]
    verification: dict[str, Any]
    dataset_stats: dict[str, Any]


def prepare_data(
    *,
    baseline: BaselineArtifacts,
    source: Path,
    atr: Path,
    pivot: Path,
    limit_rows: int | None = None,
) -> PreparedData:
    """Load data once, build features/labels/splits once, verify against baseline."""
    config = baseline.config
    frame = load_training_frame(
        DataPaths(source=source, atr=atr, pivot=pivot, output_dir=Path(".")),
        expected_bar_minutes=config.labels.expected_bar_minutes,
    )
    full_rows = len(frame)
    if limit_rows is not None:
        frame = frame.iloc[: int(limit_rows)].copy()
    features = build_features(frame, config.features).astype(np.float32)
    feature_names_all = list(features.columns)
    # schema must match baseline
    if feature_names_all != baseline.ordered_features:
        raise ValueError(
            "Generated feature columns do not match baseline feature schema. "
            "This would invalidate the ablation comparison."
        )
    label_result = build_labels(frame, config.labels)
    labels = label_result.labels
    meta = pd.DataFrame(
        {
            "timestamp": frame["timestamp"].to_numpy(),
            "row_index": np.arange(len(frame), dtype=np.int64),
            "meta_atr": pd.to_numeric(frame[config.labels.atr_column], errors="coerce").to_numpy(dtype=np.float64),
            "meta_struct_trend": frame["struct_trend"].astype(str).to_numpy(),
            "meta_atr_trend": frame["atr_trend"].astype(str).to_numpy() if "atr_trend" in frame else "",
        },
        index=frame.index,
    )
    work = pd.concat([features, labels, meta], axis=1)
    split_result = assign_chronological_splits(work, config.split, label_horizon=config.labels.horizon)
    work["split"] = split_result.split
    # verify before expensive training
    verification = verify_baseline_reproducibility(
        baseline,
        frame=frame,
        label_result=label_result,
        split_result=split_result,
        feature_names=feature_names_all,
    )
    if limit_rows is None and not verification["ok"]:
        raise ValueError(
            "Baseline reproducibility verification failed:\n- " + "\n- ".join(verification["errors"])
        )
    # If limit_rows is used (smoke/debug), we allow mismatch but report it loudly.
    train = work.loc[work["split"] == TRAIN].copy()
    validation = work.loc[work["split"] == VALIDATION].copy()
    test = work.loc[work["split"] == TEST].copy()
    if train.empty or validation.empty or test.empty:
        raise RuntimeError("One or more splits are empty")
    atr_cutoffs = volatility_thresholds(train["meta_atr"])
    ds = dataset_statistics(frame)
    ds["full_source_rows"] = int(full_rows)
    ds["rows_used"] = int(len(frame))
    return PreparedData(
        frame=frame,
        features_all=features,
        label_result=label_result,
        split_result=split_result,
        work=work,
        train=train,
        validation=validation,
        test=test,
        feature_names_all=feature_names_all,
        atr_cutoffs=tuple(float(x) for x in atr_cutoffs),
        verification=verification,
        dataset_stats=ds,
    )


def _common_row_ids(df: pd.DataFrame) -> pd.Series:
    # Stable row identifier for paired comparisons: source row index + timestamp.
    return df["row_index"].astype(np.int64)


def _assert_same_rows(name: str, a: pd.Series, b: pd.Series) -> None:
    if len(a) != len(b) or not np.array_equal(a.to_numpy(), b.to_numpy()):
        raise ValueError(f"Row identity mismatch for {name}: experiments are not comparable")


def _regime_rows(
    *,
    y_true: np.ndarray,
    prob: np.ndarray,
    pred: np.ndarray,
    atr: np.ndarray,
    timestamps: np.ndarray,
    atr_cutoffs: Sequence[float],
    min_rows: int,
    experiment_id: str,
    split_name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    y = np.asarray(y_true, dtype=object).astype(str)
    p = np.asarray(prob, dtype=np.float64)
    pred = np.asarray(pred, dtype=object).astype(str)
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))

    def add_group(kind: str, group_name: str, mask: np.ndarray):
        n = int(mask.sum())
        entry: dict[str, Any] = {
            "experiment": experiment_id,
            "split": split_name,
            "group_kind": kind,
            "group": str(group_name),
            "rows": n,
            "min_rows": int(min_rows),
            "sufficient": bool(n >= min_rows),
        }
        if n == 0:
            entry.update({"accuracy": None, "balanced_accuracy": None, "macro_f1": None, "roc_auc": None, "note": "empty group"})
            rows.append(entry)
            return
        yy = y[mask]
        pp = p[mask]
        ppred = pred[mask]
        both = len(set(yy.tolist())) == 2
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

        entry["accuracy"] = float(accuracy_score(yy, ppred))
        entry["balanced_accuracy"] = float(balanced_accuracy_score(yy, ppred))
        entry["macro_f1"] = float(f1_score(yy, ppred, labels=list(LABELS), average="macro", zero_division=0))
        entry["roc_auc"] = float(roc_auc_score((yy == BUY).astype(int), pp)) if both else None
        if n < min_rows:
            entry["note"] = "below min_rows; interpret with caution"
        elif not both:
            entry["note"] = "only one class present; ROC-AUC undefined"
        else:
            entry["note"] = ""
        rows.append(entry)

    # year
    years = ts.year.astype(int)
    for year in sorted(pd.unique(years)):
        add_group("year", str(int(year)), years == int(year))
    # session
    sess = session_labels(ts)
    for name in ["asia", "london", "london_new_york_overlap", "new_york", "off_hours"]:
        add_group("session", name, sess == name)
    # volatility regime
    regs = volatility_regimes(np.asarray(atr, dtype=np.float64), atr_cutoffs)
    for name in ["low_volatility", "medium_volatility", "high_volatility", "unknown"]:
        add_group("volatility_regime", name, regs == name)
    return rows


def evaluate_split_bundle(
    *,
    y: pd.Series,
    pred_df: pd.DataFrame,
    atr: pd.Series,
    timestamps: pd.Series,
    atr_cutoffs: Sequence[float],
    threshold: float,
    bins: int,
) -> dict[str, Any]:
    return evaluate_model(
        y,
        pred_df["buy_probability"].to_numpy(),
        threshold=threshold,
        bins=bins,
        atr=atr,
        timestamps=timestamps,
        volatility_cutoffs=atr_cutoffs,
    )


def _memory_mb() -> float | None:
    # Best-effort RSS.
    try:
        import psutil  # type: ignore

        return float(psutil.Process().memory_info().rss / 1_048_576)
    except Exception:
        pass
    try:
        # Linux
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            parts = f.read().split()
        if len(parts) >= 2:
            rss_pages = int(parts[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return float(rss_pages * page_size / 1_048_576)
    except Exception:
        return None
    return None


class MemoryTracker:
    def __init__(self) -> None:
        self.peak_mb: float | None = _memory_mb()

    def update(self) -> float | None:
        cur = _memory_mb()
        if cur is None:
            return self.peak_mb
        if self.peak_mb is None or cur > self.peak_mb:
            self.peak_mb = cur
        return cur


def _fmt_num(v: Any, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    try:
        f = float(v)
    except Exception:
        return str(v)
    if not math.isfinite(f):
        return "n/a"
    return f"{f:.{digits}f}"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_checksums(root: Path) -> Path:
    entries = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "checksums.sha256":
            continue
        rel = p.relative_to(root).as_posix()
        entries.append(f"{_file_sha256(p)}  {rel}")
    out = root / "checksums.sha256"
    out.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")
    return out


def build_experiment_definition_payload(
    *,
    baseline: BaselineArtifacts,
    defs: Sequence[ExperimentDef],
    family_map: Mapping[str, Mapping[str, Any]],
    ordered_features: Sequence[str],
) -> dict[str, Any]:
    accounting = validate_feature_accounting(defs, family_map, ordered_features, expected_total=74)
    experiments = []
    for d in defs:
        feats = resolve_experiment_features(d, family_map, ordered_features=ordered_features)
        families = {}
        for fam in d.families:
            fam_feats = [n for n in feats if family_map[n]["family"] == fam]
            families[fam] = {
                "label": FAMILY_LABELS[fam],
                "feature_count": len(fam_feats),
                "features": fam_feats,
            }
        payload = {
            **d.to_dict(),
            "feature_count": len(feats),
            "features": feats,
            "families_detail": families,
        }
        payload["config_hash"] = config_hash(payload)
        experiments.append(payload)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_experiment_dir": str(baseline.experiment_dir),
        "baseline_training_config_hash": baseline.config_hash,
        "feature_accounting": accounting,
        "experiments": experiments,
    }


def _artifact_paths(out: Path, exp_id: str) -> dict[str, Path]:
    return {
        "metrics_validation": out / "metrics" / f"{exp_id}_validation.json",
        "metrics_test": out / "metrics" / f"{exp_id}_test.json",
        "pred_validation": out / "predictions" / f"{exp_id}_validation.parquet",
        "pred_test": out / "predictions" / f"{exp_id}_test.parquet",
        "importance": out / "feature_importance" / f"{exp_id}_random_forest_importance.csv",
        "permutation": out / "feature_importance" / f"{exp_id}_permutation_importance.csv",
        "model": out / "models" / f"{exp_id}_random_forest.joblib",
        "manifest": out / "manifests" / f"{exp_id}.json",
    }


def _experiment_complete(out: Path, exp_id: str, expected_hash: str) -> bool:
    paths = _artifact_paths(out, exp_id)
    manifest = paths["manifest"]
    if not manifest.exists():
        return False
    try:
        payload = _read_json(manifest)
    except Exception:
        return False
    if payload.get("experiment_id") != exp_id:
        return False
    if payload.get("definition_hash") != expected_hash:
        return False
    if payload.get("status") != "completed":
        return False
    required = ["metrics_validation", "metrics_test", "pred_validation", "pred_test", "importance", "model", "manifest"]
    for k in required:
        p = paths[k]
        if not p.exists():
            return False
    # checksum validation for listed files
    hashes = payload.get("artifact_sha256") or {}
    for k, p in paths.items():
        if k == "permutation" and not p.exists():
            continue
        if p.exists():
            expected = hashes.get(k)
            if expected and _file_sha256(p) != expected:
                return False
    return True


def _save_predictions(
    path: Path,
    *,
    split_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    split_name: str,
    experiment_id: str,
    threshold: float,
) -> pd.DataFrame:
    out = pd.DataFrame({
        "row_index": split_df["row_index"].astype(np.int64).to_numpy(),
        "timestamp": pd.to_datetime(split_df["timestamp"], utc=True).to_numpy(),
        "split": split_name,
        "label": split_df["label"].astype(str).to_numpy(),
        "meta_atr": pd.to_numeric(split_df["meta_atr"], errors="coerce").to_numpy(dtype=np.float64),
        "experiment_id": experiment_id,
        "buy_probability": pred_df["buy_probability"].to_numpy(dtype=np.float64),
        "sell_probability": pred_df["sell_probability"].to_numpy(dtype=np.float64),
        "prediction": pred_df["prediction"].astype(str).to_numpy(),
        "threshold": float(threshold),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out



def _validate_prediction_frame(df: pd.DataFrame, *, exp_id: str, split_name: str) -> None:
    required = {"row_index","timestamp","split","label","experiment_id","buy_probability","prediction"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{exp_id} {split_name} predictions missing columns: {missing}")
    if len(df) == 0:
        raise ValueError(f"{exp_id} {split_name} predictions are empty")
    if df["row_index"].duplicated().any():
        raise ValueError(f"{exp_id} {split_name} predictions contain duplicate row_index")
    if not df["row_index"].is_monotonic_increasing:
        raise ValueError(f"{exp_id} {split_name} predictions row_index must be sorted ascending")
    if (df["split"].astype(str) != split_name).any():
        raise ValueError(f"{exp_id} {split_name} predictions split column mismatch")
    if (df["experiment_id"].astype(str) != exp_id).any():
        raise ValueError(f"{exp_id} {split_name} predictions experiment_id mismatch")
    probs = pd.to_numeric(df["buy_probability"], errors="coerce")
    arr = probs.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{exp_id} {split_name} predictions contain non-finite probabilities")
    if ((arr < 0.0) | (arr > 1.0)).any():
        raise ValueError(f"{exp_id} {split_name} predictions contain probabilities outside [0,1]")
    labels = set(df["label"].astype(str).unique())
    bad = labels - set(LABELS)
    if bad:
        raise ValueError(f"{exp_id} {split_name} predictions contain invalid labels: {sorted(bad)}")
    preds = set(df["prediction"].astype(str).unique())
    badp = preds - set(LABELS)
    if badp:
        raise ValueError(f"{exp_id} {split_name} predictions contain invalid predictions: {sorted(badp)}")


def _load_saved_experiment(*, output_dir: Path, exp_id: str, expected_hash: str) -> dict[str, Any]:
    paths = _artifact_paths(output_dir, exp_id)
    manifest = _read_json(paths["manifest"])
    if manifest.get("experiment_id") != exp_id:
        raise ValueError(f"Manifest experiment_id mismatch for {exp_id}")
    if manifest.get("definition_hash") != expected_hash:
        raise ValueError(f"Manifest definition hash mismatch for {exp_id}: expected {expected_hash}, got {manifest.get('definition_hash')}")
    if manifest.get("status") != "completed":
        raise ValueError(f"Manifest status is not completed for {exp_id}")
    for k in ["metrics_validation","metrics_test","pred_validation","pred_test","importance","model","manifest"]:
        p = paths[k]
        if not p.exists():
            raise FileNotFoundError(f"Missing artifact for {exp_id}: {p}")
    hashes = manifest.get("artifact_sha256") or {}
    for k, p in paths.items():
        if not p.exists():
            continue
        expected = hashes.get(k)
        if expected:
            actual = _file_sha256(p)
            if actual != expected:
                raise ValueError(f"Artifact hash mismatch for {exp_id} {k}: {p}")
    val_bundle = _read_json(paths["metrics_validation"])
    test_bundle = _read_json(paths["metrics_test"])
    pred_val = pd.read_parquet(paths["pred_validation"])
    pred_test = pd.read_parquet(paths["pred_test"])
    _validate_prediction_frame(pred_val, exp_id=exp_id, split_name="validation")
    _validate_prediction_frame(pred_test, exp_id=exp_id, split_name="test")
    reg_path = output_dir / "metrics" / f"{exp_id}_regime_analysis.json"
    regime_rows = _read_json(reg_path) if reg_path.exists() else []
    return {"manifest": manifest, "val_bundle": val_bundle, "test_bundle": test_bundle, "pred_val": pred_val, "pred_test": pred_test, "regime_rows": regime_rows, "paths": paths}


def _collect_results_row(*, defn: ExperimentDef, exp_def: dict[str, Any], manifest: dict[str, Any], val_bundle: dict[str, Any], test_bundle: dict[str, Any], status: str) -> dict[str, Any]:
    vm = extract_primary_metrics(val_bundle)
    tm = extract_primary_metrics(test_bundle)
    return {
        "experiment_id": defn.experiment_id,
        "name": defn.name,
        "feature_count": int(exp_def.get("feature_count", manifest.get("feature_count", 0))),
        "families": "|".join(defn.families),
        "train_rows": manifest.get("train_rows"),
        "validation_rows": manifest.get("validation_rows"),
        "test_rows": manifest.get("test_rows"),
        "train_seconds": manifest.get("train_seconds"),
        "predict_seconds": manifest.get("predict_seconds"),
        "peak_memory_mb": manifest.get("peak_memory_mb"),
        **{f"val_{k}": v for k, v in vm.items() if k != "confusion_matrix"},
        **{f"test_{k}": v for k, v in tm.items() if k != "confusion_matrix"},
        "status": status,
    }


def run_ablation(
    *,
    baseline_dir: Path,
    output_dir: Path,
    experiments: Sequence[str] | None = None,
    source: Path | None = None,
    atr: Path | None = None,
    pivot: Path | None = None,
    resume: bool = False,
    force: bool = False,
    cpu_threads: int | None = None,
    permutation_importance: bool = False,
    bootstrap_iterations: int = 2000,
    min_group_rows: int = 500,
    limit_rows: int | None = None,
    console=None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run the full ablation suite. Console is a rich.console.Console or None."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
    from rich.table import Table

    console = console or Console(no_color=False)
    log_lines: list[str] = []
    def log(msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"{ts} | {msg}"
        log_lines.append(line)
        if not quiet:
            console.log(msg)

    baseline = load_baseline_artifacts(baseline_dir)
    config = baseline.config
    # source paths default to baseline reproducibility info? no - use repo defaults / args
    repo_root = Path.cwd()
    source = Path(source) if source else repo_root / "xauusd_dataset" / "processed" / "xauusd_m5.parquet"
    atr = Path(atr) if atr else repo_root / "BONZO" / "data" / "processed" / "market_structure" / "xauusd_m5_market_structure.parquet"
    pivot = Path(pivot) if pivot else repo_root / "BONZO" / "data" / "processed" / "market_structure" / "pivot_2l2r" / "pivot_structure.parquet"

    defs_all = default_experiment_defs()
    if experiments:
        wanted = {e.strip().upper() for e in experiments}
        defs = [d for d in defs_all if d.experiment_id.upper() in wanted]
        missing = sorted(wanted - {d.experiment_id.upper() for d in defs})
        if missing:
            raise ValueError(f"Unknown experiment IDs: {missing}. Valid: {[d.experiment_id for d in defs_all]}")
    else:
        defs = defs_all

    # output dir
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        if force:
            # create a fresh sibling instead of deleting
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = output_dir.parent / f"{output_dir.name}_{stamp}"
        else:
            raise FileExistsError(
                f"Output directory exists and is not empty: {output_dir}. Use --resume or --force."
            )
    _ensure_dir(output_dir)
    for sub in ("metrics", "predictions", "feature_importance", "models", "manifests", "reports"):
        _ensure_dir(output_dir / sub)

    # persist config/definitions
    run_config = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_experiment_dir": str(baseline.experiment_dir),
        "baseline_training_config_hash": baseline.config_hash,
        "source": str(source),
        "atr": str(atr),
        "pivot": str(pivot),
        "output_dir": str(output_dir),
        "experiments_requested": [d.experiment_id for d in defs],
        "resume": bool(resume),
        "force": bool(force),
        "cpu_threads": cpu_threads,
        "permutation_importance": bool(permutation_importance),
        "bootstrap_iterations": int(bootstrap_iterations),
        "min_group_rows": int(min_group_rows),
        "limit_rows": limit_rows,
        "random_seed": int(config.random_state),
        "model_random_state": int(config.model.random_state),
        "decision_threshold": float(config.model.decision_threshold),
    }
    # On resume, preserve existing config if present (source of truth for the run).
    existing_config_path = output_dir / "config.json"
    if resume and existing_config_path.exists():
        try:
            existing_cfg = _read_json(existing_config_path)
            # keep original values but record resume invocation
            existing_cfg["resumed_at_utc"] = datetime.now(timezone.utc).isoformat()
            existing_cfg["resume_invocation"] = run_config
            run_config = existing_cfg
        except Exception:
            write_json_stable(output_dir / "config.resume.json", run_config)
    else:
        write_json_stable(output_dir / "config.json", run_config)

    def_payload_path = output_dir / "experiment_definitions.json"
    if resume and def_payload_path.exists():
        def_payload = _read_json(def_payload_path)
    else:
        def_payload = build_experiment_definition_payload(
            baseline=baseline, defs=defs, family_map=baseline.family_map, ordered_features=baseline.ordered_features
        )
        write_json_stable(def_payload_path, def_payload)
    # map by id
    def_by_id = {e["experiment_id"]: e for e in def_payload["experiments"]}

    # FAST RESUME PATH: if all requested experiments are already complete, do not load the 1.7M-row dataset.
    if resume:
        incomplete = []
        for defn in defs:
            exp_def = def_by_id.get(defn.experiment_id)
            if not exp_def:
                incomplete.append((defn.experiment_id, "missing definition"))
                continue
            if not _experiment_complete(output_dir, defn.experiment_id, exp_def["config_hash"]):
                incomplete.append((defn.experiment_id, "missing or invalid artifacts/hash"))
        if incomplete:
            details = ", ".join([f"{eid} ({reason})" for eid, reason in incomplete])
            raise RuntimeError(
                "Resume requested but some experiments are not safely reusable: " + details + ". "
                "This recovery path refuses to retrain models automatically. Restore the missing artifacts from backup or complete the run explicitly."
            )
        if True:
            if not quiet:
                console.print("[bold]BONZO FEATURE ABLATION ENGINE[/bold]")
                console.print()
                console.print("[green][✓][/green] Baseline verification (saved artifacts)")
                for defn in defs:
                    console.print(f"[green][✓][/green] Experiment {defn.experiment_id} completed")
                console.print()
                console.print("[cyan][RUNNING][/cyan] Statistical comparisons")
                console.print("[dim][WAITING][/dim] Report generation")
            # Validate/load saved artifacts and generate missing reports only.
            started = time.perf_counter()
            log_lines: list[str] = []
            def _log2(msg: str) -> None:
                ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                line = f"{ts} | {msg}"
                log_lines.append(line)
                if not quiet:
                    console.log(msg)

            results_rows: list[dict[str, Any]] = []
            regime_rows_all: list[dict[str, Any]] = []
            stored_preds: dict[str, dict[str, np.ndarray]] = {}
            per_experiment: dict[str, Any] = {}

            ref_val_ids = ref_test_ids = ref_val_labels = ref_test_labels = None
            for defn in defs:
                exp_id = defn.experiment_id
                exp_def = def_by_id[exp_id]
                _log2(f"[{exp_id}] loading saved artifacts")
                loaded = _load_saved_experiment(output_dir=output_dir, exp_id=exp_id, expected_hash=exp_def["config_hash"])
                pred_val = loaded["pred_val"]
                pred_test = loaded["pred_test"]
                val_ids = pred_val["row_index"].to_numpy(dtype=np.int64)
                test_ids = pred_test["row_index"].to_numpy(dtype=np.int64)
                val_labels = pred_val["label"].astype(str).to_numpy()
                test_labels = pred_test["label"].astype(str).to_numpy()
                if ref_val_ids is None:
                    ref_val_ids, ref_test_ids, ref_val_labels, ref_test_labels = val_ids, test_ids, val_labels, test_labels
                else:
                    if not np.array_equal(ref_val_ids, val_ids):
                        raise ValueError(f"{exp_id} validation row_index does not match reference")
                    if not np.array_equal(ref_test_ids, test_ids):
                        raise ValueError(f"{exp_id} test row_index does not match reference")
                    if not np.array_equal(ref_val_labels, val_labels):
                        raise ValueError(f"{exp_id} validation labels do not match reference")
                    if not np.array_equal(ref_test_labels, test_labels):
                        raise ValueError(f"{exp_id} test labels do not match reference")
                stored_preds[exp_id] = {
                    "val_prob": pred_val["buy_probability"].to_numpy(dtype=np.float64),
                    "val_pred": pred_val["prediction"].astype(str).to_numpy(),
                    "test_prob": pred_test["buy_probability"].to_numpy(dtype=np.float64),
                    "test_pred": pred_test["prediction"].astype(str).to_numpy(),
                }
                per_experiment[exp_id] = loaded["manifest"]
                regime_rows_all.extend(loaded.get("regime_rows") or [])
                results_rows.append(_collect_results_row(defn=defn, exp_def=exp_def, manifest=loaded["manifest"], val_bundle=loaded["val_bundle"], test_bundle=loaded["test_bundle"], status="completed"))

            _log2("All requested experiment artifacts validated and aligned")
            n_jobs = run_config.get("cpu_threads")
            if n_jobs is None:
                n_jobs = os.cpu_count() or 1
            n_jobs = int(n_jobs)
            total_comparisons = 0
            ids = [d.experiment_id for d in defs if d.experiment_id in stored_preds]
            targets = [tt for tt in ["D", "A"] if tt in stored_preds]
            for a in ids:
                for b in targets:
                    if a != b:
                        total_comparisons += 2  # val + test
            done_comparisons = {"n": 0}

            def _cmp_progress(a, b, split_name):
                done_comparisons["n"] += 1
                _log2(f"Comparison {done_comparisons['n']}/{total_comparisons}: {a} vs {b} ({split_name})")

            _log2(f"Running statistical comparisons with n_jobs={n_jobs} (bootstrap_iterations={int(run_config.get('bootstrap_iterations', bootstrap_iterations))})")
            comparison_rows = build_comparisons(
                stored_preds=stored_preds,
                y_val=ref_val_labels,
                y_test=ref_test_labels,
                defs=defs,
                bootstrap_iterations=int(run_config.get("bootstrap_iterations", bootstrap_iterations)),
                threshold=float(run_config.get("decision_threshold", config.model.decision_threshold)),
                n_jobs=n_jobs,
                progress_cb=_cmp_progress,
            )
            write_json_stable(output_dir / "statistical_comparisons.json", comparison_rows)
            pd.DataFrame(comparison_rows).to_csv(output_dir / "statistical_comparisons.csv", index=False)
            _log2(f"Statistical comparisons complete: {len(comparison_rows)} rows")

            results_df = pd.DataFrame(results_rows)
            order = {d.experiment_id: i for i, d in enumerate(default_experiment_defs())}
            if not results_df.empty:
                results_df["_order"] = results_df["experiment_id"].map(lambda x: order.get(x, 999))
                results_df = results_df.sort_values("_order").drop(columns=["_order"])
            results_df.to_csv(output_dir / "comparative_results.csv", index=False)
            val_cols = ["experiment_id","name","feature_count","families","validation_rows"] + [c for c in results_df.columns if c.startswith("val_")]
            test_cols = ["experiment_id","name","feature_count","families","test_rows"] + [c for c in results_df.columns if c.startswith("test_")]
            if not results_df.empty:
                results_df[[c for c in val_cols if c in results_df.columns]].to_csv(output_dir / "validation_results.csv", index=False)
                results_df[[c for c in test_cols if c in results_df.columns]].to_csv(output_dir / "test_results.csv", index=False)
            pd.DataFrame(regime_rows_all).to_csv(output_dir / "regime_analysis.csv", index=False)

            verification = _read_json(output_dir / "baseline_verification.json") if (output_dir / "baseline_verification.json").exists() else {"ok": None, "note": "baseline_verification.json missing"}
            if not quiet:
                console.print("[cyan][RUNNING][/cyan] Report generation")
            summary_md = render_summary_markdown(
                baseline=baseline, defs=defs, results_df=results_df, comparison_rows=comparison_rows,
                verification=verification, min_group_rows=int(run_config.get("min_group_rows", min_group_rows)), bootstrap_iterations=int(run_config.get("bootstrap_iterations", bootstrap_iterations)),
                run_config=run_config,
            )
            (output_dir / "reports" / "summary.md").write_text(summary_md, encoding="utf-8")
            (output_dir / "reports" / "detailed_report.md").write_text(
                render_detailed_markdown(baseline=baseline, results_df=results_df, comparison_rows=comparison_rows, regime_rows_all=regime_rows_all, run_config=run_config),
                encoding="utf-8",
            )
            (output_dir / "reports" / "comparison.html").write_text(
                render_comparison_html(results_df=results_df, comparison_rows=comparison_rows, run_config=run_config),
                encoding="utf-8",
            )
            metadata = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "recovered_from_saved_artifacts": True,
                "baseline_experiment_dir": str(baseline.experiment_dir),
                "baseline_config_hash": baseline.config_hash,
                "run_config": run_config,
                "verification": verification,
                "experiments": per_experiment,
                "comparisons": {"count": len(comparison_rows), "bootstrap_iterations": int(run_config.get("bootstrap_iterations", bootstrap_iterations))},
                "environment": {
                    "python": sys.version,
                    "platform": platform.platform(),
                    "packages": {p: _package_version(p) for p in ["numpy","pandas","pyarrow","scikit-learn","joblib","scipy"]},
                },
            }
            write_json_stable(output_dir / "metadata.json", metadata)
            _write_checksums(output_dir)
            (output_dir / "execution_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            elapsed = time.perf_counter() - started
            if not quiet:
                console.print("[green][✓][/green] Statistical comparisons")
                console.print("[green][✓][/green] Report generation")
                _print_dashboard(console, results_df, comparison_rows, output_dir, elapsed)
            return {"output_dir": str(output_dir), "elapsed_seconds": elapsed, "results": results_rows, "comparisons": comparison_rows, "verification_ok": verification.get("ok"), "reused_saved_artifacts": True, "models_retrained": 0}

    # progress
    overall_steps_total = 3 + len(defs) * 6 + 2  # validate/load/prepare + per-exp stages + compare/report
    # We'll use a simpler stage-based accounting.
    exp_stage_names = ["feature selection", "model training", "validation eval", "test eval", "regime analysis", "save artifacts"]
    total_tasks = 2 + len(defs) * len(exp_stage_names) + 2  # validate+prepare, then experiments, then compare+report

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
        disable=quiet,
    )

    results_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    regime_rows_all: list[dict[str, Any]] = []
    per_experiment: dict[str, Any] = {}
    mem = MemoryTracker()

    started = time.perf_counter()
    with progress:
        overall_task = progress.add_task("Overall ablation suite", total=total_tasks)

        # Stage: load + prepare
        progress.update(overall_task, description="Validating baseline + loading data")
        log("Loading baseline artifacts and validating schema")
        # load data
        prepared = prepare_data(baseline=baseline, source=source, atr=atr, pivot=pivot, limit_rows=limit_rows)
        mem.update()
        verification = prepared.verification
        write_json_stable(output_dir / "baseline_verification.json", verification)
        if not verification["ok"]:
            # limit_rows mode may mismatch; be explicit
            msg = "Baseline verification failed: " + "; ".join(verification["errors"])
            if limit_rows is None:
                raise ValueError(msg)
            else:
                log("WARNING (limit_rows mode): " + msg)
        log(f"Verification: {'OK' if verification['ok'] else 'MISMATCH (limit_rows mode)'}; rows={verification['checked']['rows']:,} train={verification['checked']['train']:,} val={verification['checked']['validation']:,} test={verification['checked']['test']:,}")
        progress.advance(overall_task, 1)  # validate
        progress.update(overall_task, description="Data prepared")
        progress.advance(overall_task, 1)  # prepare done

        # common refs
        X_train_all = prepared.train[prepared.feature_names_all]
        y_train = prepared.train["label"].astype(str)
        X_val_all = prepared.validation[prepared.feature_names_all]
        y_val = prepared.validation["label"].astype(str)
        X_test_all = prepared.test[prepared.feature_names_all]
        y_test = prepared.test["label"].astype(str)
        row_id_val = _common_row_ids(prepared.validation)
        row_id_test = _common_row_ids(prepared.test)
        # stable reference for pairing checks
        ref_test_ids = row_id_test.to_numpy()
        ref_val_ids = row_id_val.to_numpy()
        ref_test_labels = y_test.to_numpy()
        ref_val_labels = y_val.to_numpy()

        # Majority baseline (constant, from train) - compute once
        train_class_counts = {name: int((y_train == name).sum()) for name in LABELS}
        majority = MajorityBaseline(train_class_counts)
        majority_val_prob = np.full(len(y_val), majority.probabilities[BUY], dtype=np.float64)
        majority_test_prob = np.full(len(y_test), majority.probabilities[BUY], dtype=np.float64)
        majority_val_pred = np.full(len(y_val), majority.majority, dtype=object)
        majority_test_pred = np.full(len(y_test), majority.majority, dtype=object)

        # Store per-experiment predictions in memory for comparisons (only probs/preds + ids) — small.
        stored_preds: dict[str, dict[str, np.ndarray]] = {}

        for defn in defs:
            exp_id = defn.experiment_id
            exp_def = def_by_id[exp_id]
            expected_hash = exp_def["config_hash"]
            paths = _artifact_paths(output_dir, exp_id)

            # resume
            if resume and _experiment_complete(output_dir, exp_id, expected_hash):
                log(f"[{exp_id}] resume: found completed artifacts with matching hash, skipping")
                # load for summary/comparisons
                val_bundle = _read_json(paths["metrics_validation"])
                test_bundle = _read_json(paths["metrics_test"])
                pred_test = pd.read_parquet(paths["pred_test"])
                pred_val = pd.read_parquet(paths["pred_validation"])
                # verify alignment
                _assert_same_rows(f"{exp_id} test row_index", pd.Series(pred_test["row_index"]), row_id_test.reset_index(drop=True))
                _assert_same_rows(f"{exp_id} val row_index", pd.Series(pred_val["row_index"]), row_id_val.reset_index(drop=True))
                if not np.array_equal(pred_test["label"].astype(str).to_numpy(), ref_test_labels):
                    raise ValueError(f"{exp_id} test labels do not match baseline/reference labels")
                stored_preds[exp_id] = {
                    "val_prob": pred_val["buy_probability"].to_numpy(dtype=np.float64),
                    "val_pred": pred_val["prediction"].astype(str).to_numpy(),
                    "test_prob": pred_test["buy_probability"].to_numpy(dtype=np.float64),
                    "test_pred": pred_test["prediction"].astype(str).to_numpy(),
                }
                manifest = _read_json(paths["manifest"])
                per_experiment[exp_id] = manifest
                # collect regime rows if present
                regime_path = output_dir / "regime_analysis.csv"
                # rebuild result row from manifest/metrics
                vm = extract_primary_metrics(val_bundle)
                tm = extract_primary_metrics(test_bundle)
                results_rows.append({
                    "experiment_id": exp_id,
                    "name": defn.name,
                    "feature_count": int(exp_def["feature_count"]),
                    "families": "|".join(defn.families),
                    "train_rows": int(len(y_train)),
                    "validation_rows": int(len(y_val)),
                    "test_rows": int(len(y_test)),
                    "train_seconds": manifest.get("train_seconds"),
                    "predict_seconds": manifest.get("predict_seconds"),
                    "peak_memory_mb": manifest.get("peak_memory_mb"),
                    **{f"val_{k}": v for k, v in vm.items() if k != "confusion_matrix"},
                    **{f"test_{k}": v for k, v in tm.items() if k != "confusion_matrix"},
                    "status": "resumed",
                })
                # load regime rows from per-exp file if available
                per_reg = output_dir / "metrics" / f"{exp_id}_regime_analysis.json"
                if per_reg.exists():
                    regime_rows_all.extend(_read_json(per_reg))
                progress.advance(overall_task, len(exp_stage_names))
                continue

            log(f"[{exp_id}] starting: {defn.name}")
            exp_t0 = time.perf_counter()
            progress.update(overall_task, description=f"[{exp_id}] {defn.name} — feature selection")
            selected = resolve_experiment_features(defn, baseline.family_map, ordered_features=prepared.feature_names_all)
            # explicit selection before fit
            X_train = X_train_all[selected]
            X_val = X_val_all[selected]
            X_test = X_test_all[selected]
            # verify selection integrity
            assert list(X_train.columns) == selected
            assert list(X_val.columns) == selected
            assert list(X_test.columns) == selected
            # verify labels identical to reference
            assert np.array_equal(y_train.to_numpy(), prepared.train["label"].astype(str).to_numpy())
            assert np.array_equal(y_val.to_numpy(), ref_val_labels)
            assert np.array_equal(y_test.to_numpy(), ref_test_labels)
            mem.update()
            progress.advance(overall_task, 1)

            # train
            progress.update(overall_task, description=f"[{exp_id}] {defn.name} — training RF")
            # CPU thread control
            rf_params = config.model.random_forest
            if cpu_threads is not None:
                # override n_jobs only via a copied config-like object
                from dataclasses import replace as dc_replace
                rf_params = dc_replace(rf_params, n_jobs=int(cpu_threads))
            rf = build_random_forest_pipeline(rf_params, random_state=config.model.random_state)
            t_fit = time.perf_counter()
            fit_model(rf, X_train, y_train)
            train_seconds = time.perf_counter() - t_fit
            mem.update()
            progress.advance(overall_task, 1)

            # validation eval
            progress.update(overall_task, description=f"[{exp_id}] {defn.name} — validation eval")
            t_pred = time.perf_counter()
            rf_val_pred_df = predict_binary(rf, X_val, threshold=config.model.decision_threshold)
            val_bundle = evaluate_split_bundle(
                y=y_val, pred_df=rf_val_pred_df, atr=prepared.validation["meta_atr"],
                timestamps=prepared.validation["timestamp"], atr_cutoffs=prepared.atr_cutoffs,
                threshold=config.model.decision_threshold, bins=config.model.calibration_bins,
            )
            mem.update()
            progress.advance(overall_task, 1)

            # test eval
            progress.update(overall_task, description=f"[{exp_id}] {defn.name} — test eval")
            rf_test_pred_df = predict_binary(rf, X_test, threshold=config.model.decision_threshold)
            predict_seconds = time.perf_counter() - t_pred
            test_bundle = evaluate_split_bundle(
                y=y_test, pred_df=rf_test_pred_df, atr=prepared.test["meta_atr"],
                timestamps=prepared.test["timestamp"], atr_cutoffs=prepared.atr_cutoffs,
                threshold=config.model.decision_threshold, bins=config.model.calibration_bins,
            )
            # also majority on same split for reference (not saved as model)
            val_bundle["majority_baseline_reference"] = majority_metrics(y_val, train_class_counts, threshold=config.model.decision_threshold, bins=config.model.calibration_bins)
            test_bundle["majority_baseline_reference"] = majority_metrics(y_test, train_class_counts, threshold=config.model.decision_threshold, bins=config.model.calibration_bins)
            mem.update()
            progress.advance(overall_task, 1)

            # regime analysis
            progress.update(overall_task, description=f"[{exp_id}] {defn.name} — regime analysis")
            reg_rows = []
            reg_rows.extend(_regime_rows(
                y_true=y_val.to_numpy(), prob=rf_val_pred_df["buy_probability"].to_numpy(), pred=rf_val_pred_df["prediction"].to_numpy(),
                atr=prepared.validation["meta_atr"].to_numpy(), timestamps=prepared.validation["timestamp"].to_numpy(),
                atr_cutoffs=prepared.atr_cutoffs, min_rows=min_group_rows, experiment_id=exp_id, split_name="validation",
            ))
            reg_rows.extend(_regime_rows(
                y_true=y_test.to_numpy(), prob=rf_test_pred_df["buy_probability"].to_numpy(), pred=rf_test_pred_df["prediction"].to_numpy(),
                atr=prepared.test["meta_atr"].to_numpy(), timestamps=prepared.test["timestamp"].to_numpy(),
                atr_cutoffs=prepared.atr_cutoffs, min_rows=min_group_rows, experiment_id=exp_id, split_name="test",
            ))
            regime_rows_all.extend(reg_rows)
            write_json_stable(output_dir / "metrics" / f"{exp_id}_regime_analysis.json", reg_rows)
            mem.update()
            progress.advance(overall_task, 1)

            # save artifacts
            progress.update(overall_task, description=f"[{exp_id}] {defn.name} — saving artifacts")
            write_json_stable(paths["metrics_validation"], val_bundle)
            write_json_stable(paths["metrics_test"], test_bundle)
            val_pred_saved = _save_predictions(paths["pred_validation"], split_df=prepared.validation, pred_df=rf_val_pred_df, split_name="validation", experiment_id=exp_id, threshold=config.model.decision_threshold)
            test_pred_saved = _save_predictions(paths["pred_test"], split_df=prepared.test, pred_df=rf_test_pred_df, split_name="test", experiment_id=exp_id, threshold=config.model.decision_threshold)
            # alignment assertions
            _assert_same_rows(f"{exp_id} val", pd.Series(val_pred_saved["row_index"]), row_id_val.reset_index(drop=True))
            _assert_same_rows(f"{exp_id} test", pd.Series(test_pred_saved["row_index"]), row_id_test.reset_index(drop=True))

            importance = random_forest_importance(rf, selected)
            importance["experiment_id"] = exp_id
            importance["family"] = importance["feature"].map(lambda n: baseline.family_map[n]["family"])
            importance["family_label"] = importance["feature"].map(lambda n: baseline.family_map[n]["family_label"])
            importance.to_csv(paths["importance"], index=False)

            perm_df = pd.DataFrame(columns=["feature", "importance_mean", "importance_std", "experiment_id", "family", "family_label"])
            if permutation_importance:
                try:
                    perm_df = permutation_importance_report(
                        rf, X_val, y_val, selected,
                        sample_size=config.model.permutation_sample_size,
                        repeats=config.model.permutation_repeats,
                        random_state=config.model.random_state,
                    )
                    perm_df["experiment_id"] = exp_id
                    perm_df["family"] = perm_df["feature"].map(lambda n: baseline.family_map[n]["family"])
                    perm_df["family_label"] = perm_df["feature"].map(lambda n: baseline.family_map[n]["family_label"])
                    perm_df.to_csv(paths["permutation"], index=False)
                except Exception as e:
                    log(f"[{exp_id}] permutation importance failed: {e}")
                    perm_df = pd.DataFrame([{"feature": "__error__", "importance_mean": np.nan, "importance_std": np.nan, "error": str(e), "experiment_id": exp_id}])
                    perm_df.to_csv(paths["permutation"], index=False)

            meta = model_metadata(MODEL_RANDOM_FOREST, config.model, selected, extra={
                "experiment_id": exp_id,
                "experiment_name": defn.name,
                "families": list(defn.families),
                "definition_hash": expected_hash,
            })
            save_model(paths["model"], rf, selected, metadata=meta, threshold=config.model.decision_threshold)

            manifest = {
                "experiment_id": exp_id,
                "name": defn.name,
                "status": "completed",
                "definition_hash": expected_hash,
                "feature_count": len(selected),
                "families": list(defn.families),
                "features": selected,
                "train_rows": int(len(y_train)),
                "validation_rows": int(len(y_val)),
                "test_rows": int(len(y_test)),
                "train_seconds": round(train_seconds, 4),
                "predict_seconds": round(predict_seconds, 4),
                "total_seconds": round(time.perf_counter() - exp_t0, 4),
                "peak_memory_mb": _safe_float(mem.peak_mb),
                "verification": verification,
                "artifact_sha256": {},
            }
            # hashes
            for k, p in paths.items():
                if p.exists() and p.is_file():
                    manifest["artifact_sha256"][k] = _file_sha256(p)
            write_json_stable(paths["manifest"], manifest)
            # update hash for manifest itself not included; ok
            per_experiment[exp_id] = manifest

            stored_preds[exp_id] = {
                "val_prob": rf_val_pred_df["buy_probability"].to_numpy(dtype=np.float64),
                "val_pred": rf_val_pred_df["prediction"].astype(str).to_numpy(),
                "test_prob": rf_test_pred_df["buy_probability"].to_numpy(dtype=np.float64),
                "test_pred": rf_test_pred_df["prediction"].astype(str).to_numpy(),
            }

            vm = extract_primary_metrics(val_bundle)
            tm = extract_primary_metrics(test_bundle)
            results_rows.append({
                "experiment_id": exp_id,
                "name": defn.name,
                "feature_count": len(selected),
                "families": "|".join(defn.families),
                "train_rows": int(len(y_train)),
                "validation_rows": int(len(y_val)),
                "test_rows": int(len(y_test)),
                "train_seconds": round(train_seconds, 4),
                "predict_seconds": round(predict_seconds, 4),
                "peak_memory_mb": _safe_float(mem.peak_mb),
                **{f"val_{k}": v for k, v in vm.items() if k != "confusion_matrix"},
                **{f"test_{k}": v for k, v in tm.items() if k != "confusion_matrix"},
                "status": "completed",
            })

            # release big objects
            del rf, rf_val_pred_df, rf_test_pred_df, X_train, X_val, X_test, importance
            gc.collect()
            mem.update()
            progress.advance(overall_task, 1)
            log(f"[{exp_id}] done in {_format_seconds(time.perf_counter()-exp_t0)}")

        # comparisons
        progress.update(overall_task, description="Statistical comparisons")
        n_jobs_cmp = int(cpu_threads) if cpu_threads is not None else (os.cpu_count() or 1)
        ids_cmp = [d.experiment_id for d in defs if d.experiment_id in stored_preds]
        targets_cmp = [tt for tt in ["D", "A"] if tt in stored_preds]
        total_cmp = sum(2 for a in ids_cmp for b in targets_cmp if a != b)
        done_cmp = {"n": 0}
        def _cmp_progress2(a, b, split_name):
            done_cmp["n"] += 1
            log(f"Comparison {done_cmp['n']}/{total_cmp}: {a} vs {b} ({split_name})")
        log(f"Running statistical comparisons with n_jobs={n_jobs_cmp} (bootstrap_iterations={bootstrap_iterations})")
        comparison_rows = build_comparisons(
            stored_preds=stored_preds,
            y_val=ref_val_labels,
            y_test=ref_test_labels,
            defs=defs,
            bootstrap_iterations=bootstrap_iterations,
            threshold=config.model.decision_threshold,
            n_jobs=n_jobs_cmp,
            progress_cb=_cmp_progress2,
        )
        write_json_stable(output_dir / "statistical_comparisons.json", comparison_rows)
        pd.DataFrame(comparison_rows).to_csv(output_dir / "statistical_comparisons.csv", index=False)
        progress.advance(overall_task, 1)

        # reports
        progress.update(overall_task, description="Writing reports")
        results_df = pd.DataFrame(results_rows)
        # order by A-G
        order = {d.experiment_id: i for i, d in enumerate(default_experiment_defs())}
        if not results_df.empty:
            results_df["_order"] = results_df["experiment_id"].map(lambda x: order.get(x, 999))
            results_df = results_df.sort_values("_order").drop(columns=["_order"])
        results_df.to_csv(output_dir / "comparative_results.csv", index=False)
        # split val/test csvs
        val_cols = ["experiment_id","name","feature_count","families","validation_rows"] + [c for c in results_df.columns if c.startswith("val_")]
        test_cols = ["experiment_id","name","feature_count","families","test_rows"] + [c for c in results_df.columns if c.startswith("test_")]
        if not results_df.empty:
            results_df[[c for c in val_cols if c in results_df.columns]].to_csv(output_dir / "validation_results.csv", index=False)
            results_df[[c for c in test_cols if c in results_df.columns]].to_csv(output_dir / "test_results.csv", index=False)
        pd.DataFrame(regime_rows_all).to_csv(output_dir / "regime_analysis.csv", index=False)

        summary_md = render_summary_markdown(
            baseline=baseline, defs=defs, results_df=results_df, comparison_rows=comparison_rows,
            verification=verification, min_group_rows=min_group_rows, bootstrap_iterations=bootstrap_iterations,
            run_config=run_config,
        )
        (output_dir / "reports" / "summary.md").write_text(summary_md, encoding="utf-8")
        (output_dir / "reports" / "detailed_report.md").write_text(
            render_detailed_markdown(baseline=baseline, results_df=results_df, comparison_rows=comparison_rows, regime_rows_all=regime_rows_all, run_config=run_config),
            encoding="utf-8",
        )
        (output_dir / "reports" / "comparison.html").write_text(
            render_comparison_html(results_df=results_df, comparison_rows=comparison_rows, run_config=run_config),
            encoding="utf-8",
        )
        metadata = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "baseline_experiment_dir": str(baseline.experiment_dir),
            "baseline_config_hash": baseline.config_hash,
            "run_config": run_config,
            "verification": verification,
            "experiments": per_experiment,
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "packages": {p: _package_version(p) for p in ["numpy","pandas","pyarrow","scikit-learn","joblib","scipy"]},
            },
        }
        write_json_stable(output_dir / "metadata.json", metadata)
        _write_checksums(output_dir)
        # execution log
        (output_dir / "execution_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        progress.advance(overall_task, 1)

    elapsed = time.perf_counter() - started
    result = {
        "output_dir": str(output_dir),
        "elapsed_seconds": elapsed,
        "results": results_rows,
        "comparisons": comparison_rows,
        "verification_ok": verification["ok"],
    }

    # final dashboard
    if not quiet:
        _print_dashboard(console, results_df, comparison_rows, output_dir, elapsed)

    return result


def _format_seconds(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def build_comparisons(
    *,
    stored_preds: Mapping[str, Mapping[str, np.ndarray]],
    y_val: np.ndarray,
    y_test: np.ndarray,
    defs: Sequence[ExperimentDef],
    bootstrap_iterations: int,
    threshold: float,
    n_jobs: int = 1,
    progress_cb=None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ids = [d.experiment_id for d in defs if d.experiment_id in stored_preds]
    # Compare each experiment against D (full baseline) when present, and also against A as floor.
    targets = [t for t in ["D", "A"] if t in stored_preds]
    for a in ids:
        for b in targets:
            if a == b:
                continue
            for split_name, y, prob_key, pred_key in [
                ("validation", y_val, "val_prob", "val_pred"),
                ("test", y_test, "test_prob", "test_pred"),
            ]:
                pa = stored_preds[a]
                pb = stored_preds[b]
                rows.append({
                    "split": split_name,
                    **compare_predictions(
                        name_a=a,
                        name_b=b,
                        y_true=np.asarray(y, dtype=object).astype(str),
                        prob_a=np.asarray(pa[prob_key], dtype=np.float64),
                        pred_a=np.asarray(pa[pred_key], dtype=object).astype(str),
                        prob_b=np.asarray(pb[prob_key], dtype=np.float64),
                        pred_b=np.asarray(pb[pred_key], dtype=object).astype(str),
                        iterations=bootstrap_iterations,
                        seed=42 + (hash((a, b, split_name)) % 10000),
                        threshold=threshold,
                        n_jobs=n_jobs,
                    ),
                })
                if progress_cb is not None:
                    progress_cb(a, b, split_name)
    return rows


def render_summary_markdown(
    *,
    baseline: BaselineArtifacts,
    defs: Sequence[ExperimentDef],
    results_df: pd.DataFrame,
    comparison_rows: list[dict[str, Any]],
    verification: Mapping[str, Any],
    min_group_rows: int,
    bootstrap_iterations: int,
    run_config: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# BONZO Feature Ablation — Summary")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append("")
    lines.append("> Research experiment only. Better classification metrics do **not** establish trading profitability, expectancy, or live execution viability.")
    lines.append("")
    lines.append("## Controlled setup")
    lines.append("")
    lines.append(f"- Baseline experiment: `{baseline.experiment_dir}`")
    lines.append(f"- Baseline config hash: `{baseline.config_hash}`")
    lines.append(f"- Verification passed: `{verification.get('ok')}`")
    lines.append(f"- Bootstrap iterations: `{bootstrap_iterations}` (fixed seed policy per comparison)")
    lines.append(f"- Regime min rows: `{min_group_rows}`")
    lines.append("")
    if not verification.get("ok"):
        lines.append("### Verification issues")
        for err in verification.get("errors", []):
            lines.append(f"- {err}")
        lines.append("")
    lines.append("## Experiments")
    lines.append("")
    lines.append("| ID | Name | Features | Families |")
    lines.append("|---|---|---:|---|")
    for d in defs:
        lines.append(f"| {d.experiment_id} | {d.name} |  | {', '.join(FAMILY_LABELS[f] for f in d.families)} |")
    lines.append("")
    if results_df is not None and not results_df.empty:
        lines.append("## Comparative results (test)")
        lines.append("")
        cols = ["experiment_id","name","feature_count","test_accuracy","test_balanced_accuracy","test_macro_f1","test_roc_auc","test_pr_auc","test_log_loss","test_brier_score"]
        present = [c for c in cols if c in results_df.columns]
        lines.append("| " + " | ".join(present) + " |")
        lines.append("|" + "|".join(["---"] * len(present)) + "|")
        for _, row in results_df.iterrows():
            vals = []
            for c in present:
                v = row.get(c)
                if isinstance(v, float):
                    vals.append(_fmt_num(v))
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
        # delta vs D
        if (results_df["experiment_id"] == "D").any():
            drow = results_df[results_df["experiment_id"] == "D"].iloc[0]
            lines.append("## Delta vs D (Full Feature Set) — test")
            lines.append("")
            lines.append("| ID | Δ Accuracy | Δ Balanced Acc | Δ Macro F1 | Δ ROC-AUC | Δ PR-AUC | Δ LogLoss (lower better) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for _, row in results_df.iterrows():
                def delta(col):
                    a = row.get(f"test_{col}")
                    b = drow.get(f"test_{col}")
                    if a is None or b is None or (isinstance(a,float) and not math.isfinite(a)) or (isinstance(b,float) and not math.isfinite(b)):
                        return "n/a"
                    d = float(a) - float(b)
                    sign = "+" if d > 0 else ""
                    return f"{sign}{d:.4f}"
                lines.append(f"| {row['experiment_id']} | {delta('accuracy')} | {delta('balanced_accuracy')} | {delta('macro_f1')} | {delta('roc_auc')} | {delta('pr_auc')} | {delta('log_loss')} |")
            lines.append("")
    lines.append("## Statistical comparisons (paired, test split)")
    lines.append("")
    lines.append("Only paired comparisons against D (and A where available) are included. 'Significant' is not claimed from numeric deltas alone; see bootstrap CI and McNemar p-values.")
    lines.append("")
    test_comps = [c for c in comparison_rows if c.get("split") == "test"]
    if not test_comps:
        lines.append("No comparison rows generated.")
    else:
        lines.append("| A | B | n | Acc delta (A-B) | Acc CI low | Acc CI high | ROC-AUC delta | ROC-AUC CI low | ROC-AUC CI high | McNemar p (exact) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in test_comps:
            acc = c.get("accuracy_delta_bootstrap", {})
            auc = c.get("roc_auc_delta_bootstrap", {})
            mcn = c.get("mcnemar", {})
            p = mcn.get("p_value_exact", mcn.get("p_value"))
            lines.append("| {a} | {b} | {n} | {ad} | {al} | {ah} | {rd} | {rl} | {rh} | {p} |".format(
                a=c.get("a"), b=c.get("b"), n=c.get("n"),
                ad=_fmt_num(acc.get("mean_delta_a_minus_b")),
                al=_fmt_num(acc.get("ci_low")),
                ah=_fmt_num(acc.get("ci_high")),
                rd=_fmt_num(auc.get("mean_delta_a_minus_b")),
                rl=_fmt_num(auc.get("ci_low")),
                rh=_fmt_num(auc.get("ci_high")),
                p=_fmt_num(p),
            ))
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- All experiments use identical labels, chronological purged splits, model params, seed, and evaluation code.")
    lines.append("- Feature selection happens before model fitting; preprocessing is fit inside the train-only pipeline.")
    lines.append("- Permutation importance (if enabled) is computed on validation data only.")
    lines.append("- Native RF feature importance is not proof of causal predictive power.")
    lines.append("")
    return "\n".join(lines) + "\n"


def render_detailed_markdown(*, baseline: BaselineArtifacts, results_df: pd.DataFrame, comparison_rows: list[dict[str, Any]], regime_rows_all: list[dict[str, Any]], run_config: Mapping[str, Any]) -> str:
    lines = ["# BONZO Feature Ablation — Detailed Report", "", f"Generated: {datetime.now(timezone.utc).isoformat()}", ""]
    lines.append("## Run config")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(run_config, indent=2, default=_json_default))
    lines.append("```")
    lines.append("")
    lines.append("## Baseline verification")
    lines.append("")
    lines.append(f"- Baseline: `{baseline.experiment_dir}`")
    lines.append(f"- Config hash: `{baseline.config_hash}`")
    lines.append("")
    lines.append("## Per-experiment metrics")
    lines.append("")
    if results_df is not None and not results_df.empty:
        cols = list(results_df.columns)
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"]*len(cols)) + "|")
        for _, row in results_df.iterrows():
            lines.append("| " + " | ".join(_fmt_num(v) if isinstance(v,float) else str(v) for v in row.tolist()) + " |")
    else:
        lines.append("No results.")
    lines.append("")
    lines.append("## Statistical comparisons (all)")
    lines.append("")
    if comparison_rows:
        # flatten main fields
        flat = []
        for c in comparison_rows:
            acc = c.get("accuracy_delta_bootstrap", {})
            auc = c.get("roc_auc_delta_bootstrap", {})
            mcn = c.get("mcnemar", {})
            flat.append({
                "split": c.get("split"), "A": c.get("a"), "B": c.get("b"), "n": c.get("n"),
                "acc_delta": acc.get("mean_delta_a_minus_b"), "acc_ci_low": acc.get("ci_low"), "acc_ci_high": acc.get("ci_high"),
                "roc_auc_delta": auc.get("mean_delta_a_minus_b"), "roc_auc_ci_low": auc.get("ci_low"), "roc_auc_ci_high": auc.get("ci_high"),
                "mcnemar_p_exact": mcn.get("p_value_exact"), "discordant": mcn.get("discordant"),
            })
        df=pd.DataFrame(flat)
        cols=list(df.columns)
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(['---']*len(cols)) + "|")
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(_fmt_num(v) if isinstance(v,float) else str(v) for v in row.tolist()) + " |")
    else:
        lines.append("No comparisons.")
    lines.append("")
    lines.append("## Regime analysis (test split, grouped)")
    lines.append("")
    if regime_rows_all:
        rdf = pd.DataFrame(regime_rows_all)
        if "split" in rdf.columns:
            rdf = rdf[rdf["split"] == "test"]
        # keep compact
        keep = [c for c in ["experiment_id","group_kind","group","rows","sufficient","accuracy","balanced_accuracy","macro_f1","roc_auc","note"] if c in rdf.columns]
        df=rdf[keep]
        cols=list(df.columns)
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(['---']*len(cols)) + "|")
        for _, row in df.head(200).iterrows():
            lines.append("| " + " | ".join(_fmt_num(v) if isinstance(v,float) else str(v) for v in row.tolist()) + " |")
        if len(df) > 200:
            lines.append(f"\n_(truncated {len(df)-200} rows; see regime_analysis.csv)_")
    else:
        lines.append("No regime rows.")
    lines.append("")
    return "\n".join(lines) + "\n"


def render_comparison_html(*, results_df: pd.DataFrame, comparison_rows: list[dict[str, Any]], run_config: Mapping[str, Any]) -> str:
    # Simple standalone HTML (no external deps).
    def esc(s: Any) -> str:
        return str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
    title = "BONZO Feature Ablation Comparison"
    table_html = "<p>No results.</p>"
    if results_df is not None and not results_df.empty:
        cols = ["experiment_id","name","feature_count","test_accuracy","test_balanced_accuracy","test_macro_f1","test_roc_auc","test_pr_auc","test_log_loss","test_brier_score","train_seconds"]
        cols = [c for c in cols if c in results_df.columns]
        header = "".join(f"<th>{esc(c)}</th>" for c in cols)
        body_rows = []
        for _, row in results_df.iterrows():
            tds = []
            for c in cols:
                v = row.get(c)
                if isinstance(v, float):
                    tds.append(f"<td>{_fmt_num(v)}</td>")
                else:
                    tds.append(f"<td>{esc(v)}</td>")
            body_rows.append("<tr>" + "".join(tds) + "</tr>")
        table_html = f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"
    comp_html = "<p>No comparisons.</p>"
    if comparison_rows:
        flat = []
        for c in comparison_rows:
            if c.get("split") != "test":
                continue
            acc = c.get("accuracy_delta_bootstrap", {})
            auc = c.get("roc_auc_delta_bootstrap", {})
            mcn = c.get("mcnemar", {})
            flat.append({
                "A": c.get("a"), "B": c.get("b"), "n": c.get("n"),
                "acc_delta": _fmt_num(acc.get("mean_delta_a_minus_b")),
                "acc_ci": f"[{_fmt_num(acc.get('ci_low'))}, {_fmt_num(acc.get('ci_high'))}]",
                "roc_auc_delta": _fmt_num(auc.get("mean_delta_a_minus_b")),
                "roc_auc_ci": f"[{_fmt_num(auc.get('ci_low'))}, {_fmt_num(auc.get('ci_high'))}]",
                "mcnemar_p_exact": _fmt_num(mcn.get("p_value_exact")),
            })
        if flat:
            cols = list(flat[0].keys())
            header = "".join(f"<th>{esc(c)}</th>" for c in cols)
            body = "".join("<tr>"+"".join(f"<td>{esc(r.get(c))}</td>" for c in cols)+"</tr>" for r in flat)
            comp_html = f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"
    return f"""<!doctype html>
<html><head><meta charset='utf-8'><title>{esc(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:24px;line-height:1.4;color:#111;background:#fafafa}}
h1,h2{{margin:0.2em 0}} .note{{background:#fff3cd;border:1px solid #ffe69c;padding:12px;border-radius:8px}}
table{{border-collapse:collapse;width:100%;margin:12px 0;background:white}} th,td{{border:1px solid #ddd;padding:8px;font-size:13px}} th{{background:#f3f4f6;text-align:left}}
code{{background:#f3f4f6;padding:2px 4px;border-radius:4px}}
</style></head><body>
<h1>{esc(title)}</h1>
<p class='note'><strong>Research only.</strong> Classification metrics do not establish trading profitability, expectancy, or live viability. All experiments use identical labels/splits/params; only feature families differ.</p>
<h2>Test metrics</h2>
{table_html}
<h2>Paired statistical comparisons (test, vs D/A)</h2>
{comp_html}
<h2>Run config</h2>
<pre><code>{esc(json.dumps(run_config, indent=2, default=_json_default))}</code></pre>
</body></html>"""


def _print_dashboard(console, results_df: pd.DataFrame, comparison_rows: list[dict[str, Any]], output_dir: Path, elapsed: float) -> None:
    from rich.table import Table
    from rich.panel import Panel

    table = Table(title="BONZO Feature Ablation — Test Results (Random Forest)", show_lines=False)
    for col in ["Exp", "Name", "Features", "Accuracy", "Bal Acc", "Macro F1", "ROC-AUC", "PR-AUC", "ΔAcc vs D", "ΔAUC vs D"]:
        table.add_column(col, justify="right" if col not in ("Exp","Name") else "left")
    if results_df is None or results_df.empty:
        console.print(Panel("No results.", title="Ablation"))
        return
    drow = results_df[results_df["experiment_id"] == "D"].iloc[0] if (results_df["experiment_id"] == "D").any() else None
    # find best numeric (by test_roc_auc then test_accuracy) for highlighting only
    best_auc = results_df["test_roc_auc"].max() if "test_roc_auc" in results_df else None
    for _, row in results_df.iterrows():
        def fmt(v):
            return _fmt_num(v)
        delta_acc = delta_auc = "n/a"
        if drow is not None:
            for col, dest in [("test_accuracy","acc"),("test_roc_auc","auc")]:
                a=row.get(col); b=drow.get(col)
                if a is not None and b is not None:
                    try:
                        d=float(a)-float(b)
                        s=f"{'+' if d>0 else ''}{d:.4f}"
                        if dest=='acc': delta_acc=s
                        else: delta_auc=s
                    except Exception:
                        pass
        is_best = (best_auc is not None and row.get("test_roc_auc") == best_auc)
        style = "bold green" if is_best else None
        name = row.get("name")
        if is_best:
            name = f"{name}  [best ROC-AUC]"
        table.add_row(
            str(row.get("experiment_id")),
            str(name),
            str(row.get("feature_count")),
            fmt(row.get("test_accuracy")),
            fmt(row.get("test_balanced_accuracy")),
            fmt(row.get("test_macro_f1")),
            fmt(row.get("test_roc_auc")),
            fmt(row.get("test_pr_auc")),
            delta_acc,
            delta_auc,
            style=style,
        )
    console.print()
    console.print(table)
    console.print(f"[dim]Elapsed: {_format_seconds(elapsed)}  •  Output: {output_dir}[/dim]")
    console.print("[dim]Note: best numeric result is highlighted for convenience only — not a trading recommendation.[/dim]")
