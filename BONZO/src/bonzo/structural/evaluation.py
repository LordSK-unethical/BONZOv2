"""Multiclass and event-level evaluation for structural-leg prediction.

Candle-level metrics treat every candle equally.  Event-level metrics group
candles by structural leg so that a long leg cannot inflate the score simply by
containing more candles.  The two views are always reported together.

No metric in this module is a profitability claim.  Accuracy, calibration and
event recognition describe classification behaviour only.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .config import STRUCTURAL_CLASSES


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_to_builtin(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _label_array(values) -> np.ndarray:
    array = np.asarray(values, dtype=object)
    labels = pd.Series(array).astype(str).to_numpy()
    invalid = set(labels) - set(STRUCTURAL_CLASSES)
    if invalid:
        raise ValueError(
            "evaluation target contains non-structural values: "
            + ", ".join(sorted(invalid))
        )
    return labels


def _proba_array(proba, classes: Sequence[str] = STRUCTURAL_CLASSES) -> np.ndarray:
    matrix = np.asarray(proba, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(classes):
        raise ValueError(
            f"probabilities must have shape (n, {len(classes)}); got {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("probabilities contain non-finite values")
    row_sums = matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError("probability rows do not sum to 1")
    return matrix


def _one_hot(y: np.ndarray, classes: Sequence[str]) -> np.ndarray:
    lookup = {name: index for index, name in enumerate(classes)}
    out = np.zeros((len(y), len(classes)), dtype=np.float64)
    for row, value in enumerate(y):
        out[row, lookup[value]] = 1.0
    return out


def calibration_tables(
    y: np.ndarray,
    proba: np.ndarray,
    classes: Sequence[str] = STRUCTURAL_CLASSES,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    """Top-1 and one-vs-rest reliability tables plus ECE/Brier diagnostics."""

    if bins < 2:
        raise ValueError("bins must be >= 2")
    confidence = proba.max(axis=1)
    prediction = np.asarray(classes, dtype=object)[proba.argmax(axis=1)]
    correct = (prediction == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    inner = edges[1:-1]

    def reliability(values: np.ndarray, outcomes: np.ndarray) -> dict[str, Any]:
        positions = np.clip(np.digitize(values, inner), 0, bins - 1)
        rows: list[dict[str, Any]] = []
        total = len(values)
        ece = 0.0
        for index in range(bins):
            mask = positions == index
            count = int(mask.sum())
            if count == 0:
                rows.append(
                    {
                        "bin": index,
                        "lower": float(edges[index]),
                        "upper": float(edges[index + 1]),
                        "count": 0,
                        "mean_probability": None,
                        "observed_frequency": None,
                        "absolute_error": None,
                    }
                )
                continue
            mean_probability = float(values[mask].mean())
            observed = float(outcomes[mask].mean())
            error = abs(mean_probability - observed)
            ece += (count / total) * error
            rows.append(
                {
                    "bin": index,
                    "lower": float(edges[index]),
                    "upper": float(edges[index + 1]),
                    "count": count,
                    "mean_probability": mean_probability,
                    "observed_frequency": observed,
                    "absolute_error": float(error),
                }
            )
        return {"bins": rows, "expected_calibration_error": float(ece)}

    one_hot = _one_hot(y, classes)
    per_class: dict[str, Any] = {}
    for index, name in enumerate(classes):
        values = proba[:, index]
        outcomes = one_hot[:, index]
        table = reliability(values, outcomes)
        table["brier_score"] = float(np.mean((values - outcomes) ** 2))
        table["mean_probability"] = float(values.mean())
        table["observed_frequency"] = float(outcomes.mean())
        per_class[name] = table

    top1 = reliability(confidence, correct)
    top1.update(
        {
            "mean_confidence": float(confidence.mean()),
            "median_confidence": float(np.median(confidence)),
            "accuracy": float(correct.mean()),
            "confidence_correct_mean": (
                float(confidence[correct == 1].mean())
                if (correct == 1).any()
                else None
            ),
            "confidence_incorrect_mean": (
                float(confidence[correct == 0].mean())
                if (correct == 0).any()
                else None
            ),
            "confidence_quantiles": {
                str(q): float(np.quantile(confidence, q))
                for q in (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
            },
        }
    )
    return {
        "bins": int(bins),
        "top1": top1,
        "per_class": per_class,
        "multiclass_brier": float(
            np.mean(np.sum((proba - one_hot) ** 2, axis=1))
        ),
    }


def multiclass_metrics(
    y_true,
    proba,
    *,
    classes: Sequence[str] = STRUCTURAL_CLASSES,
    bins: int = 10,
) -> dict[str, Any]:
    """Complete four-class metric bundle for one evaluation slice."""

    y = _label_array(y_true)
    matrix = _proba_array(proba, classes)
    if len(y) != len(matrix):
        raise ValueError("y_true and probabilities must have equal length")
    if len(y) == 0:
        raise ValueError("cannot evaluate an empty target")

    label_list = list(classes)
    prediction = np.asarray(label_list, dtype=object)[matrix.argmax(axis=1)]
    present = set(np.unique(y))
    missing = sorted(present - set(label_list))
    if missing:
        raise ValueError("target contains unknown classes: " + ", ".join(missing))

    precision, recall, f1, support = precision_recall_fscore_support(
        y, prediction, labels=label_list, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y, prediction, labels=label_list, average="macro", zero_division=0
    )
    matrix_confusion = confusion_matrix(y, prediction, labels=label_list)

    per_class: dict[str, Any] = {}
    for index, name in enumerate(label_list):
        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }

    one_hot = _one_hot(y, label_list)
    roc_auc_macro = None
    roc_auc_per_class: dict[str, float | None] = {}
    pr_auc_per_class: dict[str, float | None] = {}
    if all((one_hot[:, index].sum() > 0 and one_hot[:, index].sum() < len(y)) for index in range(len(label_list))):
        roc_auc_macro = float(
            roc_auc_score(
                one_hot, matrix, average="macro", multi_class="ovr"
            )
        )
    for index, name in enumerate(label_list):
        positives = one_hot[:, index]
        if positives.sum() > 0 and positives.sum() < len(positives):
            roc_auc_per_class[name] = float(
                roc_auc_score(positives, matrix[:, index])
            )
            pr_auc_per_class[name] = float(
                average_precision_score(positives, matrix[:, index])
            )
        else:
            roc_auc_per_class[name] = None
            pr_auc_per_class[name] = None
    pr_auc_macro = (
        float(np.mean([value for value in pr_auc_per_class.values() if value is not None]))
        if any(value is not None for value in pr_auc_per_class.values())
        else None
    )

    calibration = calibration_tables(y, matrix, label_list, bins=bins)
    confidence = matrix.max(axis=1)
    correct = (prediction == y).astype(np.float64)
    log_loss_value = float(
        log_loss(
            np.array([label_list.index(value) for value in y], dtype=np.int64),
            matrix,
            labels=list(range(len(label_list))),
        )
    )

    return _to_builtin(
        {
            "rows": int(len(y)),
            "classes": label_list,
            "accuracy": float(accuracy_score(y, prediction)),
            "balanced_accuracy": float(
                balanced_accuracy_score(y, prediction)
            ),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(
                f1_score(y, prediction, labels=label_list, average="weighted", zero_division=0)
            ),
            "per_class": per_class,
            "support": {name: int(support[index]) for index, name in enumerate(label_list)},
            "class_counts": {
                name: int((y == name).sum()) for name in label_list
            },
            "class_fractions": {
                name: float((y == name).mean()) for name in label_list
            },
            "predicted_counts": {
                name: int((prediction == name).sum()) for name in label_list
            },
            "predicted_fractions": {
                name: float((prediction == name).mean()) for name in label_list
            },
            "confusion_matrix": {
                "labels": label_list,
                "rows_true_cols_predicted": matrix_confusion.astype(int).tolist(),
            },
            "roc_auc_ovr_macro": roc_auc_macro,
            "roc_auc_ovr_per_class": roc_auc_per_class,
            "pr_auc_ovr_macro": pr_auc_macro,
            "pr_auc_ovr_per_class": pr_auc_per_class,
            "log_loss": log_loss_value,
            "multiclass_brier": calibration["multiclass_brier"],
            "mean_confidence": float(confidence.mean()),
            "median_confidence": float(np.median(confidence)),
            "confidence_correct_mean": (
                float(confidence[correct == 1].mean()) if (correct == 1).any() else None
            ),
            "confidence_incorrect_mean": (
                float(confidence[correct == 0].mean()) if (correct == 0).any() else None
            ),
            "calibration": calibration,
        }
    )


def _summarise_leg_table(legs: pd.DataFrame) -> dict[str, Any]:
    if legs.empty:
        return {
            "legs": 0,
            "candles": 0,
            "leg_accuracy_mean": None,
            "leg_accuracy_median": None,
            "fraction_legs_all_correct": None,
            "fraction_legs_majority_correct": None,
            "fraction_legs_recognized": None,
            "recognition_delay_bars": {},
        }
    recognized = legs["first_correct_offset"].notna()
    delay = legs.loc[recognized, "first_correct_offset"]
    return _to_builtin(
        {
            "legs": int(len(legs)),
            "candles": int(legs["n_candles"].sum()),
            "leg_accuracy_mean": float(legs["accuracy"].mean()),
            "leg_accuracy_median": float(legs["accuracy"].median()),
            "leg_accuracy_std": float(legs["accuracy"].std(ddof=0)),
            "leg_accuracy_p25": float(legs["accuracy"].quantile(0.25)),
            "leg_accuracy_p75": float(legs["accuracy"].quantile(0.75)),
            "fraction_legs_all_correct": float((legs["accuracy"] == 1.0).mean()),
            "fraction_legs_majority_correct": float(legs["majority_correct"].mean()),
            "fraction_legs_recognized": float(recognized.mean()),
            "recognition_delay_bars": {
                "recognized_legs": int(recognized.sum()),
                "mean": float(delay.mean()) if len(delay) else None,
                "median": float(delay.median()) if len(delay) else None,
                "p90": float(delay.quantile(0.90)) if len(delay) else None,
                "max": float(delay.max()) if len(delay) else None,
                "fraction_within_1": float((delay <= 1).mean()) if len(delay) else None,
                "fraction_within_3": float((delay <= 3).mean()) if len(delay) else None,
                "fraction_within_5": float((delay <= 5).mean()) if len(delay) else None,
                "fraction_within_10": float((delay <= 10).mean()) if len(delay) else None,
            },
            "prediction_switches_mean": float(legs["prediction_switches"].mean()),
            "prediction_switches_median": float(legs["prediction_switches"].median()),
            "fraction_legs_with_switch": float((legs["prediction_switches"] > 0).mean()),
            "mean_confidence": float(legs["mean_confidence"].mean()),
        }
    )


def event_level_report(
    y_true,
    proba,
    leg_id,
    leg_outcome,
    leg_origin_class,
    *,
    classes: Sequence[str] = STRUCTURAL_CLASSES,
) -> dict[str, Any]:
    """Aggregate candle predictions into structural-leg events."""

    y = _label_array(y_true)
    matrix = _proba_array(proba, classes)
    leg = np.asarray(leg_id, dtype=np.int64)
    outcome = np.asarray(leg_outcome, dtype=object).astype(str)
    origin = np.asarray(leg_origin_class, dtype=object).astype(str)
    if not (len(y) == len(matrix) == len(leg) == len(outcome) == len(origin)):
        raise ValueError("event inputs must have equal length")
    prediction = np.asarray(classes, dtype=object)[matrix.argmax(axis=1)]
    confidence = matrix.max(axis=1)
    frame = pd.DataFrame(
        {
            "leg_id": leg,
            "y_true": y,
            "prediction": prediction,
            "confidence": confidence,
            "outcome": outcome,
            "origin_class": origin,
        }
    )
    frame = frame.loc[frame["leg_id"] >= 0]
    if frame.empty:
        return {
            "summary": _summarise_leg_table(pd.DataFrame()),
            "by_outcome": {},
            "by_label": {},
            "by_origin_class": {},
            "label_consistency_violations": 0,
            "leg_table": [],
        }

    records: list[dict[str, Any]] = []
    consistency_violations = 0
    for identifier, group in frame.groupby("leg_id", sort=True):
        truths = group["y_true"].unique()
        if len(truths) != 1:
            consistency_violations += 1
        correct = (group["prediction"].to_numpy() == group["y_true"].to_numpy())
        offsets = np.flatnonzero(correct)
        first = int(offsets[0]) if offsets.size else np.nan
        predictions = group["prediction"].to_numpy()
        switches = int(np.count_nonzero(predictions[1:] != predictions[:-1])) if len(predictions) > 1 else 0
        values, counts = np.unique(predictions, return_counts=True)
        majority = str(values[int(np.argmax(counts))])
        records.append(
            {
                "leg_id": int(identifier),
                "label": str(truths[0]),
                "outcome": str(group["outcome"].iloc[0]),
                "origin_class": str(group["origin_class"].iloc[0]),
                "n_candles": int(len(group)),
                "correct_candles": int(correct.sum()),
                "accuracy": float(correct.mean()),
                "majority_prediction": majority,
                "majority_correct": bool(majority == str(truths[0])),
                "first_correct_offset": first,
                "prediction_switches": switches,
                "mean_confidence": float(group["confidence"].mean()),
            }
        )

    legs = pd.DataFrame.from_records(records)
    summary = _summarise_leg_table(legs)
    resolved = legs["outcome"].isin(["COMPLETED", "INVALIDATED"])
    summary["completion_rate_resolved"] = (
        float((legs["outcome"] == "COMPLETED").sum() / resolved.sum())
        if resolved.any()
        else None
    )
    summary["outcome_counts"] = {
        str(name): int(count)
        for name, count in legs["outcome"].value_counts().items()
    }

    def group_report(column: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, group in legs.groupby(column, sort=True):
            out[str(name)] = {
                "legs": int(len(group)),
                "candles": int(group["n_candles"].sum()),
                "candle_accuracy": float(
                    group["correct_candles"].sum() / group["n_candles"].sum()
                ),
                "leg_accuracy_mean": float(group["accuracy"].mean()),
                "leg_accuracy_median": float(group["accuracy"].median()),
                "fraction_legs_all_correct": float((group["accuracy"] == 1.0).mean()),
                "fraction_legs_majority_correct": float(
                    group["majority_correct"].mean()
                ),
                "fraction_legs_recognized": float(
                    group["first_correct_offset"].notna().mean()
                ),
                "mean_confidence": float(group["mean_confidence"].mean()),
            }
        return out

    return _to_builtin(
        {
            "summary": summary,
            "by_outcome": group_report("outcome"),
            "by_label": group_report("label"),
            "by_origin_class": group_report("origin_class"),
            "label_consistency_violations": int(consistency_violations),
            "leg_table": legs.to_dict(orient="records"),
        }
    )


def _safe_metrics(
    y: np.ndarray,
    proba: np.ndarray,
    *,
    classes: Sequence[str],
    bins: int,
    min_rows: int,
) -> dict[str, Any] | None:
    if len(y) < min_rows:
        return None
    if len(set(y)) < 2:
        return None
    return multiclass_metrics(y, proba, classes=classes, bins=bins)


def temporal_report(
    y_true,
    proba,
    timestamps,
    leg_id,
    leg_outcome,
    leg_origin_class,
    *,
    classes: Sequence[str] = STRUCTURAL_CLASSES,
    bins: int = 10,
    atr=None,
    volatility_cutoffs: Sequence[float] | None = None,
    window_days: Sequence[int] = (30, 60, 90),
    min_window_rows: int = 1000,
) -> dict[str, Any]:
    """Calendar-year, rolling-window, volatility and session diagnostics."""

    y = _label_array(y_true)
    matrix = _proba_array(proba, classes)
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    if not (len(y) == len(matrix) == len(ts)):
        raise ValueError("temporal inputs must have equal length")
    prediction = np.asarray(classes, dtype=object)[matrix.argmax(axis=1)]
    confidence = matrix.max(axis=1)
    work = pd.DataFrame(
        {
            "timestamp": ts,
            "year": ts.year,
            "y_true": y,
            "prediction": prediction,
            "confidence": confidence,
            "correct": (prediction == y).astype(np.int8),
            "leg_id": np.asarray(leg_id, dtype=np.int64),
            "outcome": np.asarray(leg_outcome, dtype=object).astype(str),
            "origin": np.asarray(leg_origin_class, dtype=object).astype(str),
        }
    )
    proba_frame = pd.DataFrame(matrix, columns=list(classes))

    def slice_report(mask: np.ndarray, *, with_events: bool = True) -> dict[str, Any] | None:
        if int(mask.sum()) < min_window_rows:
            return None
        if len(set(y[mask])) < 2:
            return None
        metrics = multiclass_metrics(y[mask], matrix[mask], classes=classes, bins=bins)
        events = (
            event_level_report(
                y[mask],
                matrix[mask],
                np.asarray(leg_id)[mask],
                np.asarray(leg_outcome)[mask],
                np.asarray(leg_origin_class)[mask],
                classes=classes,
            )
            if with_events
            else None
        )
        return {
            "rows": int(mask.sum()),
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "log_loss": metrics["log_loss"],
            "multiclass_brier": metrics["multiclass_brier"],
            "mean_confidence": metrics["mean_confidence"],
            "events": events["summary"] if events else None,
        }

    by_year: dict[str, Any] = {}
    for year, group in work.groupby("year", sort=True):
        mask = (work["year"] == year).to_numpy()
        report = slice_report(mask)
        if report is not None:
            report["year"] = int(year)
            by_year[str(int(year))] = report

    by_volatility: dict[str, Any] = {}
    if atr is not None and volatility_cutoffs is not None:
        from bonzo.training.evaluation import volatility_regimes

        regimes = volatility_regimes(atr, volatility_cutoffs)
        for name in pd.Series(regimes).dropna().unique():
            mask = np.asarray(regimes) == name
            report = slice_report(mask)
            if report is not None:
                by_volatility[str(name)] = report

    by_session: dict[str, Any] = {}
    from bonzo.training.evaluation import session_labels

    sessions = session_labels(ts)
    for name in pd.Series(sessions).dropna().unique():
        mask = np.asarray(sessions) == name
        report = slice_report(mask)
        if report is not None:
            by_session[str(name)] = report

    rolling: dict[str, Any] = {}
    t0 = ts.min()
    total_days = int((ts.max() - t0).total_seconds() // 86_400) + 1
    for days in window_days:
        days = int(days)
        step = max(1, days // 3)
        windows: list[dict[str, Any]] = []
        for start_day in range(0, max(1, total_days), step):
            start = t0 + pd.Timedelta(days=start_day)
            end = start + pd.Timedelta(days=days)
            mask = np.asarray((ts >= start) & (ts < end))
            report = slice_report(mask, with_events=False)
            if report is None:
                continue
            report["start"] = start.isoformat()
            report["end"] = end.isoformat()
            windows.append(report)
        summary: dict[str, Any] = {}
        for metric in (
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "log_loss",
            "multiclass_brier",
            "mean_confidence",
        ):
            values = [
                float(window[metric])
                for window in windows
                if window.get(metric) is not None
            ]
            if values:
                summary[metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "windows": len(values),
                }
        drift = None
        if len(windows) >= 2:
            drift = {
                "first_window": windows[0]["start"],
                "last_window": windows[-1]["start"],
                "accuracy_change": float(
                    windows[-1]["accuracy"] - windows[0]["accuracy"]
                ),
                "macro_f1_change": float(
                    windows[-1]["macro_f1"] - windows[0]["macro_f1"]
                ),
                "mean_confidence_change": float(
                    windows[-1]["mean_confidence"] - windows[0]["mean_confidence"]
                ),
            }
        rolling[f"{days}_days"] = {
            "window_days": days,
            "step_days": step,
            "windows": windows,
            "summary": summary,
            "drift": drift,
        }

    return _to_builtin(
        {
            "by_year": by_year,
            "by_volatility_regime": by_volatility,
            "by_session": by_session,
            "rolling": rolling,
        }
    )


def smoothed_rule_probabilities(
    prediction,
    classes: Sequence[str] = STRUCTURAL_CLASSES,
    *,
    epsilon: float = 1e-3,
) -> np.ndarray:
    """Convert a deterministic rule prediction into a proper probability row."""

    if not (0 < epsilon < 1):
        raise ValueError("epsilon must be in (0, 1)")
    labels = np.asarray(prediction, dtype=object).astype(str)
    lookup = {name: index for index, name in enumerate(classes)}
    unknown = set(labels) - set(lookup)
    if unknown:
        raise ValueError("rule prediction contains unknown classes")
    matrix = np.full((len(labels), len(classes)), epsilon / (len(classes) - 1))
    for row, value in enumerate(labels):
        matrix[row, lookup[value]] = 1.0 - epsilon
    return matrix


def prior_probabilities(
    rows: int, train_counts: Mapping[str, int], classes: Sequence[str] = STRUCTURAL_CLASSES
) -> np.ndarray:
    total = float(sum(train_counts.get(name, 0) for name in classes))
    if total <= 0:
        raise ValueError("train class counts are empty")
    vector = np.array(
        [float(train_counts.get(name, 0)) / total for name in classes],
        dtype=np.float64,
    )
    return np.tile(vector, (int(rows), 1))


def mcnemar_exact(rf_correct, baseline_correct) -> dict[str, Any]:
    """Exact two-sided McNemar test for paired correctness vectors."""

    rf = np.asarray(rf_correct, dtype=bool)
    base = np.asarray(baseline_correct, dtype=bool)
    if len(rf) != len(base):
        raise ValueError("paired correctness vectors must have equal length")
    rf_only = int(np.count_nonzero(rf & ~base))
    base_only = int(np.count_nonzero(~rf & base))
    discordant = rf_only + base_only
    p_value = (
        float(binomtest(rf_only, discordant, 0.5, alternative="two-sided").pvalue)
        if discordant
        else 1.0
    )
    return {
        "rf_correct_baseline_wrong": rf_only,
        "rf_wrong_baseline_correct": base_only,
        "discordant": discordant,
        "p_value": p_value,
        "method": "exact two-sided binomial McNemar",
    }


def baseline_report(
    y_true,
    rf_proba,
    baseline_prediction,
    *,
    baseline_available,
    train_class_counts: Mapping[str, int],
    classes: Sequence[str] = STRUCTURAL_CLASSES,
    bins: int = 10,
) -> dict[str, Any]:
    """Compare the Random Forest against the causal rule baseline."""

    y = _label_array(y_true)
    matrix = _proba_array(rf_proba, classes)
    rule = np.asarray(baseline_prediction, dtype=object).astype(str)
    available = np.asarray(baseline_available, dtype=bool)
    if not (len(y) == len(matrix) == len(rule) == len(available)):
        raise ValueError("baseline inputs must have equal length")

    rf_prediction = np.asarray(classes, dtype=object)[matrix.argmax(axis=1)]
    prior_metrics = multiclass_metrics(
        y, prior_probabilities(len(y), train_class_counts, classes), classes=classes, bins=bins
    )
    result: dict[str, Any] = {
        "rows": int(len(y)),
        "rule_available_rows": int(available.sum()),
        "rule_coverage": float(available.mean()),
        "prior_metrics_full": prior_metrics,
    }
    if available.any():
        # The deterministic rule abstains where no confirmed pivot class exists,
        # so its metrics are only meaningful on the rows it actually forecasts.
        rule_proba_available = smoothed_rule_probabilities(rule[available], classes)
        result["rule_metrics_available"] = multiclass_metrics(
            y[available], rule_proba_available, classes=classes, bins=bins
        )
        rf_common = multiclass_metrics(y[available], matrix[available], classes=classes, bins=bins)
        rule_common = multiclass_metrics(
            y[available], rule_proba_available, classes=classes, bins=bins
        )
        result["common_support"] = {
            "rows": int(available.sum()),
            "random_forest": rf_common,
            "rule_baseline": rule_common,
            "accuracy_difference_rf_minus_rule": float(
                rf_common["accuracy"] - rule_common["accuracy"]
            ),
            "balanced_accuracy_difference_rf_minus_rule": float(
                rf_common["balanced_accuracy"] - rule_common["balanced_accuracy"]
            ),
            "macro_f1_difference_rf_minus_rule": float(
                rf_common["macro_f1"] - rule_common["macro_f1"]
            ),
            "log_loss_difference_rf_minus_rule": float(
                rf_common["log_loss"] - rule_common["log_loss"]
            ),
            "mcnemar": mcnemar_exact(
                rf_prediction[available] == y[available],
                rule[available] == y[available],
            ),
        }
    return _to_builtin(result)
