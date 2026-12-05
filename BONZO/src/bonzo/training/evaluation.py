"""Binary evaluation, calibration diagnostics and stability reports.

Only BUY and SELL exist.  ``BUY`` is treated as the positive class for ROC-AUC,
PR-AUC and the Brier score.  Classification metrics are never interpreted as
evidence of profitability.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .features import BUY, LABELS, SELL


def _as_label_array(values) -> np.ndarray:
    array = np.asarray(values, dtype=object)
    invalid = set(pd.Series(array).dropna().astype(str).unique()) - set(LABELS)
    if invalid:
        raise ValueError(
            "evaluation target contains non-binary values: "
            + ", ".join(sorted(invalid))
        )
    return array.astype(str)


def calibration_table(
    y_true, buy_probability, *, bins: int = 10
) -> dict[str, Any]:
    y = _as_label_array(y_true)
    probability = np.asarray(buy_probability, dtype=np.float64)
    if len(y) != len(probability):
        raise ValueError("y_true and probabilities must have equal length")
    if bins < 2:
        raise ValueError("bins must be >= 2")
    positive = (y == BUY).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    inner = edges[1:-1]
    bin_index = np.clip(np.digitize(probability, inner), 0, bins - 1)
    rows: list[dict[str, Any]] = []
    ece = 0.0
    total = len(y)
    for index in range(bins):
        mask = bin_index == index
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin": index,
                    "lower": float(edges[index]),
                    "upper": float(edges[index + 1]),
                    "count": 0,
                    "mean_probability": None,
                    "observed_buy_rate": None,
                    "absolute_error": None,
                }
            )
            continue
        mean_probability = float(probability[mask].mean())
        observed = float(positive[mask].mean())
        error = abs(mean_probability - observed)
        ece += (count / total) * error
        rows.append(
            {
                "bin": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "mean_probability": mean_probability,
                "observed_buy_rate": observed,
                "absolute_error": float(error),
            }
        )
    return {
        "bins": rows,
        "expected_calibration_error": float(ece),
        "brier_score": float(np.mean((probability - positive) ** 2)),
        "mean_probability": float(probability.mean()),
        "observed_buy_rate": float(positive.mean()),
    }


def binary_metrics(
    y_true,
    buy_probability,
    *,
    threshold: float = 0.5,
    bins: int = 10,
) -> dict[str, Any]:
    """Compute a complete binary metric bundle for BUY/SELL predictions."""

    y = _as_label_array(y_true)
    probability = np.asarray(buy_probability, dtype=np.float64)
    if len(y) != len(probability):
        raise ValueError("y_true and probabilities must have equal length")
    if len(y) == 0:
        raise ValueError("cannot evaluate an empty target")
    if not np.all(np.isfinite(probability)):
        raise ValueError("probabilities contain non-finite values")
    if not (0 < float(threshold) < 1):
        raise ValueError("threshold must be in (0, 1)")

    prediction = np.where(probability >= float(threshold), BUY, SELL)
    labels = list(LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, prediction, labels=labels, zero_division=0
    )
    macro_f1 = float(
        f1_score(y, prediction, labels=labels, average="macro", zero_division=0)
    )
    matrix = confusion_matrix(y, prediction, labels=labels)
    positive = (y == BUY).astype(np.int64)
    predicted_positive = (prediction == BUY).astype(np.int64)
    both_classes = len(set(y.tolist())) == 2
    roc_auc = (
        float(roc_auc_score(positive, probability)) if both_classes else None
    )
    pr_auc = (
        float(average_precision_score(positive, probability))
        if both_classes
        else None
    )
    per_class = {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(labels)
    }
    clipped = np.clip(probability, 1e-15, 1.0 - 1e-15)
    log_loss_value = float(
        -np.mean(np.where(y == BUY, np.log(clipped), np.log1p(-clipped)))
    )
    return {
        "rows": int(len(y)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": macro_f1,
        "weighted_f1": float(
            f1_score(
                y,
                prediction,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "precision_macro": float(
            precision_recall_fscore_support(
                y, prediction, labels=labels, average="macro", zero_division=0
            )[0]
        ),
        "recall_macro": float(
            precision_recall_fscore_support(
                y, prediction, labels=labels, average="macro", zero_division=0
            )[1]
        ),
        "per_class": per_class,
        "buy": per_class[BUY],
        "sell": per_class[SELL],
        "confusion_matrix": {
            "labels": labels,
            "rows_true_cols_predicted": matrix.astype(int).tolist(),
        },
        "class_counts": {
            name: int((y == name).sum()) for name in labels
        },
        "class_fractions": {
            name: float((y == name).mean()) for name in labels
        },
        "predicted_counts": {
            name: int((prediction == name).sum()) for name in labels
        },
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "log_loss": log_loss_value,
        "brier_score": float(brier_score_loss(positive, probability)),
        "calibration": calibration_table(y, probability, bins=bins),
        "prediction_positive_rate": float(predicted_positive.mean()),
    }


def majority_metrics(
    y_true,
    train_class_counts: Mapping[str, int],
    *,
    threshold: float = 0.5,
    bins: int = 10,
) -> dict[str, Any]:
    """Constant prior predictor for comparison with learned models."""

    total = float(sum(train_class_counts.values()))
    if total <= 0:
        raise ValueError("train_class_counts must not be empty")
    buy_prior = float(train_class_counts.get(BUY, 0)) / total
    y = _as_label_array(y_true)
    return binary_metrics(
        y,
        np.full(len(y), buy_prior, dtype=np.float64),
        threshold=threshold,
        bins=bins,
    )


def metrics_by_group(
    y_true,
    buy_probability,
    groups,
    *,
    threshold: float = 0.5,
    bins: int = 10,
    min_rows: int = 1,
) -> dict[str, dict[str, Any]]:
    y = _as_label_array(y_true)
    probability = np.asarray(buy_probability, dtype=np.float64)
    group_array = np.asarray(groups, dtype=object)
    if not (len(y) == len(probability) == len(group_array)):
        raise ValueError("y, probabilities and groups must have equal length")
    out: dict[str, dict[str, Any]] = {}
    for name in pd.Series(group_array).dropna().unique():
        mask = group_array == name
        if int(mask.sum()) < int(min_rows):
            continue
        out[str(name)] = binary_metrics(
            y[mask], probability[mask], threshold=threshold, bins=bins
        )
    return out


def chronological_windows(
    y_true,
    buy_probability,
    *,
    windows: int = 5,
    threshold: float = 0.5,
    bins: int = 10,
) -> dict[str, Any]:
    y = _as_label_array(y_true)
    probability = np.asarray(buy_probability, dtype=np.float64)
    if windows < 2:
        raise ValueError("windows must be >= 2")
    positions = np.array_split(np.arange(len(y)), int(windows))
    rows: dict[str, Any] = {}
    for index, positions_i in enumerate(positions, start=1):
        if positions_i.size == 0:
            continue
        rows[f"window_{index}"] = binary_metrics(
            y[positions_i],
            probability[positions_i],
            threshold=threshold,
            bins=bins,
        )
    summary: dict[str, Any] = {}
    for metric in ("accuracy", "macro_f1", "roc_auc", "log_loss", "brier_score"):
        values = []
        for row in rows.values():
            v = row.get(metric)
            if v is None:
                continue
            try:
                fv = float(v)
            except Exception:
                continue
            if np.isfinite(fv):
                values.append(fv)
        summary[metric] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values)) if values else None,
            "min": float(np.min(values)) if values else None,
            "max": float(np.max(values)) if values else None,
            "windows": len(values),
        }
    return {"window_count": int(windows), "windows": rows, "summary": summary}


def volatility_thresholds(
    atr_train, quantiles: Sequence[float] = (1 / 3, 2 / 3)
) -> tuple[float, ...]:
    atr = np.asarray(atr_train, dtype=np.float64)
    atr = atr[np.isfinite(atr)]
    if atr.size == 0:
        raise ValueError("ATR training values are empty")
    return tuple(float(value) for value in np.quantile(atr, quantiles))


def volatility_regimes(atr, thresholds: Sequence[float]) -> np.ndarray:
    atr_array = np.asarray(atr, dtype=np.float64)
    names = np.full(atr_array.shape, "unknown", dtype=object)
    if len(thresholds) == 2:
        low, high = float(thresholds[0]), float(thresholds[1])
        names[np.isfinite(atr_array) & (atr_array <= low)] = "low_volatility"
        names[
            np.isfinite(atr_array) & (atr_array > low) & (atr_array <= high)
        ] = "medium_volatility"
        names[np.isfinite(atr_array) & (atr_array > high)] = "high_volatility"
    else:
        raise ValueError("exactly two volatility thresholds are required")
    names[~np.isfinite(atr_array)] = "unknown"
    return names


def session_labels(timestamps) -> np.ndarray:
    hours = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)).hour.to_numpy()
    out = np.full(hours.size, "off_hours", dtype=object)
    out[(hours >= 0) & (hours < 7)] = "asia"
    out[(hours >= 7) & (hours < 12)] = "london"
    out[(hours >= 12) & (hours < 16)] = "london_new_york_overlap"
    out[(hours >= 16) & (hours < 21)] = "new_york"
    return out


def evaluate_model(
    y_true,
    buy_probability,
    *,
    threshold: float = 0.5,
    bins: int = 10,
    atr=None,
    timestamps=None,
    volatility_cutoffs: Sequence[float] | None = None,
    window_count: int = 5,
) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "overall": binary_metrics(
            y_true, buy_probability, threshold=threshold, bins=bins
        )
    }
    if atr is not None and volatility_cutoffs is not None:
        regimes = volatility_regimes(atr, volatility_cutoffs)
        bundle["by_volatility_regime"] = metrics_by_group(
            y_true,
            buy_probability,
            regimes,
            threshold=threshold,
            bins=bins,
        )
    if timestamps is not None:
        bundle["by_session"] = metrics_by_group(
            y_true,
            buy_probability,
            session_labels(timestamps),
            threshold=threshold,
            bins=bins,
        )
    bundle["chronological_windows"] = chronological_windows(
        y_true,
        buy_probability,
        windows=window_count,
        threshold=threshold,
        bins=bins,
    )
    return bundle
