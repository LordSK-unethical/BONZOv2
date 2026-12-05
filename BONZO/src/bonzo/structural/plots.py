"""Static matplotlib visualisations for the structural-leg experiment.

Every figure distinguishes three information states:

* **candle-time** - OHLC and the state known at that candle;
* **confirmation-time** - a pivot becomes usable only at its confirmation bar;
* **retrospective truth** - the eventual leg destination, shown as an annotation
  after the fact, never as a model input.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .config import STRUCTURAL_CLASSES  # noqa: E402

CLASS_COLORS = {
    "HL_TO_HH": "#1b9e77",
    "HH_TO_HL": "#d95f02",
    "LH_TO_LL": "#7570b3",
    "LL_TO_LH": "#e7298a",
}

CLASS_MARKERS = {
    "HH": "^",
    "HL": "v",
    "LH": "v",
    "LL": "^",
}


def _prepare(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _candles(ax, frame: pd.DataFrame) -> None:
    x = np.arange(len(frame), dtype=np.float64)
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    open_ = frame["open"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)
    width = 0.6
    up = close >= open_
    ax.vlines(x, low, high, color="#555555", linewidth=0.5, zorder=1)
    ax.bar(
        x[up], (close - open_)[up], bottom=open_[up], width=width,
        color="#2ca02c", edgecolor="#2ca02c", zorder=2,
    )
    ax.bar(
        x[~up], (close - open_)[~up], bottom=open_[~up], width=width,
        color="#d62728", edgecolor="#d62728", zorder=2,
    )
    ax.set_xlim(-1, len(frame))
    ax.grid(alpha=0.2, linewidth=0.4)


def structural_leg_examples(
    frame: pd.DataFrame,
    labels: pd.DataFrame,
    raw_pivots: pd.DataFrame,
    output_dir: str | Path,
    *,
    windows: Sequence[tuple[int, int]] | None = None,
    count: int = 4,
) -> list[str]:
    """Plot OHLC, confirmed pivots, active leg and retrospective destination."""

    output_dir = Path(output_dir)
    n = len(frame)
    if windows is None:
        # Deterministic, spread-out windows.
        step = max(1, n // (count + 1))
        windows = [
            (min(n - 400, max(0, step * (index + 1) - 200)), min(n, max(0, step * (index + 1) - 200) + 400))
            for index in range(count)
        ]
    written: list[str] = []
    for index, (start, stop) in enumerate(windows):
        start = max(0, int(start))
        stop = min(n, int(stop))
        if stop - start < 20:
            continue
        view = frame.iloc[start:stop].reset_index(drop=True)
        view_labels = labels.iloc[start:stop].reset_index(drop=True)
        view_ts = pd.to_datetime(view["timestamp"], utc=True)
        pivots = raw_pivots.loc[
            (raw_pivots["pivot_index"] >= start)
            & (raw_pivots["pivot_index"] < stop)
            & (~raw_pivots["dual_pivot"].astype(bool))
        ]
        fig, ax = plt.subplots(figsize=(15, 7))
        _candles(ax, view)
        for row in pivots.itertuples(index=False):
            x = int(row.pivot_index) - start
            colour = "#111111" if str(row.pivot_type) == "HIGH" else "#444444"
            ax.scatter(
                x, float(row.pivot_price), marker="^" if str(row.pivot_type) == "HIGH" else "v",
                s=46, color=colour, zorder=5,
            )
            confirm_x = int(row.confirm_index) - start
            if 0 <= confirm_x < len(view):
                ax.axvline(confirm_x, color=colour, alpha=0.12, linewidth=0.6, zorder=0)
                ax.scatter(
                    confirm_x, float(row.pivot_price), marker="x", s=28,
                    color="#9467bd", zorder=6,
                )
        if "label" in view_labels.columns:
            for name in STRUCTURAL_CLASSES:
                mask = view_labels["label"].to_numpy() == name
                if mask.any():
                    ax.scatter(
                        np.flatnonzero(mask),
                        view["low"].to_numpy()[mask] - 0.25,
                        s=6, color=CLASS_COLORS[name], alpha=0.35, zorder=3,
                    )
            for leg_id, group in view_labels.loc[view_labels["leg_id"] >= 0].groupby("leg_id", sort=True):
                first = group.index[0]
                last = group.index[-1]
                label = str(group["label"].iloc[0])
                if label not in CLASS_COLORS:
                    continue
                ax.axvspan(first, last + 0.5, color=CLASS_COLORS[label], alpha=0.07, zorder=0)
                if last - first >= 3:
                    ax.text(
                        (first + last) / 2,
                        float(view["high"].max()),
                        label,
                        ha="center", va="top", fontsize=7,
                        color=CLASS_COLORS[label],
                    )
                actual = str(group["leg_actual_destination"].iloc[0])
                outcome = str(group["leg_outcome"].iloc[0])
                if last + 1 < len(view) and actual:
                    ax.annotate(
                        f"eventual {actual} ({outcome})",
                        xy=(last, float(view["close"].iloc[last])),
                        xytext=(last + 1, float(view["high"].max())),
                        fontsize=7, color="#333333",
                        arrowprops={"arrowstyle": "->", "lw": 0.6, "color": "#333333"},
                    )
        title = (
            f"Structural-leg examples {index + 1}: "
            f"{view_ts.iloc[0]} -> {view_ts.iloc[-1]} (retrospective labels shaded)"
        )
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("XAUUSD")
        ax.set_xlabel("M5 candles from window start")
        legend = [
            Patch(color=CLASS_COLORS[name], alpha=0.25, label=name) for name in STRUCTURAL_CLASSES
        ]
        legend += [
            plt.Line2D([], [], marker="x", color="#9467bd", linestyle="None", label="pivot confirmation bar"),
            plt.Line2D([], [], marker="^", color="#111111", linestyle="None", label="confirmed high"),
            plt.Line2D([], [], marker="v", color="#444444", linestyle="None", label="confirmed low"),
        ]
        ax.legend(handles=legend, loc="upper left", fontsize=7, ncol=2)
        fig.tight_layout()
        target = _prepare(output_dir / f"structural_leg_example_{index + 1}.png")
        fig.savefig(target, dpi=140)
        plt.close(fig)
        written.append(str(target))
    return written


def confusion_matrix_figure(
    matrix: Sequence[Sequence[int]],
    classes: Sequence[str],
    path: str | Path,
    *,
    normalise: bool = True,
    title: str = "Confusion matrix",
) -> str:
    values = np.asarray(matrix, dtype=np.float64)
    if normalise:
        row_sums = values.sum(axis=1, keepdims=True)
        values = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    image = ax.imshow(values, cmap="Blues", vmin=0.0, vmax=max(1.0, float(values.max())))
    ax.set_xticks(range(len(classes)), labels=classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), labels=classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            text = f"{value:.2%}" if normalise else f"{int(value):,}"
            ax.text(column, row, text, ha="center", va="center",
                    color="white" if value > 0.55 * values.max() else "black", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    target = _prepare(path)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return str(target)


def feature_importance_figure(frame: pd.DataFrame, path: str | Path, *, top: int = 25) -> str:
    values = frame.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(5, 0.28 * len(values) + 1)))
    ax.barh(values["feature"], values["normalised_importance"], color="#4c72b0")
    ax.set_xlabel("Normalised impurity importance")
    ax.set_title(f"Top {len(values)} Random Forest features")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    target = _prepare(path)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return str(target)


def per_class_metrics_figure(metrics: dict, path: str | Path) -> str:
    classes = [name for name in STRUCTURAL_CLASSES if name in metrics["per_class"]]
    precision = [metrics["per_class"][name]["precision"] for name in classes]
    recall = [metrics["per_class"][name]["recall"] for name in classes]
    f1 = [metrics["per_class"][name]["f1"] for name in classes]
    x = np.arange(len(classes))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, precision, width, label="Precision")
    ax.bar(x, recall, width, label="Recall")
    ax.bar(x + width, f1, width, label="F1")
    ax.set_xticks(x, labels=classes, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Per-class test performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    target = _prepare(path)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return str(target)


def temporal_figure(temporal: dict, path: str | Path) -> str:
    by_year = temporal.get("by_year", {})
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    if by_year:
        years = sorted(by_year, key=int)
        x = [int(year) for year in years]
        axes[0].plot(x, [by_year[y]["accuracy"] for y in years], marker="o", label="accuracy")
        axes[0].plot(x, [by_year[y]["balanced_accuracy"] for y in years], marker="s", label="balanced accuracy")
        axes[0].plot(x, [by_year[y]["macro_f1"] for y in years], marker="^", label="macro F1")
        axes[0].set_ylim(0, 1)
        axes[0].set_ylabel("Score")
        axes[0].set_title("Calendar-year performance")
        axes[0].legend()
        axes[0].grid(alpha=0.25)
        axes[1].plot(x, [by_year[y]["log_loss"] for y in years], marker="o", label="log loss")
        axes[1].plot(x, [by_year[y]["multiclass_brier"] for y in years], marker="s", label="multiclass Brier")
        axes[1].set_xlabel("Year")
        axes[1].set_ylabel("Loss")
        axes[1].legend()
        axes[1].grid(alpha=0.25)
    else:
        axes[0].text(0.5, 0.5, "No temporal slices available", ha="center")
    fig.tight_layout()
    target = _prepare(path)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return str(target)


def probability_figures(proba: np.ndarray, y_true: np.ndarray, path: str | Path) -> str:
    matrix = np.asarray(proba, dtype=np.float64)
    confidence = matrix.max(axis=1)
    correct = np.asarray(y_true, dtype=object) == np.asarray(STRUCTURAL_CLASSES, dtype=object)[matrix.argmax(axis=1)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(confidence[correct], bins=40, alpha=0.65, label="correct", density=True)
    axes[0].hist(confidence[~correct], bins=40, alpha=0.65, label="incorrect", density=True)
    axes[0].set_xlabel("Top-1 probability")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Confidence distribution by correctness")
    axes[0].legend()
    axes[0].grid(alpha=0.2)
    for index, name in enumerate(STRUCTURAL_CLASSES):
        axes[1].hist(matrix[:, index], bins=40, alpha=0.45, label=name, density=True)
    axes[1].set_xlabel("Class probability")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Per-class probability distributions")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    target = _prepare(path)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return str(target)


def example_outcome_figure(
    frame: pd.DataFrame,
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    output_dir: str | Path,
    *,
    count_each: int = 3,
) -> list[str]:
    """Plot correctly and incorrectly classified structural legs side by side."""

    output_dir = Path(output_dir)
    merged = labels.copy()
    if "prediction" in predictions.columns:
        merged["prediction"] = predictions["prediction"].to_numpy()
    else:
        merged["prediction"] = predictions.iloc[:, 1].to_numpy()
    correct = merged["prediction"].to_numpy() == merged["label"].to_numpy()
    written: list[str] = []
    for kind, mask in (("correct", correct), ("incorrect", ~correct)):
        groups = merged.loc[mask & (merged["leg_id"] >= 0)].groupby("leg_id", sort=True)
        chosen = []
        for leg_id, group in groups:
            if len(group) >= 5:
                chosen.append((leg_id, int(group.index[0]), str(group["label"].iloc[0])))
            if len(chosen) >= count_each:
                break
        if not chosen:
            continue
        fig, axes = plt.subplots(len(chosen), 1, figsize=(13, 4.2 * len(chosen)))
        if len(chosen) == 1:
            axes = [axes]
        for ax, (leg_id, start, label) in zip(axes, chosen):
            group = merged.loc[merged["leg_id"] == leg_id]
            stop = int(group.index[-1]) + 1
            begin = max(0, start - 10)
            end = min(len(frame), stop + 15)
            view = frame.iloc[begin:end].reset_index(drop=True)
            view_labels = merged.iloc[begin:end].reset_index(drop=True)
            _candles(ax, view)
            leg_mask = view_labels["leg_id"].to_numpy() == leg_id
            if leg_mask.any():
                ax.axvspan(np.flatnonzero(leg_mask)[0], np.flatnonzero(leg_mask)[-1] + 0.5,
                           color=CLASS_COLORS.get(label, "#888888"), alpha=0.10)
            ax.set_title(
                f"{kind}: leg {leg_id} label={label} predicted={merged.loc[group.index[0], 'prediction']} "
                f"outcome={merged.loc[group.index[0], 'leg_outcome']}",
                fontsize=9,
            )
            ax.set_ylabel("XAUUSD")
        fig.tight_layout()
        target = _prepare(output_dir / f"example_{kind}_legs.png")
        fig.savefig(target, dpi=140)
        plt.close(fig)
        written.append(str(target))
    return written
