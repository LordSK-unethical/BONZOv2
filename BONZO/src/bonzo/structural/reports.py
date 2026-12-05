"""Human-readable reports for the structural-leg experiment."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from .config import STRUCTURAL_CLASSES


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2%}"


def structural_label_specification(config) -> str:
    return f"""# Structural label specification

Generated: {datetime.now(timezone.utc).isoformat()}

## Objective

Predict the expected destination of the currently active market-structure leg.
The model has exactly four classes and no neutral/HOLD class:

| Class | Leg origin | Expected destination |
|---|---|---|
| `HL_TO_HH` | confirmed higher low (HL) | higher high (HH) |
| `HH_TO_HL` | confirmed higher high (HH) | higher low (HL) |
| `LH_TO_LL` | confirmed lower high (LH) | lower low (LL) |
| `LL_TO_LH` | confirmed lower low (LL) | lower high (LH) |

The label is the *expected* destination implied by the origin. Whether that
destination eventually formed is audit metadata (`COMPLETED`, `INVALIDATED`,
`UNRESOLVED`) and is never a fifth class.

## Pivot confirmation

Raw pivots are detected with a {config.pivot_left}L/{config.pivot_right}R fractal.
A pivot extreme at index `p` is knowable only at `confirm_index = p + {config.pivot_right}`
(the configured right-side confirmation delay). The label generator never
publishes a pivot before that bar.

## Leg lifecycle

1. A leg starts on the confirmation bar of an accepted alternating pivot
   (`start_index = origin.confirm_index`).
2. It stays active until the bar immediately before the next accepted
   alternating pivot confirms (`end_index = next.confirm_index - 1`).
3. If the next accepted class equals the origin's expected destination, the
   leg outcome is `COMPLETED`. If it differs, the outcome is `INVALIDATED`.
4. The final leg at the dataset boundary has no next accepted pivot and is
   `UNRESOLVED`. It is retained as audit metadata and optionally as a labelled
   row, never described as completed.
5. A gap in the source timestamps is reported (`gap_before_flag`,
   `leg_gap_count`) but is not filled and does not change the label.

## Ambiguity policy

* `dual_pivot=True` raw pivots are ignored; they are not part of the accepted
  sequence.
* EQH/EQL origins have no defined expected destination and are excluded from
  the four-class target (`ambiguous_origin_equal_extreme`).
* An unclassified origin (for example the first structural point with no prior
  same-type pivot) is excluded (`unclassified_origin`).
* Only the eventual accepted alternating sequence is used for labels. The
  causal feature state uses raw pivots that have already confirmed, so the
  feature set and target are constructed from different information sets by
  design.

## Label window

For candle `i` in a leg, `label_end_index[i]` is the leg's final bar and
`label_bars[i]` is the number of rows from `i` to that final bar inclusive.
Splits purge on the maximum structural label span, not on a fixed horizon.
"""


def label_validation_report(result) -> str:
    diagnostics = result.diagnostics
    legs = result.legs
    labels = result.labels
    lines = [
        "# Structural label validation report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Construction diagnostics",
        "",
        "| Item | Value |",
        "|---|---:|",
        f"| Candles | {diagnostics.get('rows', 0):,} |",
        f"| Raw pivots | {diagnostics.get('raw_pivots', 0):,} |",
        f"| Dual pivots ignored | {diagnostics.get('raw_dual_pivots', 0):,} |",
        f"| Accepted alternating points | {diagnostics.get('accepted_points', 0):,} |",
        f"| Legs | {diagnostics.get('legs', 0):,} |",
        f"| Four-class legs | {diagnostics.get('four_class_legs', 0):,} |",
        f"| Completed legs | {diagnostics.get('completed_legs', 0):,} |",
        f"| Invalidated legs | {diagnostics.get('invalidated_legs', 0):,} |",
        f"| Unresolved legs | {diagnostics.get('unresolved_legs', 0):,} |",
        f"| Resolution completion rate | {_pct(diagnostics.get('completion_rate_resolved'))} |",
        f"| Labelled rows | {diagnostics.get('labelled_rows', 0):,} |",
        f"| Unlabelled rows | {diagnostics.get('unlabelled_rows', 0):,} |",
        f"| Timestamp gap rows | {diagnostics.get('gap_rows', 0):,} |",
        f"| Legs containing a gap | {diagnostics.get('legs_with_gap', 0):,} |",
        "",
        "## Row class distribution",
        "",
        "| Class | Rows | Fraction |",
        "|---|---:|---:|",
    ]
    for name in STRUCTURAL_CLASSES:
        count = int(diagnostics.get("row_class_counts", {}).get(name, 0))
        fraction = float(diagnostics.get("row_class_fractions", {}).get(name, 0.0))
        lines.append(f"| `{name}` | {count:,} | {fraction:.2%} |")
    lines.extend(
        [
            "",
            "## Leg outcomes by class",
            "",
            "| Class | Completed | Invalidated | Unresolved |",
            "|---|---:|---:|---:|",
        ]
    )
    outcome_by_class = diagnostics.get("outcome_by_class", {})
    for name in STRUCTURAL_CLASSES:
        values = outcome_by_class.get(name, {})
        lines.append(
            f"| `{name}` | {int(values.get('COMPLETED', 0)):,} | "
            f"{int(values.get('INVALIDATED', 0)):,} | {int(values.get('UNRESOLVED', 0)):,} |"
        )
    lines.extend(
        [
            "",
            "## Exclusion reasons",
            "",
            "| Reason | Rows |",
            "|---|---:|",
        ]
    )
    for reason, count in diagnostics.get("exclusion_counts", {}).items():
        lines.append(f"| `{reason}` | {int(count):,} |")
    lines.extend(
        [
            "",
            "## Structural invariants checked",
            "",
            "- Every non-empty label is one of the four specified classes.",
            "- `start_index` equals the origin confirmation index for every leg.",
            "- `end_index >= start_index` and the final leg is unresolved.",
            "- Each leg has exactly one label; candle rows inherit it.",
            "- Ambiguous equal-extreme origins are excluded, not coerced.",
            "",
            "## Leg-length summary",
            "",
        ]
    )
    for key, value in diagnostics.get("leg_bars", {}).items():
        lines.append(f"- `{key}`: {_fmt(value, 3) if isinstance(value, float) else value}")
    if not legs.empty:
        lines.extend(["", "First legs (chronological):", ""])
        columns = list(legs.columns)
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "|".join("---" for _ in columns) + "|")
        for row in legs.head(8).itertuples(index=False):
            lines.append("| " + " | ".join(str(value) for value in row) + " |")
    lines.append("")
    return "\n".join(lines)


def feature_specification(manifest: Sequence[Mapping[str, str]], config) -> str:
    families: dict[str, list[Mapping[str, str]]] = {}
    for item in manifest:
        families.setdefault(str(item["family"]), []).append(item)
    lines = [
        "# Feature specification",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"The model uses **{len(manifest)}** causal features. No legacy `struct_*`",
        "column, label, leg identifier, outcome or destination is included.",
        "",
        "## Feature families",
        "",
        "| Family | Count |",
        "|---|---:|",
    ]
    for family, items in families.items():
        lines.append(f"| `{family}` | {len(items)} |")
    lines.extend(["", "## Features", "", "| Feature | Family | Causal basis | Description |", "|---|---|---|---|"])
    for item in manifest:
        lines.append(
            f"| `{item['name']}` | `{item['family']}` | {item['causal_basis']} | {item['description']} |"
        )
    lines.extend(
        [
            "",
            "## Legacy feature review",
            "",
            "* All legacy `struct_*` features are excluded because the legacy",
            "  publication writes an accepted pivot on its own confirmation bar even",
            "  though the alternating sequence only selects it when a later opposite",
            "  pivot confirms. That is a genuine look-ahead defect.",
            "* Legacy absolute price levels and absolute swing levels are excluded to",
            "  avoid non-stationary inputs; distances are expressed in ATR.",
            "* `atr_structure_*` is retained because the ATR swing pipeline publishes",
            "  on its confirmation bar; absolute swing prices and the cumulative",
            "  swing counter are omitted.",
            "* Causal structural features are rebuilt directly from",
            "  `raw_pivots.parquet` using `confirm_index <= current candle` only.",
            "",
        ]
    )
    return "\n".join(lines)


def leakage_audit_report(audit: Mapping[str, Any]) -> str:
    lines = [
        "# Leakage audit report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for name, item in audit.get("checks", {}).items():
        status = "PASS" if item.get("passed") else "FAIL"
        lines.append(f"| `{name}` | **{status}** | {item.get('detail', '')} |")
    lines.extend(
        [
            "",
            "## Future-candle invariance",
            "",
            "Features are rebuilt on a truncated prefix using only pivots whose",
            "`confirm_index` is before the cut. Every earlier feature value must equal",
            "the full-frame value; any difference would prove future information",
            "entered the feature matrix.",
            "",
        ]
    )
    for item in audit.get("prefix_checks", []):
        lines.append(
            f"- cut={item['cut']:,}: compared {item['rows']:,} rows x "
            f"{item['columns']} features, max absolute difference "
            f"{item['max_abs_difference']:.3g} -> "
            f"{'PASS' if item['passed'] else 'FAIL'}"
        )
    lines.extend(
        [
            "",
            "## Label/feature separation",
            "",
            f"- Features scanned: {audit.get('feature_count', 0)}",
            f"- Forbidden columns found: {audit.get('forbidden_columns', [])}",
            f"- Label columns present in feature matrix: {audit.get('label_columns_in_features', [])}",
            f"- Maximum absolute correlation between any feature and the future",
            f"  `leg_actual_destination` audit field: {_fmt(audit.get('max_label_correlation'))}",
            "",
            "## Split isolation",
            "",
            f"- Purge bars (max structural label span + embargo): {audit.get('purge_bars')}",
            f"- Embargo bars: {audit.get('embargo_bars')}",
            f"- Train label end before validation start: {audit.get('split_checks', {}).get('train_end_before_validation_start')}",
            f"- Validation label end before test start: {audit.get('split_checks', {}).get('validation_end_before_test_start')}",
            "",
            "## Conclusion",
            "",
            audit.get("conclusion", ""),
            "",
        ]
    )
    return "\n".join(lines)


def _metrics_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "| Model | Split | Rows | Accuracy | Balanced acc. | Macro F1 | Log loss | Brier |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['split']} | {int(row['rows']):,} | "
            f"{_fmt(row['accuracy'])} | {_fmt(row['balanced_accuracy'])} | "
            f"{_fmt(row['macro_f1'])} | {_fmt(row['log_loss'])} | "
            f"{_fmt(row['multiclass_brier'])} |"
        )
    return lines


def training_report(
    config,
    dataset: Mapping[str, Any],
    labels: Mapping[str, Any],
    splits: Mapping[str, Any],
    metrics_rows: Sequence[Mapping[str, Any]],
    baseline: Mapping[str, Any],
    feature_importance,
    runtime_seconds: float,
) -> str:
    lines = [
        "# Structural-leg training report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Experiment: `{config.experiment_name}`",
        "",
        "> This is a research classifier. Accuracy and calibration do **not**",
        "> establish profitability, expectancy or a tradable edge.",
        "",
        "## Dataset",
        "",
        f"- Rows: {dataset.get('rows', 0):,}",
        f"- Source validation: {dataset.get('source', {}).get('passed')}",
        f"- Raw pivots: {dataset.get('raw_pivots', 0):,}",
        f"- Dual pivots ignored: {dataset.get('raw_dual_pivots', 0):,}",
        "",
        "## Labels",
        "",
        f"- Legs: {labels.get('legs', 0):,}",
        f"- Four-class legs: {labels.get('four_class_legs', 0):,}",
        f"- Completed / invalidated / unresolved: {labels.get('completed_legs', 0):,} / "
        f"{labels.get('invalidated_legs', 0):,} / {labels.get('unresolved_legs', 0):,}",
        f"- Labelled rows: {labels.get('labelled_rows', 0):,}",
        "",
        "## Splits",
        "",
        "| Split | Rows | Fraction of eligible |",
        "|---|---:|---:|",
    ]
    for name in ("train", "validation", "test", "purged"):
        count = int(splits.get("counts", {}).get(name, 0))
        fraction = float(splits.get("fractions_of_eligible", {}).get(name, 0.0))
        lines.append(f"| {name} | {count:,} | {fraction:.2%} |")
    lines.extend(
        [
            "",
            f"Purge bars: {splits.get('boundaries', {}).get('purge_bars')} "
            f"(max structural span {splits.get('structural_label_max_span_bars')} + embargo "
            f"{splits.get('boundaries', {}).get('embargo_bars')})",
            f"Embargo bars: {splits.get('boundaries', {}).get('embargo_bars')}",
            "",
            "## Model",
            "",
            "Random Forest, four classes, train-only median imputation, no scaling.",
            "",
            f"- Trees: {config.model.random_forest.n_estimators}",
            f"- Max depth: {config.model.random_forest.max_depth}",
            f"- Min samples split/leaf: "
            f"{config.model.random_forest.min_samples_split}/"
            f"{config.model.random_forest.min_samples_leaf}",
            f"- Max features: {config.model.random_forest.max_features}",
            f"- Bootstrap / max samples: {config.model.random_forest.bootstrap} / "
            f"{config.model.random_forest.max_samples}",
            f"- Class weight: {config.model.random_forest.class_weight}",
            f"- Random state: {config.model.random_state}",
            f"- Runtime: {runtime_seconds:.1f} s",
            "",
            "## Classification metrics",
            "",
            *_metrics_table(metrics_rows),
            "",
            "## Deterministic rule baseline",
            "",
            "The rule maps the latest *confirmed* raw pivot class to its expected",
            "destination. It uses no fitted parameters.",
            "",
            f"- Rule coverage: {_pct(baseline.get('rule_coverage'))}",
        ]
    )
    common = baseline.get("common_support", {})
    if common:
        lines.extend(
            [
                f"- Common-support rows: {int(common.get('rows', 0)):,}",
                f"- RF minus rule accuracy: {_fmt(common.get('accuracy_difference_rf_minus_rule'))}",
                f"- RF minus rule balanced accuracy: "
                f"{_fmt(common.get('balanced_accuracy_difference_rf_minus_rule'))}",
                f"- RF minus rule macro F1: {_fmt(common.get('macro_f1_difference_rf_minus_rule'))}",
                f"- RF minus rule log loss: {_fmt(common.get('log_loss_difference_rf_minus_rule'))}",
                f"- McNemar p-value: {_fmt(common.get('mcnemar', {}).get('p_value'))}",
            ]
        )
    lines.extend(["", "## Top features", "", "| Feature | Normalised importance |", "|---|---:|"])
    if feature_importance is not None and len(feature_importance):
        for row in feature_importance.head(20).itertuples(index=False):
            lines.append(f"| `{row.feature}` | {float(row.normalised_importance):.5f} |")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- The four classes describe expected structural destinations only.",
            "- Long legs are reported at both candle level and event level.",
            "- One instrument and one timeframe are used.",
            "- Future classification performance is not guaranteed.",
            "",
        ]
    )
    return "\n".join(lines)


def evaluation_report(evaluation: Mapping[str, Any]) -> str:
    test = evaluation["random_forest"]["test"]
    lines = [
        "# Structural-leg evaluation report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Held-out test set (final 15%, never trained on)",
        "",
        f"- Rows: {test['rows']:,}",
        f"- Accuracy: {_fmt(test['accuracy'])}",
        f"- Balanced accuracy: {_fmt(test['balanced_accuracy'])}",
        f"- Macro precision / recall / F1: {_fmt(test['macro_precision'])} / "
        f"{_fmt(test['macro_recall'])} / {_fmt(test['macro_f1'])}",
        f"- ROC-AUC (OvR macro): {_fmt(test['roc_auc_ovr_macro'])}",
        f"- PR-AUC (OvR macro): {_fmt(test['pr_auc_ovr_macro'])}",
        f"- Log loss: {_fmt(test['log_loss'])}",
        f"- Multiclass Brier: {_fmt(test['multiclass_brier'])}",
        f"- Mean confidence: {_fmt(test['mean_confidence'])}",
        f"- Top-1 expected calibration error: {_fmt(test['calibration']['top1']['expected_calibration_error'])}",
        "",
        "## Per-class metrics",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in STRUCTURAL_CLASSES:
        values = test["per_class"][name]
        lines.append(
            f"| `{name}` | {_fmt(values['precision'])} | {_fmt(values['recall'])} | "
            f"{_fmt(values['f1'])} | {int(values['support']):,} |"
        )
    matrix = test["confusion_matrix"]["rows_true_cols_predicted"]
    lines.extend(["", "## Confusion matrix (rows actual, columns predicted)", "", "| actual \\ predicted | " + " | ".join(STRUCTURAL_CLASSES) + " |", "|---|" + "---:|" * len(STRUCTURAL_CLASSES)])
    for name, row in zip(STRUCTURAL_CLASSES, matrix):
        lines.append(f"| `{name}` | " + " | ".join(f"{int(value):,}" for value in row) + " |")
    event = evaluation.get("event_test", {}).get("summary", {})
    lines.extend(
        [
            "",
            "## Event-level (structural-leg) metrics",
            "",
            "Candle-level accuracy can be inflated by long legs. Event-level metrics",
            "weight each structural leg equally.",
            "",
            f"- Legs: {int(event.get('legs', 0)):,}",
            f"- Mean leg accuracy: {_fmt(event.get('leg_accuracy_mean'))}",
            f"- Median leg accuracy: {_fmt(event.get('leg_accuracy_median'))}",
            f"- Fraction of legs fully correct: {_pct(event.get('fraction_legs_all_correct'))}",
            f"- Fraction of legs majority-correct: {_pct(event.get('fraction_legs_majority_correct'))}",
            f"- Fraction of legs ever correctly identified: {_pct(event.get('fraction_legs_recognized'))}",
            f"- Prediction switches per leg (mean): {_fmt(event.get('prediction_switches_mean'))}",
            "",
            "## Temporal and conditional slices",
            "",
        ]
    )
    by_year = evaluation.get("temporal_test", {}).get("by_year", {})
    if by_year:
        lines.extend(["| Year | Rows | Accuracy | Balanced acc. | Macro F1 | Log loss |", "|---|---:|---:|---:|---:|---:|"])
        for year in sorted(by_year, key=int):
            item = by_year[year]
            lines.append(
                f"| {year} | {int(item['rows']):,} | {_fmt(item['accuracy'])} | "
                f"{_fmt(item['balanced_accuracy'])} | {_fmt(item['macro_f1'])} | {_fmt(item['log_loss'])} |"
            )
    lines.extend(["", "Rolling-window summaries:", ""])
    for name, window in evaluation.get("temporal_test", {}).get("rolling", {}).items():
        summary = window.get("summary", {})
        if summary:
            lines.append(
                f"- {name}: accuracy mean {_fmt(summary.get('accuracy', {}).get('mean'))}, "
                f"min {_fmt(summary.get('accuracy', {}).get('min'))}, "
                f"max {_fmt(summary.get('accuracy', {}).get('max'))}; "
                f"macro F1 mean {_fmt(summary.get('macro_f1', {}).get('mean'))}"
            )
    lines.extend(["", "Volatility regimes:", ""])
    for name, item in evaluation.get("temporal_test", {}).get("by_volatility_regime", {}).items():
        lines.append(f"- {name}: accuracy {_fmt(item['accuracy'])}, macro F1 {_fmt(item['macro_f1'])}, rows {int(item['rows']):,}")
    lines.extend(["", "Sessions:", ""])
    for name, item in evaluation.get("temporal_test", {}).get("by_session", {}).items():
        lines.append(f"- {name}: accuracy {_fmt(item['accuracy'])}, macro F1 {_fmt(item['macro_f1'])}, rows {int(item['rows']):,}")
    lines.extend(
        [
            "",
            "## Calibration",
            "",
            "Reliability tables are written to `calibration/` for every model/split.",
            "Per-class and top-1 expected calibration error are reported there.",
            "",
            "## Honest interpretation",
            "",
            "- Candle-level accuracy is not a trading signal.",
            "- Event-level scores show whether whole structural legs are recognised.",
            "- Differences against the deterministic rule and prior baselines are",
            "  reported on common support and with an exact McNemar test where",
            "  applicable.",
            "",
        ]
    )
    return "\n".join(lines)


def executive_summary(
    config,
    dataset: Mapping[str, Any],
    labels: Mapping[str, Any],
    splits: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    audit: Mapping[str, Any],
    runtime_seconds: float,
    artifacts: Sequence[str],
) -> str:
    test = evaluation["random_forest"]["test"]
    baseline = evaluation.get("baseline_test", {})
    common = baseline.get("common_support", {})
    event = evaluation.get("event_test", {}).get("summary", {})
    passed = all(item.get("passed") for item in audit.get("checks", {}).values())
    lines = [
        "# Executive summary - structural-leg prediction",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Experiment: `{config.experiment_name}`",
        "",
        "## What was built",
        "",
        "A separate four-class structural-leg research pipeline. It rebuilds the",
        "eventual alternating 2L/2R structural sequence for labels and builds a",
        "confirmation-timestamped causal state for features. The legacy",
        "retroactively published `struct_*` series is not used anywhere.",
        "",
        "## Headline results (held-out test)",
        "",
        f"- Test rows: {test['rows']:,}",
        f"- Accuracy: {_fmt(test['accuracy'])}",
        f"- Balanced accuracy: {_fmt(test['balanced_accuracy'])}",
        f"- Macro F1: {_fmt(test['macro_f1'])}",
        f"- Log loss: {_fmt(test['log_loss'])}",
        f"- Multiclass Brier: {_fmt(test['multiclass_brier'])}",
        f"- Event mean leg accuracy: {_fmt(event.get('leg_accuracy_mean'))}",
        f"- Fraction of legs majority-correct: {_pct(event.get('fraction_legs_majority_correct'))}",
        "",
        "## Baseline comparison",
        "",
        f"- Deterministic rule coverage: {_pct(baseline.get('rule_coverage'))}",
        f"- RF minus rule accuracy (common support): {_fmt(common.get('accuracy_difference_rf_minus_rule'))}",
        f"- RF minus rule macro F1 (common support): {_fmt(common.get('macro_f1_difference_rf_minus_rule'))}",
        f"- McNemar p-value: {_fmt(common.get('mcnemar', {}).get('p_value'))}",
        "",
        "## Leakage and causality",
        "",
        f"- All leakage checks passed: **{passed}**",
        f"- Future-candle invariance checks: {len(audit.get('prefix_checks', []))}",
        f"- Purge/embargo: {audit.get('purge_bars')} / {audit.get('embargo_bars')} bars",
        "",
        "## Data and labels",
        "",
        f"- Candles: {dataset.get('rows', 0):,}",
        f"- Legs: {labels.get('legs', 0):,}; completed {labels.get('completed_legs', 0):,}, "
        f"invalidated {labels.get('invalidated_legs', 0):,}, unresolved {labels.get('unresolved_legs', 0):,}",
        f"- Class row counts: " + ", ".join(
            f"{name}={int(labels.get('row_class_counts', {}).get(name, 0)):,}"
            for name in STRUCTURAL_CLASSES
        ),
        f"- Split rows: train {int(splits.get('counts', {}).get('train', 0)):,}, "
        f"validation {int(splits.get('counts', {}).get('validation', 0)):,}, "
        f"test {int(splits.get('counts', {}).get('test', 0)):,}",
        f"- Runtime: {runtime_seconds:.1f} s",
        "",
        "## Conclusions",
        "",
        audit.get("conclusion", ""),
        "",
        "## Artifacts",
        "",
    ]
    for name in artifacts:
        lines.append(f"- `{name}`")
    lines.append("")
    return "\n".join(lines)
