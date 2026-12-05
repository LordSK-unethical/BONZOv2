# BONZO Feature Ablation Guide

This guide covers the controlled feature-ablation runner for the BONZO binary
`BUY`/`SELL` Random Forest pipeline.

## What this is

Ablation compares model performance when **only feature families differ**.
Everything else is held constant and verified against a baseline experiment:

- same source dataset
- same binary labels (triple-barrier BUY/SELL)
- same chronological train/validation/test split
- same purge/embargo rules
- same Random Forest hyperparameters and random seed
- same evaluation code

This is a research tool, not a trading system. Better classification metrics do
not establish trading profitability, expectancy, or live execution viability.

## Experiments (A–G)

Feature families are mapped from the actual `feature_schema()` groups:

- `price_action` (28): candle/return/range/momentum/rolling price features
- `atr_volatility` (11): ATR and volatility features
- `pivot_structure` (16): confirmed pivot structure features
- `atr_structure` (7): ATR structure features
- `session_time` (11): UTC session/time encoding
- `data_quality` (1): gap flag

| ID | Name | Families |
|---|---|---|
| A | Price Action Only | price_action |
| B | Price Action + ATR | price_action + atr_volatility |
| C | Price Action + Market Structure | price_action + pivot_structure + atr_structure |
| D | Full Feature Set | all 6 families (74 features) |
| E | Price Action + Pivot Structure | price_action + pivot_structure |
| F | Price Action + ATR Structure | price_action + atr_structure |
| G | No Session/Quality | price_action + atr_volatility + pivot_structure + atr_structure |

## Run

From repo root:

```bash
python3 BONZO/training/scripts/run_ablation.py \
  --experiment-dir BONZO/training/experiments/bonzo_rf_binary_baseline_20261204T164136Z_42
```

Common options:

```bash
# limit CPU threads
python3 BONZO/training/scripts/run_ablation.py \
  --experiment-dir BONZO/training/experiments/bonzo_rf_binary_baseline_20261204T164136Z_42 \
  --cpu-threads 8

# run selected experiments
python3 BONZO/training/scripts/run_ablation.py \
  --experiment-dir BONZO/training/experiments/bonzo_rf_binary_baseline_20261204T164136Z_42 \
  --experiments A,B,C,D

# optional permutation importance (validation only, slower)
python3 BONZO/training/scripts/run_ablation.py \
  --experiment-dir BONZO/training/experiments/bonzo_rf_binary_baseline_20261204T164136Z_42 \
  --permutation-importance
```

## Resume / post-processing recovery

If a run completed training but failed during comparisons/reporting, resume using
the same output directory. The runner validates saved manifests/predictions/hashes
and **refuses to retrain** if artifacts are incomplete.

```bash
python3 BONZO/training/scripts/run_ablation.py \
  --experiment-dir BONZO/training/experiments/bonzo_rf_binary_baseline_20261204T164136Z_42 \
  --output-dir BONZO/training/experiments/<existing_ablation_dir> \
  --resume
```

Resume loads saved prediction parquets and metrics; it does not reload the full
1.7M-row dataset when all requested experiments are already complete.

## Outputs

Inside the ablation output dir:

- `config.json`, `experiment_definitions.json`, `baseline_verification.json`
- `metrics/*.json` (per experiment validation/test + regime)
- `predictions/*_{validation,test}.parquet` (row-aligned predictions)
- `feature_importance/*.csv`
- `models/*.joblib` (reused on resume; not retrained)
- `manifests/*.json`
- `statistical_comparisons.json/.csv`
- `comparative_results.csv`, `validation_results.csv`, `test_results.csv`, `regime_analysis.csv`
- `reports/summary.md`, `reports/detailed_report.md`, `reports/comparison.html`
- `metadata.json`, `checksums.sha256`, `execution_log.txt`

## Statistical comparisons

Comparisons are paired (same test rows across experiments):

- **Paired bootstrap** CI for accuracy delta and ROC-AUC delta (fixed seed policy).
- **McNemar exact binomial test** (`scipy.stats.binomtest`, two-sided) for paired
  classification disagreements.

The bootstrap sign-proportion is reported as an approximate two-sided indicator,
not a formal hypothesis test. Do not claim significance from a raw score delta alone.

## Notes / safety

- `--limit-rows` is debug/smoke only; it breaks baseline identity checks.
- Native RF feature importance is not causal proof.
- Generated experiment outputs are large and should not be committed.
