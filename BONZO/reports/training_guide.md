# BONZO binary Random Forest training guide

This document describes the reproducible, CPU-only training system for a
**binary** `BUY` / `SELL` classifier on XAUUSD M5.

- Primary model: `sklearn.ensemble.RandomForestClassifier`.
- Baseline only: `sklearn.linear_model.LogisticRegression`.
- No LightGBM, XGBoost or neural networks.
- No neutral class anywhere: the supervised target contains exactly `BUY` and
  `SELL`; unresolved or ambiguous observations are excluded and counted.

> Classification metrics describe historical label outcomes. They do **not**
> establish profitability, expectancy or a tradable edge.

## 1. Repository layout

```
BONZO/
  src/bonzo/training/
    __init__.py       public package surface
    config.py         typed, serialisable experiment configuration
    data.py           read-only loading, schema validation, artefact alignment
    features.py       causal feature engineering and feature inventory
    labels.py         binary triple-barrier labelling and exclusion accounting
    splits.py         chronological split, purging and embargo
    models.py         RF/LR pipelines, probabilities, importance, persistence
    evaluation.py     binary metrics, calibration, regimes, sessions, stability
    pipeline.py       end-to-end orchestration and artefact writing
  training/
    configs/
      baseline_random_forest.json
      smoke_test.json
    scripts/
      run_training.py
    requirements-training.txt
    BONZO_Training_Colab.ipynb
  tests/
    test_training.py
  reports/
    training_guide.md
```

Generated experiments go to `BONZO/training/experiments/<experiment_id>/` and are
ignored by Git.

## 2. Inputs

| Input | Default path | Role |
|---|---|---|
| Source OHLCV | `xauusd_dataset/processed/xauusd_m5.parquet` | immutable candles |
| ATR enriched | `BONZO/data/processed/market_structure/xauusd_m5_market_structure.parquet` | ATR and ATR structural context |
| Pivot structure | `BONZO/data/processed/market_structure/pivot_2l2r/pivot_structure.parquet` | confirmed 2L/2R structure |

The loader reads only the required columns through PyArrow, normalises
timestamps to `datetime64[ms, UTC]`, and requires **exact timestamp alignment**
between all three artefacts. The source dataset is never written to.

Validation fails loudly on duplicate timestamps, ordering violations, invalid
OHLC relationships, negative volume and non-finite OHLCV values. Timestamp gaps
are preserved and counted; they are not silently repaired.

## 3. Target: binary triple barrier

For observation at completed candle `i`:

```
upper = close[i] + upper_multiplier * atr[i]
lower = close[i] - lower_multiplier * atr[i]
```

Only candles `i+1 .. i+horizon` may touch a barrier, and they are used only to
construct the label.

| Outcome | Label / status |
|---|---|
| Upper barrier touched first | `BUY` |
| Lower barrier touched first | `SELL` |
| Both touched in the same OHLC candle | excluded, `ambiguous_same_candle` |
| Neither touched by the vertical barrier | excluded, `unresolved` |
| Non-contiguous 5-minute spacing inside horizon | excluded, `gap_in_horizon` |
| Missing / non-finite ATR at entry | excluded, `missing_atr` |
| Non-finite future OHLC | excluded, `invalid_future_ohlc` |
| Not enough future candles | excluded, `horizon_truncated` |

Defaults: `horizon = 24` M5 candles, `upper_multiplier = lower_multiplier = 1.0`,
`atr_column = atr_14`, `expected_bar_minutes = 5`.

Exclusion statistics are written per reason, per class and per split. The label
column is nullable; excluded rows never receive a fabricated class.

## 4. Feature inventory (74 features)

All features are computed from data available at the close of the candle being
described. A rolling window ending at `i` includes candle `i`; it never reads
`i+1` or later. Pivots appear only on or after their confirmation bar.

### Price action (28)

| Feature | Description |
|---|---|
| `return_1` | Close-to-close simple return over one candle. |
| `log_return_1` | Close-to-close log return over one candle. |
| `body` | Close minus open. |
| `body_abs` | Absolute candle body. |
| `body_ratio` | Body divided by candle range. |
| `upper_wick` | High minus max(open, close). |
| `lower_wick` | Min(open, close) minus low. |
| `range` | High minus low. |
| `range_ratio` | Candle range divided by close. |
| `close_location` | `(close - low) / range`, in `[0, 1]`. |
| `direction` | Sign of the candle body: -1, 0 or +1. |
| `rolling_volatility_{12,48,288}` | Population standard deviation of one-candle log returns. |
| `rolling_range_mean_{12,48,288}` | Mean candle range over the window. |
| `momentum_{6,24,72}` | Simple return over the window. |
| `close_zscore_{6,24,72}` | Close minus rolling mean, divided by rolling standard deviation. |
| `up_streak`, `down_streak` | Consecutive same-direction candles ending here. |
| `signed_streak` | Up streak minus down streak. |
| `trend_persistence_24` | Mean candle direction over 24 candles. |
| `volume_ratio_24` | Volume divided by trailing 24-candle mean volume. |

### ATR / volatility (11)

| Feature | Description |
|---|---|
| `atr` | ATR from the configured column. |
| `atr_ratio` | ATR divided by close. |
| `atr_range` | Candle range divided by ATR. |
| `atr_body` | Absolute body divided by ATR. |
| `atr_upper_wick`, `atr_lower_wick` | Wicks divided by ATR. |
| `atr_change_12`, `atr_change_48` | ATR percentage change over the window. |
| `atr_regime_288` | ATR divided by its 288-candle mean, minus one. |
| `range_expansion_12`, `range_expansion_48` | Range divided by its rolling mean. |

### Confirmed pivot structure (16)

| Feature | Description |
|---|---|
| `struct_trend` | Latest published structural trend: BULLISH=1, BEARISH=-1, TRANSITIONAL=0. |
| `struct_last_high`, `struct_last_low` | Latest confirmed accepted pivot price, forward-filled from confirmation. |
| `struct_dist_high_atr` | `(last pivot high - close) / atr`. |
| `struct_dist_low_atr` | `(close - last pivot low) / atr`. |
| `struct_high_class` | Latest confirmed high class: HH=2, LH=-2, EQH=0. |
| `struct_low_class` | Latest confirmed low class: HL=2, LL=-2, EQL=0. |
| `struct_bars_since_high`, `struct_bars_since_low`, `struct_bars_since_any` | Candles since the relevant confirmation. |
| `struct_confirmed_count` | Published count of accepted structural pivots. |
| `struct_is_event` | 1 on a structural publication candle. |
| `struct_trend_transition` | 1 when the structural trend changed on this candle. |
| `struct_dual_pivot` | 1 when a dual high/low pivot was confirmed. |
| `struct_raw_count_24` | Raw pivot confirmations over 24 candles. |
| `struct_trend_persistence_24` | Mean encoded structural trend over 24 candles. |

### ATR structural context (7)

| Feature | Description |
|---|---|
| `atr_structure_trend` | Latest published ATR structural trend encoding. |
| `atr_structure_confirmed_count` | Published ATR confirmed-swing count. |
| `atr_bars_since_swing` | Candles since the latest ATR swing confirmation. |
| `atr_structure_last_high`, `atr_structure_last_low` | Latest ATR swing prices from confirmation. |
| `atr_structure_dist_high_atr`, `atr_structure_dist_low_atr` | Distance to swings in ATR units. |

### Session / time of day (11)

`hour_sin`, `hour_cos`, `minute_of_day_sin`, `minute_of_day_cos`,
`day_of_week_sin`, `day_of_week_cos` and one-hot UTC session flags:
`session_asia` `[00, 07)`, `session_london` `[07, 12)`,
`session_overlap` `[12, 16)`, `session_new_york` `[16, 21)`,
`session_off_hours` `[21, 24)`.

### Data quality (1)

| Feature | Description |
|---|---|
| `gap_before_flag` | 1 when the previous source candle is separated by a timestamp gap. |

## 5. Leakage prevention

1. **Feature causality.** Every rolling statistic ends at the described candle.
   No feature is shifted backwards from the future.
2. **Pivot publication timing.** The existing pivot pipeline publishes a pivot on
   `i + right` (default `right = 2`). The feature builder uses only the published
   columns (`structural_published`, `struct_trend`, confirmed prices/classes), so
   an unconfirmed pivot is invisible.
3. **Future data only for labels.** High/low candles after the entry are read only
   inside `labels.py`, and only to determine barrier order.
4. **Chronological split.** The eligible labelled rows are ordered by time and cut
   into earliest 70% / next 15% / final 15%. No shuffling.
5. **Purge and embargo.** With `purge_bars = horizon + embargo`, the tail of each
   earlier block is removed and an embargo gap separates blocks. Assertions verify
   that no train label window reaches the validation start, and no validation
   label window reaches the test start.
6. **Train-only preprocessing.** Median imputation (and standardisation for the
   logistic baseline) live inside scikit-learn pipelines fitted on the training
   split only. The imputer never sees validation or test values.
7. **Train-only volatility cutoffs.** Regime thresholds are quantiles of the
   training ATR, then applied unchanged to validation and test.

## 6. Random Forest configuration

Baseline in `BONZO/training/configs/baseline_random_forest.json`:

| Parameter | Value |
|---|---|
| `n_estimators` | 300 |
| `max_depth` | 20 |
| `min_samples_split` | 100 |
| `min_samples_leaf` | 50 |
| `max_features` | `sqrt` |
| `bootstrap` | `true` |
| `max_samples` | 0.7 |
| `class_weight` | `balanced_subsample` |
| `criterion` | `gini` |
| `n_jobs` | -1 |
| preprocessing | median imputation |
| `random_state` | 42 |

The logistic baseline uses median imputation, standardisation, `C = 1.0`,
`lbfgs`, `max_iter = 2000`, `class_weight = balanced`.

`fit_model` refuses to train unless the training target contains exactly `BUY`
and `SELL`.

## 7. Evaluation

Validation and test each report:

- accuracy, macro F1, weighted F1, macro precision/recall;
- per-class precision, recall, F1 and support for `BUY` and `SELL`;
- confusion matrix with label order `[SELL, BUY]`;
- ROC-AUC and PR-AUC with `BUY` as the positive class;
- log loss, Brier score and probability calibration by bin with expected
  calibration error;
- the training-prior majority baseline;
- breakdowns by volatility regime (training quantiles), session and five
  chronological windows;
- Random Forest vs Logistic Regression comparison.

## 8. Training artefacts

Each experiment directory contains:

```
training_config.json
reproducibility.json          # versions, platform, input SHA-256 hashes
dataset_statistics.json
label_distribution.json
exclusion_statistics.json     # reasons overall and per split
feature_schema.json
split_statistics.json         # boundaries, purge/embargo, per-split ranges
model_metadata.json
feature_importance.csv
permutation_importance.csv
logistic_coefficients.csv
metrics/
  comparison_table.json
  validation_random_forest.json
  test_random_forest.json
  validation_logistic_regression.json
  test_logistic_regression.json
  validation_majority_baseline.json
  test_majority_baseline.json
calibration/
  calibration_report.json
models/
  random_forest.joblib
  logistic_regression.joblib
report.md
run_summary.json
training_log.txt
```

Model bundles include the fitted pipeline, exact feature name order, class
mapping, decision threshold and metadata. Loading rejects a bundle that does not
contain exactly `BUY` and `SELL`.

## 9. Inference

```python
from bonzo.training import load_model, build_features

model = load_model("BONZO/training/experiments/<id>/models/random_forest.joblib")
observations = build_features(causal_rows, feature_config)
probabilities = model.predict_proba(observations)
# columns: predicted_class, buy_probability, sell_probability
```

The input must contain exactly the trained feature columns. Missing or extra
columns raise instead of being silently reordered.

## 10. Running locally

From the repository root (`C:\Users\LordSK\Desktop\AI Trading\dukas`):

```powershell
# Full run using default processed artefacts
.\.venv\Scripts\python.exe BONZO/training/scripts/run_training.py

# Smoke run only (not a real result)
.\.venv\Scripts\python.exe BONZO/training/scripts/run_training.py `
  --config BONZO/training/configs/smoke_test.json --limit-rows 50000 `
  --skip-permutation
```

The CLI creates a new timestamped experiment directory under
`BONZO/training/experiments/` and refuses to overwrite a non-empty one.

## 11. Google Colab

1. Open `BONZO/training/BONZO_Training_Colab.ipynb` in Colab.
2. Run stages 1-4. They detect the CPU/GPU, clone the repository, install
   `BONZO/training/requirements-training.txt`, and import the package.
3. Upload the three parquet artefacts to `/content/data` (or mount Drive and set
   `BONZO_DATA_ROOT`):
   - `/content/data/xauusd_m5.parquet`
   - `/content/data/xauusd_m5_market_structure.parquet`
   - `/content/data/pivot_2l2r/pivot_structure.parquet`
4. Run stages 5-10 to validate config, dataset, features, labels and splits.
5. Run stage 11 for the full Random Forest experiment. Stages 12-15 inspect the
   logistic baseline, comparison table, calibration/regime/session stability,
   feature importance, saved model, inference and artefact archive.
6. The notebook asserts every critical precondition. It raises on missing files,
   non-binary targets, empty splits, missing artefacts or overlapping label
   windows rather than skipping the check.

`BONZO_PREVIEW_ROWS` (default `100000`) bounds the preview stages only.
`BONZO_LIMIT_ROWS` limits the real training run for smoke testing; any limited
run is explicitly printed as not a real result.

Memory notes: inputs are read column-wise with PyArrow, feature matrices are
converted to `float32` before concatenation, and the preview frame is released
before the full run. A full run still needs several GB of RAM because the
dataset is ~1.7 million candles.

## 12. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest BONZO/tests/test_training.py -q
.\.venv\Scripts\python.exe -m pytest BONZO/tests -q
```

The training tests use small synthetic frames and cover:

- config round-trip and validation;
- feature schema uniqueness, future-OHLCV causality and pivot publication timing;
- buy/sell barrier order, unresolved outcomes, same-candle ambiguity, gaps,
  missing ATR and truncated tails;
- exactly two target classes and exclusion accounting;
- chronological ordering, purge/embargo and label-window isolation;
- train-only imputation (no preprocessing leakage);
- Random Forest and Logistic Regression training, normalised probabilities;
- model serialisation, loading and prediction consistency;
- binary metric rejection of a neutral class, calibration, regimes and sessions;
- OHLCV validation failures;
- a complete end-to-end synthetic training run and all required artefacts.

No test reads the real dataset or performs an expensive training run.

## 13. Reproducibility and limitations

The experiment records Python/platform/package versions, every configuration
value, and SHA-256 hashes of the three input artefacts. Random Forest and
Logistic Regression use the configured random seed; feature generation is
deterministic given the inputs and config.

Limitations:

- `BUY` and `SELL` are statistical classes, not trade instructions.
- Ambiguous and unresolved observations are excluded, so the resolved sample is
  not a random sample of all candles.
- The model covers one instrument, one timeframe and the historical period in the
  supplied artefacts.
- Calibration and accuracy can drift across volatility regimes and sessions;
  always inspect the stability breakdowns.
- No transaction costs, slippage, position sizing or risk management are modelled.
  Strong classification metrics do not imply profitability.
