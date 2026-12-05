# BONZO Level 1 — Feature parity report

**Scope:** prove that the live feature engine (`bonzo.live.features`) reproduces
the exact training-time preprocessing and the 72-feature manifest consumed by the
locked four-class Random Forest
(`bonzo_structural_leg_prediction_20261204T211843Z_42`), and document the one
warm-up-sensitive feature.

The live engine does **not** re-implement any formula. It calls the same
training builder `bonzo.structural.features.build_structural_features(frame,
raw_pivots, FeatureConfig)` used by the experiment, so parity is structural, not
coincidental.

---

## 1. What is reproduced

| Aspect | Source of truth | Live handling |
|---|---|---|
| Feature set & count | `models/training_metadata.json → feature_names` (72) | Asserted byte-for-byte: `LiveFeatureEngine.build` compares its output columns to the manifest and raises `FeatureSchemaError` on any difference |
| Feature order | `training_metadata.feature_names` | Preserved; a reordered row is rejected by `validate_row` |
| Feature families | structure 26, price 20, session 11, atr 10, atr_structure 4, quality 1 (= 72) | Produced by the training builder |
| Preprocessing (imputation) | sklearn `SimpleImputer(strategy="median", keep_empty_features=True)` inside the model `Pipeline` | Unchanged — the model bundle applies it; the live row is passed raw |
| Pivot definition | 2L/2R fractal, `PivotConfig(left=2, right=2, strict=True, equality_tolerance=0.0)`, `confirm_index = pivot_index + right` | Same detector (`PivotStreamDetector`) fed the same candles |
| ATR | Wilder, period 14; ATR swing engine (1.5×ATR reversal) | Same `atr_wilder` + `detect_swings_numpy` via `enrich_market_structure` |
| Missing values | NaN preserved (not filled by the live layer) | Preserved — the model's imputer handles them |
| Causal basis | only information available at the evaluated candle's close | No future candle is ever used |

---

## 2. Automated parity test

`tests/live/test_features.py::test_parity_with_training_pipeline` (parametrized):

For an endpoint `end ∈ {1_200_000, 1_650_000}`:

1. Load the market-structure parquet (OHLCV) for the window
   `[end − 8000, end)`.
2. Build live features via `LiveFeatureEngine.build(frame, compute_raw_pivots(frame))`.
3. Load the **stored** `structural_features.parquet` rows for the same window and
   take the last row (the training-time feature vector for that candle).
4. Compare all 72 features with `np.isclose(rtol=1e-6, atol=1e-8, equal_nan=True)`.

**Result: 0 mismatching features for both endpoints.** Because the stored file
was produced on the *full* history while the live engine sees only the window,
this comparison is a genuine full-history-vs-window parity test — not a
same-input tautology.

Related causality tests (all passing):

- `test_no_future_information_changes_a_past_row` — mutating candles after index
  `k` leaves row `k` unchanged (rtol/atol 1e-12).
- `test_prefix_invariance_of_feature_rows` — row `k` from `frame[:k+1]` equals
  row `k` from the full frame (rtol/atol 1e-12).
- `test_feature_schema_matches_manifest_exactly` — exactly 72 columns in manifest
  order.
- `test_schema_mismatch_is_rejected`, `test_validate_row_rejects_reordered_index`,
  `test_validate_row_rejects_all_nan_row`.

---

## 3. The one history-dependent feature (warm-up requirement)

`build_causal_state` computes:

```
causal_past_median_pivot_interval = expanding median of past pivot-confirmation
                                    intervals (min_periods=1), shifted by 1
causal_leg_age_vs_past_interval   = leg_age / causal_past_median_pivot_interval
```

This is the **only** feature whose value depends on history *before* the window:
it is an expanding median over all pivots seen so far. On the training run it
"sees" the entire dataset prior to the candle; on the live run it "sees" only the
warm-up buffer. The value therefore depends on how much history precedes the
evaluated candle.

Every other feature is bounded by a rolling window of at most 288 bars, except
the per-leg excursion cummax/cummin which resets at the leg origin — neither
depends on unbounded prior history.

### Measured convergence (reconnaissance)

Comparing live (window-only) against stored (full-history) features at three
endpoints with increasing warm-up buffers:

| Warm-up bars | Mismatching features |
|---|---|
| 800 | 1 (`causal_leg_age_vs_past_interval`, e.g. 0.5 vs 0.6667) |
| 1,600 | 1 (same feature) |
| 3,200 | 0 |
| 5,000 | 0 |
| 10,000 | 0 |
| 20,000 | 0 |
| 40,000 | 0 |
| 80,000 | 0 |

The expanding median stabilises once enough pivot-confirmation intervals have
accumulated; from ~3,200 bars onward it matches the full-history value at the
tested endpoints. The committed parity test uses a deliberately generous
warm-up of **8,000** bars.

### Decision

- **No feature, pivot definition, or preprocessing rule is changed to make this
  converge** — per spec §3, the model's features are preserved exactly.
- The engine exposes a **configurable warm-up** (`mt5.warmup_bars`), default
  **5,000** completed candles, which exceeds the measured ~3,200-bar threshold.
  `MT5Config` enforces `warmup_bars >= window_bars` (and `window_bars >= 800`).
- The warm-up buffer is used only to give the features enough prior history; the
  **inference window** is still `window_bars` (≥ 800) and the RF sees exactly the
  72 manifest features in manifest order.

---

## 4. Honest limitations

- Parity is asserted on the **last row** of each tested window (the row that
  drives inference) at two endpoints. It is not an exhaustive every-row sweep of
  the full dataset.
- The convergence figures in §3 come from a reconnaissance comparison; the
  committed automated test asserts exact parity at warm-up 8,000 for the two
  endpoints in §2.
- If a future instrument/timeframe has far fewer pivots per bar, the expansion
  threshold could grow; `warmup_bars` is configurable for that reason.
