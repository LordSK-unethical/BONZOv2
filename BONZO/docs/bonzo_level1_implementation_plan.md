# BONZO Level 1 — Implementation Plan

Status: **APPROVED — all behaviour-changing decisions resolved** (see §6); implemented and tested.

Scope: build a modular, testable Python MT5 trading bot that consumes the
existing four-class structural-leg Random Forest and turns structural
intelligence + Fibonacci AOI into BUY/SELL execution decisions.

This plan is written **after** the mandatory repository inspection (§0). It
reuses existing, tested code wherever possible and never retrains or overwrites
the locked experiment.

---

## 1. Discovered repository facts (verified, not invented)

| Item | Value (discovered) |
|---|---|
| Repo root | `/home/lordsk/AI Trading`, project `BONZO/`, branch `main` |
| Experiment | `BONZO/training/experiments/bonzo_structural_leg_prediction_20261204T211843Z_42` |
| Model artifact | `.../models/random_forest.joblib` (~376 MB, joblib bundle) |
| Bundle format | `bonzo-structural-leg-model-v1`; sklearn `Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", RandomForestClassifier)])` |
| Classes (order) | `HL_TO_HH`, `HH_TO_HL`, `LH_TO_LL`, `LL_TO_LH` |
| Class mapping | `LABEL_BY_ORIGIN = {HL:HL_TO_HH, HH:HH_TO_HL, LH:LH_TO_LL, LL:LL_TO_LH}` |
| Feature count | **72**, exact order in `.../models/training_metadata.json` → `feature_names` |
| Feature manifest | `.../models/feature_manifest.json` (name/family/description/causal_basis) |
| Class mapping file | `.../models/class_mapping.json` |
| Training config | `.../training_config.json` (FeatureConfig windows, RF params, pivot 2L/2R, tolerance 0.0) |
| Loader / wrapper | `bonzo.structural.model.StructuralLegModel` (rejects missing/extra features; validates 4 classes) |
| Feature builder | `bonzo.structural.features.build_structural_features(frame, raw_pivots, FeatureConfig)` → `(features, manifest)` |
| Market features | `_build_market_features` (price/vol/session/ATR/ATR-structure/quality) |
| Causal structural state | `bonzo.structural.labels.build_causal_state(frame, raw_pivots, StructuralLabelConfig)` |
| Pivot detector (batch) | `bonzo.pivot_structure.detector.detect_raw_pivots` |
| Pivot detector (causal, incremental) | `PivotStreamDetector.add_bar/add_frame`; `PivotConfig(left=2, right=2, strict=True, equality_tolerance=0.0)`; `confirm_index = pivot_index + right` |
| ATR | `bonzo.market_structure.atr.atr_wilder`, `ATRState`, `atr_stream` (wilderness period 14) |
| ATR swing structure | `bonzo.market_structure.swing_detection` (1.5×ATR reversal, publish on confirmation bar); `run_chunked` carries `ATRState` + `SwingState` **bit-identically** |
| Structure classes | `CLASS_HH=1, CLASS_HL=2, CLASS_LH=3, CLASS_LL=4, CLASS_EQH=5, CLASS_EQL=6` |
| Existing MT5 code | `xauusd_dataset/scripts/mt5_dump.py` only — a dataset dump. **No order_send / magic / position management anywhere.** |
| Runtime split | `MetaTrader5` wheels install **only on Python 3.13**; the training pipeline runs on Python 3.15. |
| Existing tests | `BONZO/tests/test_structural_leg.py` (16 tests) — no BOS/CHoCH, Fibonacci or MT5 tests. |

Data artifacts (read-only, reused): source OHLCV + ATR parquet + `raw_pivots.parquet`
(`BONZO/data/processed/market_structure/pivot_2l2r/raw_pivots.parquet`) are used
**only** by parity tests to replay historical windows against the live engine.

---

## 2. Module architecture

New live package under `BONZO/src/bonzo/live/` (each module independently testable):

```
live/
  config.py          Level1Config dataclasses + JSON load/validate (no credentials)
  mt5_interface.py   Thin MetaTrader5 abstraction (mockable); the ONLY place mt5 is imported
  data.py            MT5DataFeed + RollingCandleWindow (800-candle window, gap/dup checks, reconnect)
  features.py        LiveFeatureEngine — reproduces training features by CALLING build_structural_features
  inference.py       ModelRunner — wraps StructuralLegModel; class + probabilities; schema guard
  structure.py       StructureEngine — causal pivots, HH/HL/LH/LL, leg, BOS, CHoCH (deduped)
  fibonacci.py       FibonacciAOI — bullish/bearish anchors + AOI intervals (user-specified formulas)
  strategy.py        SignalInterpreter — RF/event mapping, counter-trend switch, conflict handling,
                     final direction, setup eligibility  (clearly isolated)
  execution.py       ExecutionEngine — masked position management, reversal truth table, safeguards
  logging_utils.py   Structured JSONL logging + readable console status
  engine.py          Orchestrator: one inference cycle per newly-completed candle
  __init__.py
```

Also:
- `BONZO/config/level1.example.json` — config template (symbol, timeframe, window, model paths, magic, lot, spread, deviation, max exposure, `allow_counter_trend=true`, `trading_enabled=false`, `demo_only=true`, logging level, warm-up, AOI price reference).
- `BONZO/scripts/run_bonzo_level1.py` — entry point.
- `BONZO/tests/live/` — test suite (§7).
- Docs (§8).

**Reuse rule:** the live feature engine MUST call `build_structural_features`
(and thus `_build_market_features` + `build_causal_state`) rather than
re-implement any formula. Where a *causal incremental* path is needed (pivots
and ATR swings), use `PivotStreamDetector` and a stateful wrapper over the
existing swing engine.

---

## 3. Component design

### 3.1 MT5 data (`mt5_interface.py`, `data.py`)
- `MT5Interface` Protocol: `initialize/terminal_info/account_info/symbol_info/symbol_select/copy_rates_from_pos/positions_get/order_send/orders_get/last_error/shutdown`. A `RealMT5` (imports `MetaTrader5`) and a `MockMT5` (tests) implement it.
- Startup: `initialize()` → `terminal_info().connected` → `account_info()` → `symbol_select("XAUUSD", True)` → `symbol_info()` tradeable check → retrieve `warmup_bars` (config, ≥800; default larger, see §5) of `TIMEFRAME_M5` via `copy_rates_from_pos`.
- `RollingCandleWindow`: holds completed candles only. MT5's last bar in `copy_rates_from_pos` is the **forming** bar → always dropped by comparing bar time to the current server time / by dropping the newest row. Keeps `window_bars` (≤800) for inference and a larger `warmup_bars` buffer for feature warm-up.
- On each new completed candle: append; detect `timestamp gap != 5min`; enforce strict chronological order; **ignore exact duplicate last bar**, raise on conflicting/out-of-order timestamps (mirrors `PivotStreamDetector`).
- Reconnect: on any `mt5` error, `shutdown()`→`initialize()`, re-validate symbol/account, refill the window, and resume **without reprocessing** already-processed candles (track last processed candle time).

### 3.2 Live feature engine (`features.py`)
- `LiveFeatureEngine.build(window_frame, raw_pivots) -> FeatureVector` calls `build_structural_features(frame, raw_pivots, FeatureConfig-from-training_config)` and takes the **last row**.
- The window frame must include the columns the builder requires: `timestamp, open, high, low, close, volume, atr_14, atr_trend, atr_swing_type, atr_swing_price`.
  - `atr_14`: `atr_wilder` on the window (parity-safe, documented warm-up).
  - `atr_trend/atr_swing_type/atr_swing_price`: produced by the existing ATR swing engine run over the warm-up buffer using the stateful/`run_chunked` path so published values are causal.
- `raw_pivots` for the window: produced by `PivotStreamDetector` fed the same candles (causal; `confirm_index = pivot_index + 2`).
- **Schema guard:** assert the produced columns equal `training_metadata.feature_names` exactly (order + set) before inference; else raise (no silent substitution).
- **Parity test:** replay a historical window from the parquet artifacts through the live engine and assert `np.allclose` against `build_structural_features` on the identical window (bit-parity to NaN-position).
- **Warm-up:** documented (§5). No feature is ever changed to accommodate warm-up.

### 3.3 Random Forest inference (`inference.py`)
- `ModelRunner.load(model_path)` → `StructuralLegModel.load` (validates format + 4 classes).
- Startup compatibility check: bundle `feature_names` == manifest from `training_metadata.json` == live schema.
- `predict(feature_vector)` → `{class, probabilities(4), confidence, timestamp}`; rejects NaN-only / schema-mismatched rows. Logs timestamp + confidence.

### 3.4 Structural intelligence (`structure.py`)
- Maintains, causally: the accepted alternating structural sequence from confirmed pivots (using the same classification codes as `structure_classifier`), the current leg, confirmed HH/HL/LH/LL with prices + confirm timestamps, and the raw causal pivot state.
- Never uses a pivot before `confirm_index`; never reuses future-confirmed info.
- **BOS/CHoCH:** implemented here (no existing impl). Definition **pending approval (§6, Q1)**. Proposed default: on a *completed* candle close, against the most recent confirmed opposite structural level, deduped by `(type, direction, broken_level, detection_candle)`; each event carries `{event_type, direction, broken_level, detect_candle, confirmed, timestamp}`.

### 3.5 Fibonacci AOI (`fibonacci.py`)
- Bullish: L = previous confirmed HL, H = most recent confirmed HH, R = H−L, `fib_50 = H − 0.50R`, `fib_618 = H − 0.618R`, AOI = `[fib_618, fib_50]`.
- Bearish: H = previous confirmed LH, L = most recent confirmed LL, R = H−L, `fib_50 = L + 0.50R`, `fib_618 = L + 0.618R`, AOI = `[fib_50, fib_618]`.
- Confirmed anchors only; recompute on new anchor; log anchors + boundaries + price + membership; return `None` (never fabricate) when anchors are missing/invalid.
- Membership price reference is configurable (§6, Q4).

### 3.6 Strategy interpretation (`strategy.py`) — isolated
- RF mapping (§7): HL_TO_HH→BUY, HH_TO_HL→SELL, LH_TO_LL→SELL, LL_TO_LH→BUY.
- Event mapping (§7): Bullish BOS/CHoCH→BUY; Bearish BOS/CHoCH→SELL.
- Counter-trend switch (Q from §6): `allow_counter_trend` gates **only** RF `HH_TO_HL`/`LL_TO_LH`; BOS/CHoCH are never gated by it (§8). Rejections logged.
- Separation kept explicit: **directional interpretation** (always BUY/SELL) vs **setup eligibility** (AOI + setup) vs **execution authorization** (safeguards). A rejected setup is never flipped to the opposite trade.
- Conflict cases documented + logged; resolution rule **pending approval (§6, Q2/Q3)**.

### 3.7 Execution (`execution.py`)
- Implements the §10 truth table exactly, using a configurable `magic` to select only this bot's positions.
- Flow per authorized decision: `positions_get(symbol)` → filter `magic` → if opposite: `order_send` close with retcode check → **verify closed** via re-query → `order_send` open → verify via re-query → reconcile. Never assume a successful Python call = executed order.
- Safeguards: lot, max spread, deviation/slippage, max exposure, `trading_enabled` switch, account/symbol validation, retcode validation, per-candle dedupe, demo-only enforcement (fail closed if `account_info().trade_mode` is not `ACCOUNT_TRADE_MODE_DEMO` unless `demo_only=false` is explicitly set).
- Every request and actual result logged.

### 3.8 Engine loop (`engine.py`)
- One cycle per newly-completed candle: ingest → features → RF → structure → AOI → strategy → execution → status. Dedupe by candle time. Graceful shutdown (`stop()`), startup validation, reconnect recovery.

---

## 4. Testing plan (`BONZO/tests/live/`, mocked MT5)

Data: ordering, no duplicates, forming-candle exclusion, rolling advancement, gap detection, reconnect.
Features: exact schema, exact order, training/live parity on identical windows, no-future-data, insufficient-history.
Model: loads, 4 classes mapped, probabilities valid & sum to 1, invalid features block inference.
Structure: HH/HL/LH/LL, confirmation delay, leg tracking, BOS, CHoCH, duplicate-event prevention, prefix invariance.
Fibonacci: bullish AOI, bearish AOI, boundary inclusion, invalid anchors, membership, no future pivots.
Strategy: 4 RF mappings, bullish/bearish BOS/CHoCH, counter-trend ON/OFF, conflicts, AOI rejection.
Execution (MockMT5, no real orders): open/hold/reverse BUY/SELL, failed close, failed open, duplicate signal, disconnection, reconciliation, unrelated-position protection, demo-only enforcement.

---

## 5. Warm-up / parity note (documented limitation)

`build_causal_state` computes `causal_past_median_pivot_interval` as an
**expanding median over the whole dataset history**, and
`causal_leg_age_vs_past_interval = leg_age / that median`. This feature is
therefore relative to the start of the buffer, not an absolute quantity.
Consequences, to be documented in the Feature Parity Report:

- On an **identical input window**, live output equals training output
  (the parity test asserts this).
- Against the training run's *full-history* value, the live value is a bounded
  approximation whose error shrinks as the warm-up buffer grows.
- We implement a **configurable warm-up** (`warmup_bars`, default > 800, e.g.
  5000 completed candles) so the expanding median converges, **without changing
  the model or any feature definition**.

No other feature is history-dependent beyond its stated rolling window (max
288), except the per-leg excursion cummax/cummin which resets at the leg origin.

---

## 6. Missing / ambiguous information — RESOLVED

The spec says to flag behaviour-changing ambiguities rather than guess. All four
were approved by the user:

1. **BOS/CHoCH definitions** → *2L/2R completed-close break.* On a completed
   candle close, against the most recent **confirmed** opposite structural level
   from the 2L/2R fractal sequence. BOS = break **with** the prevailing
   structure (close above the last confirmed high in a bullish structure / below
   the last confirmed low in a bearish structure). CHoCH = break **against** it
   (close above the last confirmed (lower) high in a bearish structure → bullish
   CHoCH; close below the last confirmed (higher) low in a bullish structure →
   bearish CHoCH). Deduped per `(event_type, direction, level_id, detect_candle)`.
2. **Signal conflict resolution** → *RF primary; no conflict allowed.* The RF
   class sets the direction. BOS/CHoCH may only confirm it. If an active
   BOS/CHoCH opposes the RF direction the cycle is a no-trade rejection (logged),
   never flipped to the opposite side.
3. **Entry trigger / setup** → *new confirmed pivot.* A newly confirmed
   structural pivot arms a setup; the AOI is evaluated on that candle. Inference
   still runs every candle for logging and position management.
4. **Fibonacci AOI membership price reference** → *completed-candle close* by
   default, configurable (`aoi_price_reference`).

Additional approved decision:

5. **Counter-trend setup / AOI** → *setup point = RF-class origin; AOI follows
   the trade direction.* The setup pivot is the newly confirmed pivot whose class
   matches the RF class origin (`ORIGIN_BY_LABEL[rf_class]`). AOI anchors use the
   §6 formulas verbatim per trade direction: bullish setups use
   `L = previous confirmed HL`, `H = most recent confirmed HH`; bearish setups use
   `H = previous confirmed LH`, `L = most recent confirmed LL`. All four RF
   origins (HL_TO_HH, LL_TO_LH, HH_TO_HL, LH_TO_LL) are therefore tradeable,
   subject to the counter-trend switch.

Non-blocking technical decisions already fixed (documented, not user input):
- Live bot runs on **Python 3.13** (MetaTrader5 constraint); training/tests on 3.15.
- Counter-trend switch gates **only** RF `HH_TO_HL`/`LL_TO_LH`; never BOS/CHoCH.
- Warm-up default > 800 candles (`warmup_bars`), configurable.
- No credentials in config; MT5 terminal handles login.

---

## 7. Deliverables (spec §16)

Bot source + modular architecture; config template; dependency update
(add `MetaTrader5` under a `live` extra, pinned to the 3.13 path); unit +
integration tests; README (install/setup); MT5 terminal setup doc; demo-account
deployment doc; strategy decision-flow doc; feature parity report; test report;
known limitations & unresolved strategy decisions.

Preserved untouched: the RF model, all experiment artifacts, the dataset, and
all Phase-1/2 reports.
