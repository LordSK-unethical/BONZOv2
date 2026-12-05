# BONZO Level 1 — Test report

**Result: 156 passed, 0 failed** (`tests/live`, mocked MT5, no real orders).

That is the **85-test baseline preserved unchanged** (spec §1 / §11) plus
**71 deployment-validation tests** added for this phase (spec §11). The 85
baseline tests are not modified; the new tests live in separate modules
(`test_startup`, `test_credentials`, `test_demo_execution`, `test_reconciliation`,
`test_recovery`, `test_resources`, `test_cli`).

Command:

```bash
cd "BONZO"
.venv-bonzo/bin/python -m pytest tests/live -q
```

Interpreter used for the run below: Python 3.14 with numpy 2.5.5, pandas 3.1.2,
scikit-learn 1.9.1, pytest 9.2.0, pyarrow. The live bot itself must run on
Python 3.13 (MetaTrader5 wheels), but the suite does not import MetaTrader5 — it
drives a mocked `MT5Interface`. **Mocked tests do not count as proof of actual
MT5 execution** (spec §11); real execution is proven only by the EC2 evidence in
[`bonzo_level1_ec2_acceptance_reports.md`](bonzo_level1_ec2_acceptance_reports.md).

---

## 1. Summary by module

### 1a. Baseline suite (85, preserved from the original implementation)

| Module | Tests | Passed | Focus |
|---|---:|---:|---|
| `test_data.py` | 9 | 9 | Candle ingestion, forming-candle exclusion, rolling window, gaps, reconnect |
| `test_features.py` | 9 | 9 | Schema, ordering, causality, **training parity** |
| `test_model.py` | 7 | 7 | Model load, 4 classes, probabilities, invalid features |
| `test_structure.py` | 10 | 10 | HH/HL/LH/LL, confirmation delay, leg, BOS, CHoCH, dedupe, prefix invariance |
| `test_fibonacci.py` | 9 | 9 | Bullish/bearish AOI, boundaries, invalid anchors, membership |
| `test_strategy.py` | 16 | 16 | 4 RF mappings, BOS/CHoCH, counter-trend ON/OFF, conflicts, AOI rejection |
| `test_execution.py` | 18 | 18 | Open/hold/reverse, failed close/open, dedupe, safeguards, reconciliation |
| `test_engine.py` | 7 | 7 | End-to-end cycle, one cycle per candle, recovery, seeding |
| **Subtotal** | **85** | **85** | |

### 1b. Deployment-validation suite added this phase (71)

| Module | Tests | Passed | Focus |
|---|---:|---:|---|
| `test_startup.py` | 12 | 12 | The 25-check startup validation; critical failure ⇒ trading disabled |
| `test_credentials.py` | 12 | 12 | Env-file parsing, `0600` enforcement, missing keys, password never logged |
| `test_demo_execution.py` | 21 | 21 | Gated demo order, live-account refusal, volume/margin, rejection/partial/ambiguous, dedupe, cleanup scoping |
| `test_reconciliation.py` | 13 | 13 | Signal/order/deal/position identifiers, ~10 states, halt-on-discrepancy, manual-position protection |
| `test_recovery.py` | 4 | 4 | Restart/reboot reconstruction of an open position before new execution |
| `test_resources.py` | 4 | 4 | RSS / peak-RSS / swap / CPU snapshot rendering |
| `test_cli.py` | 5 | 5 | CLI dispatch, exit codes, `--validate-only` alias, refusal paths |
| **Subtotal** | **71** | **71** | |

Runtime: ~22 s for the full 156-test suite.

---

## 2. Coverage against the spec §14 test requirements

### Data tests
- Correct candle ordering — `test_window_advances_preserving_order_and_bounds`
- No duplicate candles — `test_window_skips_duplicate_and_ignores_stale`,
  `test_window_raises_on_conflicting_duplicate`
- Incomplete candle exclusion — `test_fetch_completed_excludes_forming_candle`
- Rolling-window advancement — `test_window_advances_preserving_order_and_bounds`
- Timestamp-gap detection — `test_window_detects_timestamp_gap`
- Reconnection behaviour — `test_feed_reconnect_reseeds`,
  `test_recovery_reseeds_after_temporary_failure`

### Feature tests
- Exact schema — `test_feature_schema_matches_manifest_exactly`
- Exact ordering — `test_validate_row_rejects_reordered_index`
- Training/live parity — `test_parity_with_training_pipeline[1200000/1650000]`
- No future information — `test_no_future_information_changes_a_past_row`,
  `test_prefix_invariance_of_feature_rows`
- Insufficient-history handling — `test_schema_mismatch_is_rejected`,
  `test_validate_row_rejects_all_nan_row`

### Model tests
- Model loads — `test_model_loads_exact_feature_manifest`
- Four classes mapped — `test_class_mapping_is_the_four_structural_classes`
- Probabilities valid — `test_prediction_has_valid_classes_and_probabilities`
- Invalid features prevent inference — `test_invalid_feature_row_prevents_inference`
- No silent model substitution — `test_tampered_metadata_is_rejected`,
  `test_tampered_class_mapping_is_rejected`

### Structure tests
- HH/HL/LH/LL classification — `test_high_low_classification_sequence`
- Pivot confirmation delay — `test_pivot_is_unavailable_before_its_confirmation_bar`,
  `test_new_points_only_contain_pivots_confirmed_on_the_last_bar`
- Current leg tracking — `test_current_leg_follows_the_latest_confirmed_point`
- BOS — `test_bullish_bos_and_bearish_choch_detection`
- CHoCH — `test_bullish_bos_and_bearish_choch_detection`
- Duplicate-event prevention — `test_no_duplicate_events_on_repeated_breaks`
- Prefix invariance — `test_prefix_invariance_of_structure`
- Dual-pivot exclusion — `test_dual_pivot_rows_are_excluded`

### Fibonacci tests
- Bullish AOI — `test_bullish_aoi_uses_previous_hl_and_recent_hh`
- Bearish AOI — `test_bearish_aoi_uses_previous_lh_and_recent_ll`
- Boundary inclusion — `test_aoi_boundaries_are_inclusive`
- Invalid anchors — `test_missing_anchor_returns_none`,
  `test_non_positive_range_returns_none`
- Membership — `test_aoi_membership_for_bearish_direction`
- No future-pivot usage — `test_future_pivot_is_never_used_as_anchor`

### Strategy tests
- All four RF mappings — `test_rf_class_maps_to_exact_direction[*]`
- Bullish BOS/CHoCH — `test_bullish_bos_matches_rf_direction_no_conflict`
- Bearish BOS/CHoCH — `test_bearish_choch_conflicts_with_bullish_rf_and_blocks_entry`
- Counter-trend ON — `test_counter_trend_enabled_allows_hh_to_hl_sell`
- Counter-trend OFF — `test_counter_trend_disabled_rejects_hh_to_hl_sell`,
  `test_counter_trend_disabled_rejects_ll_to_lh_buy`,
  `test_counter_trend_disabled_keeps_aligned_classes_eligible`
- Signal conflicts — `test_bearish_choch_conflicts_with_bullish_rf_and_blocks_entry`,
  `test_conflicting_event_never_flips_a_sell_direction`
- AOI rejection — `test_aoi_rejection_when_price_outside_band`

### Execution tests (mocked MT5)
- Open BUY / SELL — `test_open_buy_when_flat`, `test_open_sell_when_flat`
- Hold BUY / SELL — `test_hold_buy_when_already_long`, `test_hold_sell_when_already_short`
- BUY→SELL reversal — `test_buy_to_sell_reversal`
- SELL→BUY reversal — `test_sell_to_buy_reversal`
- Failed close — `test_failed_close_aborts_reversal`
- Failed open — `test_failed_open_when_flat`,
  `test_reverse_open_failure_leaves_flat`
- Duplicate signal — `test_duplicate_signal_does_not_open_twice`
- Disconnection / fail-closed — `test_unverifiable_account_fails_closed`
- Position reconciliation — `test_reconcile_reflects_actual_positions`
- Unrelated position protection — `test_unrelated_position_is_never_touched`
- Demo-only enforcement — `test_demo_only_rejects_real_account`
- Safeguards — `test_trading_disabled_submits_nothing`, `test_spread_block`,
  `test_exposure_block`

---

## 2b. Deployment-validation coverage against the spec §11 test requirements

Every scenario the spec §11 asks for is covered (baseline tests in bold belong
to the preserved 85).

| §11 scenario | Test(s) |
|---|---|
| Startup validation failures | `test_startup.py::test_missing_config_fails`, `::test_terminal_init_failure_fails`, `::test_insufficient_history_fails` |
| Demo account verification | `test_startup.py::test_full_startup_validation_passes`, `test_demo_execution.py::test_confirmed_order_executes_and_is_confirmed` |
| Live account rejection | `test_startup.py::test_live_account_is_rejected`, `test_demo_execution.py::test_submit_refuses_live_account` |
| Broker server identity | `test_startup.py::test_broker_server_mismatch_fails` |
| Missing model artifacts | `test_startup.py::test_missing_model_artifact_fails` |
| Feature parity failure | `test_startup.py::test_feature_parity_failure_blocks_inference` |
| Invalid symbol | `test_startup.py::test_invalid_symbol_fails` |
| Missing quotes | `test_startup.py::test_missing_quote_fails` |
| Invalid volume | `test_demo_execution.py::test_invalid_volume_below_minimum`, `::test_invalid_volume_not_on_step`, `::test_invalid_volume_above_maximum`, `::test_validate_volume_unit` |
| Insufficient margin | `test_demo_execution.py::test_insufficient_margin_blocks_order` |
| Spread / market conditions | `test_demo_execution.py::test_widened_spread_blocks_order` |
| Order rejection | `test_demo_execution.py::test_rejected_order_is_recorded` |
| Partial execution | `test_demo_execution.py::test_partial_fill_still_confirms_position`, `::test_accepted_but_not_filled_creates_no_position` |
| Ambiguous execution timeout | `test_demo_execution.py::test_ambiguous_timeout_without_position_halts`, `::test_ambiguous_timeout_with_position_adopts_without_resend` |
| Duplicate submission prevention | `test_demo_execution.py::test_submit_refuses_when_store_halted`, `test_recovery.py::test_restart_does_not_resubmit_orders`, **`test_execution.py::test_duplicate_signal_does_not_open_twice`** |
| Position reconciliation | `test_reconciliation.py::test_matching_open_position_reconciles_clean`, `::test_bonzo_expected_position_missing_halts`, `::test_closing_deal_marks_record_closed` |
| Log reconciliation | `test_reconciliation.py::test_reconciliation_report_renders_discrepancy`, `::test_record_closed_but_terminal_still_open_disagrees` |
| Restart recovery | `test_recovery.py::test_restart_reconstructs_open_position`, `::test_restart_with_vanished_position_halts_and_blocks_orders`, `::test_restart_does_not_resubmit_orders`, `::test_open_record_state_survives_round_trip` |
| Unrelated / manual position protection | `test_reconciliation.py::test_untracked_bonzo_position_halts_but_is_untouched`, `::test_foreign_magic_position_is_ignored_and_untouched`, `test_demo_execution.py::test_cleanup_refuses_position_not_owned_by_test` |
| Test-position cleanup scoping | `test_demo_execution.py::test_cleanup_closes_only_the_test_position`, `::test_cleanup_refuses_unowned_record`, `::test_cleanup_reports_already_closed` |
| MT5 disconnection / reconnection | **`test_engine.py::test_recovery_reseeds_after_temporary_failure`**, **`test_data.py::test_feed_reconnect_reseeds`** |
| Resource usage benchmarks | `test_resources.py::test_process_rss_is_positive`, `::test_peak_rss_is_at_least_current_rss`, `::test_snapshot_reports_real_values`, `::test_snapshot_serialises_and_renders` |
| CLI gating / exit codes | `test_cli.py::test_demo_order_without_volume_refuses`, `::test_cleanup_without_record_id_refuses`, `::test_validate_only_alias_selects_validate` |

These are **unit/integration** tests against `MockMT5`. They are not proof of
actual MT5 execution (spec §11); that requires the EC2 evidence reports.

---

## 3. Bugs found and fixed during testing

The suite found two real defects, both fixed in source (spec §17: report
failures honestly):

1. **`strategy.SignalInterpretation.as_fields()` returned a key `"event"`**,
   which collided with `BonzoLogger.info(event, ...)`'s positional parameter
   (`TypeError: got multiple values for argument 'event'`) and would also have
   overwritten the JSONL `event` name. Renamed to `event_type`. Detected by
   `test_engine.py`.
2. **`RollingCandleWindow` referenced `self._logger` without ever setting it**,
   raising `AttributeError` during gap logging. Added an optional `logger`
   parameter and guarded the logging; `engine.build` now passes the logger.
   Detected by `test_data.py::test_window_detects_timestamp_gap`.

---

## 4. What these tests do **not** cover (honest scope)

- **No real orders were sent.** All execution tests use `MockMT5`. Live broker
  behaviour (requotes, partial fills, slippage beyond `deviation`, filling-mode
  rejections) is not exercised.
- The parity test compares the driving (last) row at two endpoints, not every
  row of the dataset.
- Forward-test readiness is **not** claimed here; see
  [`bonzo_level1_known_limitations.md`](bonzo_level1_known_limitations.md) and
  the demo deployment checks.

---

## 5. Acceptance-criteria mapping (spec final section)

| # | Criterion | Evidence |
|---|---|---|
| 1 | MT5 connects & retrieves completed candles | `test_data.py`, `test_engine.py` (mock); live path via `--validate-only` |
| 2 | Rolling data manager works | `test_data.py` (9) |
| 3 | Live features match training | `test_features.py::test_parity_with_training_pipeline` |
| 4 | RF loads & produces 4 classes | `test_model.py` |
| 5 | Leg + structural points causal | `test_structure.py` |
| 6 | BOS & CHoCH detection | `test_structure.py` |
| 7 | Fibonacci AOI calculations | `test_fibonacci.py` |
| 8 | Counter-trend ON/OFF | `test_strategy.py` |
| 9 | Final direction correct | `test_strategy.py` |
| 10 | Hold & reversal under mocked execution | `test_execution.py`, `test_engine.py` |
| 11 | Demo-only safeguards | `test_execution.py` |
| 12 | Logs explain every decision | Structured events emitted (see decision-flow doc) |
| 13 | Automated tests pass, failures reported | 156 passed (85 baseline + 71 new); defects above reported |
