# BONZO Level 1 — Strategy decision flow

This document describes, step by step, how one completed M5 candle is turned
into a decision. It is the authoritative description of the strategy layer; the
implementation lives in `src/bonzo/live/strategy.py` (signal interpretation) and
`src/bonzo/live/execution.py` (authorization + order handling).

The strategy keeps **three concepts strictly separate** (spec §9):

| Concept | Where | Meaning |
|---|---|---|
| **Directional interpretation** | `strategy.py` | Always exactly `BUY` or `SELL`. Set *solely* by the Random Forest class. |
| **Setup eligibility** | `strategy.py` | Whether this cycle's direction is a valid, tradeable setup (setup pivot armed + AOI + no conflict/counter-trend rejection). |
| **Execution authorization** | `execution.py` | Whether the safeguards allow an order (trading switch, demo mode, spread, exposure). |

A rejected setup is **never** flipped into the opposite trade.

---

## 1. Per-cycle flow

```
completed candle
  -> compute 2L/2R raw pivots (causal)             structure.compute_raw_pivots
  -> structural state (points, leg, trend, BOS/CHoCH)  StructureAnalyzer.analyze
  -> 72-feature row (schema-checked)               LiveFeatureEngine
  -> RF class + probabilities                      ModelRunner.predict_row
  -> resolve AOI membership price                  engine._resolve_price
  -> interpret (direction + eligibility)           SignalInterpreter.interpret
  -> authorize + act                               ExecutionEngine.execute
  -> status log (why hold/open/reverse/reject)     engine._build_status
```

Only **newly completed** candles are processed, exactly once, and the forming
candle is never used.

---

## 2. Directional interpretation (RF is primary)

The Random Forest predicts one of four **structural classes**. Each maps to a
direction (spec §7, verbatim):

| RF structural class | Direction |
|---|---|
| `HL_TO_HH` | **BUY** |
| `HH_TO_HL` | **SELL** |
| `LH_TO_LL` | **SELL** |
| `LL_TO_LH` | **BUY** |

The direction is `DIRECTION_BY_CLASS[rf_class]`. Nothing else sets the
direction — structural events never flip it.

---

## 3. Structural events (BOS / CHoCH)

On each completed candle close, `StructureAnalyzer` compares the close against
the most recent confirmed structural level:

- **BOS** — close beyond the last confirmed level **with** the prevailing
  trend (continuation).
- **CHoCH** — the same break **against** the prevailing trend (reversal).

Event → direction (spec §7):

| Event | Direction |
|---|---|
| Bullish BOS / CHoCH | BUY |
| Bearish BOS / CHoCH | SELL |

Only events detected **on the candle being evaluated** are "active"
(`dest = current evaluation index`); stale events never block later cycles.
Events are emitted once per `(direction, broken level id)` so a single break is
not regenerated on every subsequent candle.

---

## 4. Signal-conflict rule (approved: *RF primary, no conflict allowed*)

If an active BOS/CHoCH points the **opposite** way to the RF direction, the
cycle is a **no-trade rejection**. The direction is **not** flipped.

- Logged as `signal_conflict` (warning) and `reject_reason = "signal_conflict"`.
- This is the only conflict resolution — no hidden priority hierarchy.

*(This is the flagged ambiguity the spec asked us not to decide silently; the
user approved "RF primary; no conflict allowed".)*

---

## 5. Counter-trend switch

`allow_counter_trend` (config, **default `true`**) gates **only** the two
counter-trend RF classes:

| RF class | Direction | `allow_counter_trend = true` | `allow_counter_trend = false` |
|---|---|---|---|
| `HL_TO_HH` | BUY | allowed | **allowed** |
| `LH_TO_LL` | SELL | allowed | **allowed** |
| `HH_TO_HL` | SELL | allowed | **rejected** |
| `LL_TO_LH` | BUY | allowed | **rejected** |

Rejections are logged (`counter_trend_rejected`) with
`reject_reason = "counter_trend_disabled"`.

**BOS/CHoCH are never gated by this switch**, even though they are reversal
events. The switch applies only to the RF classes listed above.

---

## 6. Setup and Fibonacci AOI

A direction becomes *eligible* only when a **new confirmed setup pivot** armed on
this candle and the Fibonacci AOI validates the price location.

### Setup point

The setup pivot is the newly confirmed pivot whose class matches the RF class
**origin** (`ORIGIN_BY_LABEL[rf_class]`): e.g. `HL_TO_HH` → a new **HL**;
`HH_TO_HL` → a new **HH**; `LH_TO_LL` → a new **LH**; `LL_TO_LH` → a new **LL**.
Inference still runs every candle for logging and position management, but only a
candle that confirms the matching setup pivot can be eligible.

### Bullish AOI (BUY)

```
L = previous confirmed HL price       (lower anchor, confirm_index < setup)
H = most recent confirmed HH price    (upper anchor, confirm_index <= setup)
R = H - L
fib_50  = H - 0.50  * R
fib_618 = H - 0.618 * R
AOI     = [fib_618, fib_50]
```

### Bearish AOI (SELL)

```
H = previous confirmed LH price       (upper anchor, confirm_index < setup)
L = most recent confirmed LL price    (lower anchor, confirm_index <= setup)
R = H - L
fib_50  = L + 0.50  * R
fib_618 = L + 0.618 * R
AOI     = [fib_50, fib_618]
```

Both AOI boundaries are **inclusive**. The AOI is recomputed whenever a new
valid anchor is confirmed, and is never fabricated: if an anchor is missing or
the range is non-positive, `compute` returns `None` and the cycle is rejected
with `reject_reason = "aoi_unavailable"`.

### AOI membership price reference

The price tested for AOI membership is configurable via
`mt5.aoi_price_reference`:

- `completed_close` (default) — the close of the just-completed candle.
- `live` — the current executable tick: `ask` for a BUY direction, `bid` for a
  SELL direction. If no tick is available it falls back to the completed close
  (`price_reference = "completed_close(fallback)"`).

Do not mix references within a run; the reference used is logged as
`price_reference` every cycle.

---

## 7. Eligibility ladder (in priority order)

The interpreter evaluates rejections in this order; the first that applies sets
`reject_reason` and the setup is **not** eligible:

1. `counter_trend_disabled` — counter-trend class and the switch is off.
2. `signal_conflict` — an active BOS/CHoCH opposes the RF direction.
3. `no_new_setup_pivot` — no matching setup pivot was confirmed on this candle.
4. `aoi_unavailable` — required anchors missing / non-positive range.
5. `aoi_reject` — price is outside the AOI band.

If none apply → `eligible = True`. The direction is still logged every cycle
regardless of eligibility.

---

## 8. Execution authorization (separate from eligibility)

`ExecutionEngine.execute` is called with the interpretation and decides whether
to act. Gate order:

1. `trading_enabled` false → `action="disabled"` (nothing sent).
2. Account info unavailable → `blocked_demo` / `account_unavailable`
   (fail closed). `demo_only` set and account is not demo →
   `blocked_demo` / `not_demo_account`.
3. `interpretation.eligible` false → `action="no_action"` with the
   `reject_reason` — **a rejected setup never becomes an order, and never the
   opposite side**.
4. Market data unavailable → `no_action` / `market_data_unavailable`.
5. Spread `(ask-bid)/point > max_spread_points` → `spread_block`.
6. Open positions for this symbol+magic `> max_open_positions` →
   `exposure_block`.
7. Otherwise apply the truth table (§9).

---

## 9. Position management truth table

| Existing bot position | Final decision | Action |
|---|---|---|
| No position | BUY | Open BUY |
| No position | SELL | Open SELL |
| BUY | BUY | Hold BUY |
| BUY | SELL | Close BUY, then Open SELL |
| SELL | SELL | Hold SELL |
| SELL | BUY | Close SELL, then Open BUY |

Only positions matching this instance's configured `magic` **and** symbol are
managed; unrelated manual positions are never touched. An open is verified by
re-querying positions after `order_send` (otherwise `open_failed`); a close is
verified by confirming the ticket is gone before the reverse order is submitted
(otherwise `close_failed`, and the reverse open is aborted). All results carry
the MT5 return code.

---

## 10. Reading one cycle in the logs

The `cycle_status` event contains enough to explain any outcome:

| Field | Meaning |
|---|---|
| `candle_time`, `close` | The evaluated completed candle |
| `rf_class`, `confidence` | Random Forest structural class + confidence |
| `leg` | Current directional leg (BUY/SELL/NONE) |
| `last_pivot` | Most recent confirmed structural point `KIND@price#confirm_index` |
| `bos_choch` | Active event on this candle, if any |
| `fib_aoi` | `[lower,upper]` band, if computed |
| `final_direction` | Directional interpretation (BUY/SELL) |
| `eligible` | Setup eligibility |
| `reject_reason` | Why it was not eligible, if not |
| `price`, `price_reference` | AOI membership price and its reference |
| `position` | Current bot position side (FLAT/BUY/SELL) |
| `action` | Execution action (open/hold/reverse/…) |
| `notes` | Execution reason, incl. MT5 retcodes |

If the bot **held**, `action="hold"` plus the matching `position` explains it.
If it **opened/reversed**, `order_result` entries record each MT5 request and its
actual retcode. If it **rejected**, `eligible=false` + `reject_reason` (and the
corresponding warning event) explain it.
