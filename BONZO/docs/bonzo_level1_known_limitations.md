# BONZO Level 1 — Known limitations & unresolved strategy decisions

This document is deliberately frank. Per the spec, behaviour-changing
ambiguities are **flagged, not guessed**. Everything below is either a resolved
decision (with a record) or an open item the operator must decide.

---

## 1. Not forward-test-ready (by definition of the spec)

Passing the automated suite does **not** mean the bot is ready for forward
testing. The Level 1 acceptance criteria require, in addition:

- a successful live `--validate-only` against a real demo terminal,
- an observed, logged demo entry with its MT5 `order_result`,
- position state in the log reconciling with the terminal,
- an observed reversal (close-then-open) in the log.

Until those are demonstrated on a demo account, treat the bot as
**implementation-complete but not yet validated live**.

---

## 2. Platform / runtime limitations

| Limitation | Detail |
|---|---|
| **Live Python version pinned to 3.13** | The `MetaTrader5` PyPI package ships wheels for 3.13 only. The live bot must run on 3.13. Tests/training run elsewhere. |
| **Windows/Wine required for live** | The terminal and its Python bridge are Windows-native. Linux/macOS requires Wine + a bridge (`mt5linux`) wired into `MT5Interface`; not exercised by automated tests. |
| **`RealMT5` not covered by automated tests** | All execution tests use `MockMT5`. Real broker behaviours (requotes, partial fills, slippage beyond `deviation_points`, unsupported filling modes) are not exercised. |

---

## 3. Strategy limitations and open decisions

### 3.1 Stop-loss / take-profit are intentionally absent — **operator decision required**

The strategy in the spec is **reversal-based** (spec §10): positions are closed
only when the final direction flips to the opposite side. The spec explicitly
says *do not invent a supposedly optimal stop-loss or take-profit*. Therefore no
SL/TP is set, and no risk percentage is assumed.

**Open item:** the operator must decide whether to add a protective stop-loss /
take-profit and a maximum risk per trade. Neither is configured today. Until
decided, a position can remain open indefinitely until a reversal signal occurs.

### 3.2 Signal-conflict rule — **resolved**

Active BOS/CHoCH pointing opposite to the RF direction ⇒ **no-trade** (RF is
primary; the direction is never flipped). Logged as `signal_conflict`. This was
the flagged ambiguity; the user approved "RF primary, no conflict allowed".

### 3.3 BOS/CHoCH are confirmatory, not standalone triggers — **interpretation**

BOS/CHoCH provide a direction and can **block** a cycle (conflict), but they do
**not** by themselves open a trade. An entry additionally requires a newly
confirmed **setup pivot** matching the RF class origin and an AOI-validated
price. This follows the approved decisions (entry trigger = new confirmed pivot;
setup = RF-class origin). If the intent is for a bare BOS/CHoCH to open a trade,
that would be a behaviour change and must be approved.

### 3.4 AOI membership price reference — **configurable, default chosen**

`mt5.aoi_price_reference` defaults to `completed_close`. `live` (ask for BUY /
bid for SELL) is available and falls back to the completed close when no tick
exists. The chosen reference is logged every cycle; do not mix references within
a run.

### 3.5 Counter-trend setup/AOI origin — **resolved**

Setup point = the newly confirmed pivot whose class equals the RF class origin;
the AOI follows the trade direction using the spec formulas verbatim. So all four
RF origins are tradeable, gated only by the counter-trend switch (which gates
*only* `HH_TO_HL` and `LL_TO_LH`; never BOS/CHoCH).

---

## 4. Feature-engineering limitation (warm-up)

`causal_leg_age_vs_past_interval` is an **expanding median** over past
pivot-confirmation intervals and therefore depends on history before the current
window. On a finite live buffer it is a bounded approximation of the
full-history training value. It converges from ~3,200 completed candles in the
tested data; the default `warmup_bars = 5000`. No feature definition is changed.
See [`bonzo_level1_feature_parity_report.md`](bonzo_level1_feature_parity_report.md).

---

## 5. Operational limitations

- **Single position** — `max_open_positions = 1`. The strategy is a single-
  position reversal model; no scaling in/out or pyramiding.
- **Single symbol** — one `mt5.symbol` per instance.
- **One terminal per process** — `mt5.initialize` attaches to one terminal;
  multiple terminals require separate processes/environments.
- **Gaps are logged, not filled** — a missing candle is detected and logged; the
  bot does not synthesise bars.
- **Bar-step assumption** — 5-minute grid (`expected_bar_minutes = 5.0`;
  `EXPECTED_STEP_SECONDS = 300`) is assumed for gap detection.
- **No external alerting** — logs are local files + console; no email/webhook.
- **Model quality vs trading quality** — the RF's ~0.90 test accuracy is
  *structural-state* accuracy, **not** a trading win-rate or expectancy. No
  backtest of realised P&L has been produced.

---

## 6. Preserved (untouched) artifacts

Nothing in Level 1 retrains or rewrites: the Random Forest, the experiment
directory `bonzo_structural_leg_prediction_20261204T211843Z_42`, the historical
dataset, and all Phase-1/2 reports are read-only inputs.

---

## 7. Headless EC2 deployment limitations (this phase)

These are honest gaps in the **deployment/validation tooling**; none of them
changes strategy behaviour.

| Item | Detail |
|---|---|
| **Unverified on EC2** | The Wine + MT5 install and every brokered step (`validate`, `demo-order`, `cleanup`, `reconcile`) are written from the official MetaTrader 5 documentation but have **not** been executed on a real EC2 host here. The resource measurements cover the **BONZO process only**; Wine/MT5/Xvfb are `[ES]` estimates until measured on the instance ([`bonzo_level1_ec2_benchmark.md`](bonzo_level1_ec2_benchmark.md)). |
| **`RealMT5` not exercised by tests** | All automated execution tests use `MockMT5`. The real Wine-hosted terminal path (`initialize(path=…, login=…, password=…, server=…)`) is only proved by `deploy/mt5-connection-test.sh` on EC2. |
| **No `portable` support in `RealMT5`** | MT5's Python `initialize(..., portable=True)` kwarg is not surfaced by `RealMT5`; the launcher therefore runs the terminal in default (main) mode rather than `/portable`. If a future change needs portable mode, `RealMT5.initialize` must pass the flag. |
| **Engine executions not persisted to the state store** | The durable `ExecutionStateStore` is written by the gated `demo-order` / `cleanup` tooling; the live engine (`run`) logs `order_result` events but does not yet append execution records to the store. Because this phase runs with `trading_enabled=false` (autonomous trading disabled), the engine's order flow is not exercised. Continuously reconciling **engine** executions against the terminal is a follow-up before any autonomous trading is enabled. |
| **Auto-login / algo trading via INI** | Achieved through the terminal startup INI (`[Common]`, `[Experts] AllowLiveTrading=1`) read by the `/config:` switch. Brokers that require **extended (certificate) authentication** need an extra `CertPassword`/certificate placement step not covered here. |
| **Headless display is required** | MT5 is a GUI process and will not run with no X display. A private Xvfb is used; a full desktop is not required, but a display is. |
| **2 GiB is rejected** | The complete stack does not fit reliably in `t3.small` (2 GiB); `t3.medium` (4 GiB) is the smallest practical instance. Swap is an OOM backstop only. |
| **Halt flag is deliberate** | A reconciliation discrepancy halts new submissions and the halt is persisted across restarts; clearing it requires an operator decision (`store.clear_halt()`), never an automatic retry. |
