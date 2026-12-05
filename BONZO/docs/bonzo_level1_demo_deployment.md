# BONZO Level 1 — Demo-account deployment guide

This guide describes running BONZO Level 1 on **demo accounts** for forward
testing. Live trading is intentionally gated (see §4).

---

## 1. Prerequisites

1. A MetaTrader 5 terminal set up per
   [`bonzo_level1_mt5_setup.md`](bonzo_level1_mt5_setup.md), logged in to a
   **demo** account with XAUUSD available and algorithmic trading enabled.
2. BONZO installed with the `live` extra on the **live** interpreter (3.13).
3. A configuration file derived from
   [`config/level1.example.json`](../config/level1.example.json).

---

## 2. Per-instance configuration

Create one config per demo instance so they never share state:

```bash
cp BONZO/config/level1.example.json BONZO/config/level1.demo1.json
```

Set, at minimum, distinct values for:

| Field | Example | Why |
|---|---|---|
| `mt5.magic` | `20261205`, `20261206`, … | Isolates this instance's positions |
| `logging.log_dir` | `BONZO/logs/level1-demo1` | Separate log files |
| `mt5.symbol` | broker's exact name | Must match the terminal |
| `mt5.lot` | `0.01` | Operator's choice; no default is "optimal" |
| `mt5.max_spread_points` | broker-appropriate | Blocks entries during wide spreads |

Keep `mt5.demo_only = true` for the whole forward test.

---

## 3. Startup validation

```bash
python BONZO/scripts/run_bonzo_level1.py \
  --config BONZO/config/level1.demo1.json --validate-only
```

`--validate-only` performs, in order:

1. Connect to the running terminal; verify terminal `connected == True`.
2. Read account info; verify the symbol exists and is tradeable.
3. Seed the rolling window with `warmup_bars` completed candles (forming candle
   excluded).
4. Build the live features for the latest completed candle and check they match
   the model's 72-feature manifest exactly.
5. Run one inference to prove the model loads and returns a structural class.

It exits **0** only if all of the above succeed, and it **never starts trading**
or sends an order. Fix any error before continuing.

---

## 4. Enabling trading (demo)

Trading is disabled and demo-only by default. To let the bot actually place demo
orders, edit the instance config:

```json
"mt5": {
  "trading_enabled": true,
  "demo_only": true
}
```

`trading_enabled` is the master switch; `demo_only` still refuses any account
whose `trade_mode` is not `ACCOUNT_TRADE_MODE_DEMO`. Keep `demo_only=true`. Only
set `demo_only=false` when you are deliberately moving to a non-demo account and
understand the risk.

On startup the engine calls `ExecutionEngine.validate_account(...)`, which
**raises** if `demo_only` is set and the account is not demo — the bot fails
closed rather than silently trading the wrong account.

---

## 5. Running

```bash
python BONZO/scripts/run_bonzo_level1.py --config BONZO/config/level1.demo1.json
```

Behavior:

- One cycle per **newly completed** M5 candle; the forming candle is never used.
- Each cycle is written to the configured log directory (JSONL) and, optionally,
  to the console.
- `SIGINT` / `SIGTERM` (Ctrl-C) triggers a clean shutdown: `engine.stop()` ends
  the loop and `engine.shutdown()` closes the MT5 connection.
- On a temporary terminal disconnection the loop logs `cycle_error`, waits
  `reconnect_seconds`, calls `reconnect()`, re-seeds the window, and resumes
  **without reprocessing** already-handled candles
  (`max_reconnect_attempts = 0` means retry indefinitely).

### Running as a background service

Wrap the entry point in your process manager of choice (Windows Task Scheduler,
NSSM, `systemd` under Wine, `supervisor`, …). Provide the config path, capture
stdout, and rely on SIGINT/SIGTERM for shutdown.

---

## 6. What a healthy run looks like

Log events you should expect (JSONL, one object per line):

- `window_seeded` — window filled at startup.
- `startup_validation_ok` — schema + model verified.
- `engine_started` — loop running.
- `cycle_status` — one per completed candle, with RF class, AOI, direction,
  eligibility, position, action.
- `signal_interpretation` — the full strategy interpretation.
- `order_result` — every order request and its actual MT5 result.
- `engine_stopped` — on shutdown.

See [`bonzo_level1_strategy_decision_flow.md`](bonzo_level1_strategy_decision_flow.md)
for how to read a cycle.

---

## 7. Acceptance before calling a forward test "started"

Per the Level 1 acceptance criteria, do **not** treat a running process as a
successful deployment. Confirm, on the demo account:

- `--validate-only` exits 0,
- the feature-parity checks pass (see the parity report),
- at least one full entry is observed and logged with its MT5 `order_result`,
- the position state in the log matches the terminal's Positions tab,
- a reversal (close then open opposite) appears correctly in the log when the RF
  direction flips.
