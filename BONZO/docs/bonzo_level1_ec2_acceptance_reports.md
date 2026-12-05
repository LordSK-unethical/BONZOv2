# BONZO Level 1 — EC2 acceptance evidence reports

Fill-in evidence sheets for the five phases of the EC2 deployment-validation
work (spec §6–§13).  They pair with:

* [`bonzo_level1_ec2_deployment.md`](bonzo_level1_ec2_deployment.md) — the install
  procedure;
* [`bonzo_level1_ec2_benchmark.md`](bonzo_level1_ec2_benchmark.md) — the memory
  budget, swap policy and measurement commands;
* [`bonzo_level1_recovery_guide.md`](bonzo_level1_recovery_guide.md) — recovery
  and troubleshooting.

> **Honesty note.** Nothing in this file has been produced by an actual EC2 run.
> Every value is validated **locally** with `MockMT5` (see
> [`bonzo_level1_test_report.md`](bonzo_level1_test_report.md)); the tables below
> are the blanks the operator fills in on the instance.  A mocked pass is **not**
> proof of actual MT5 execution (spec §11).

Paths used throughout (from `deploy/deploy.env.example`):

```
PY=/opt/bonzo/.venv-live/bin/python
CFG=/opt/bonzo/BONZO/config/level1.ec2.json
ENV=/etc/bonzo/env
STATE=/var/lib/bonzo/state
OPS=/opt/bonzo/BONZO/deploy/bonzo-ops.sh
```

---

## Report 1 — Startup validation (Gate B, spec §6)

### Commands

```bash
$OPS validate
# or:
$PY -m bonzo validate --config "$CFG" --env-file "$ENV"
$PY -m bonzo --validate-only --config "$CFG" --env-file "$ENV"   # alias
# machine-readable:
$PY -m bonzo validate --config "$CFG" --env-file "$ENV" --json
```

`validate` is **non-destructive**: it never places an order.  Exit code **0**
only if every *critical* check passes; otherwise **2**.

### The 25 checks (in order; `*` = critical)

| # | Key | Title | Result | Evidence / note |
|---|---|---|---|---|
| 1 | `python_runtime`* | Python runtime started | | |
| 2 | `dependencies`* | Required deps import (numpy, pandas, sklearn, joblib, numba) | | |
| 3 | `config_loads`* | Configuration loads | | |
| 4 | `model_artifact`* | Required model artifact exists | | |
| 5 | `model_loads`* | Model + metadata load | | |
| 6 | `feature_schema`* | Feature schema matches training | | |
| 7 | `terminal_reachable`* | MT5 terminal reachable via Python | | |
| 8 | `mt5_connected`* | MT5 terminal connected to broker | | |
| 9 | `account_available`* | Account information available | | |
| 10 | `demo_account`* | Account confirmed as DEMO | | |
| 11 | `broker_server`* | Broker server identity validated | | |
| 12 | `symbol_tradable`* | XAUUSD selected and tradable | | |
| 13 | `market_data`* | Market data available (bid/ask) | | |
| 14 | `history_available`* | ≥ window_bars completed M5 candles | | |
| 15 | `candle_order`* | Candle timestamps valid and ordered | | |
| 16 | `no_forming_candle` | No incomplete candle included | | |
| 17 | `window_ready`* | Rolling candle window initialised | | |
| 18 | `feature_generation`* | Feature generation succeeds | | |
| 19 | `feature_parity`* | Feature parity checks pass | | |
| 20 | `inference`* | Random Forest inference succeeds | | |
| 21 | `structure`* | Structural interpretation executes | | |
| 22 | `fibonacci`* | Fibonacci AOI processing executes | | |
| 23 | `strategy`* | Strategy decision engine initialises | | |
| 24 | `safeguards`* | Execution safeguards active | | |
| 25 | `logging`* | Logging operational | | |

### Verdict

| Item | Value |
|---|---|
| `overall:` line | |
| Exit code | |
| Failing critical checks | |
| `SKIP` checks (and why) | |

**PASS gate:** item 1–25 all `PASS` and exit code 0.  A `SKIP` never counts as
a pass.  Any critical `FAIL` keeps trading disabled.

Paste also the raw Python↔terminal link check:

```bash
/opt/bonzo/BONZO/deploy/mt5-connection-test.sh
```

---

## Report 2 — Actual demo order execution (Gate C, spec §7)

### Commands (gated; never run automatically)

```bash
# place one explicitly confirmed demo order (no lot size is invented):
$PY -m bonzo demo-order --config "$CFG" --env-file "$ENV" --state-dir "$STATE" \
    --direction BUY --volume 0.01 --confirm-demo-order
# -> prints record_id=<id>; keep it for cleanup.

# investigate terminal state any time:
$PY -m bonzo reconcile --config "$CFG" --env-file "$ENV" --state-dir "$STATE"

# close ONLY the test position created above:
$PY -m bonzo cleanup --config "$CFG" --env-file "$ENV" --state-dir "$STATE" \
    --record-id <id> --confirm-cleanup
```

### Pre-flight facts returned by `demo-order` (copy from stdout)

| Fact | Value |
|---|---|
| login | |
| server | |
| trade_mode (must be demo) | |
| symbol | |
| spread_points (≤ `max_spread_points`) | |
| bid / ask | |
| volume (and min/max/step) | |
| filling_modes | |
| estimated_margin | |
| margin_free | |
| price sent | |

### Submission result

| Identifier | Value |
|---|---|
| `record_id` | |
| `signal_id` | |
| `retcode` | |
| `order_ticket` | |
| `deal_ticket` | |
| `position_id` | |
| symbol | |
| direction | |
| volume | |
| entry_price | |
| stage (`executed` / `rejected` / `accepted_not_filled` / `partial` / `uncertain`) | |
| MT5 `order_result` line (from the log) | |

**Rule:** a `retcode` of 10009 alone is not proof — the returned `position_id`
must be re-read from `positions_get()` and confirm the same ticket (spec §7).

### Cross-check against the MT5 mobile app

| Item shown on mobile | Matches EC2 record? |
|---|---|
| symbol XAUUSD | |
| direction | |
| volume | |
| open price | |
| ticket (if visible) | |

### Cleanup

| Item | Value |
|---|---|
| cleanup `stage` (`closed` / `already_closed` / `close_failed`) | |
| `close_order_ticket` | |
| `close_deal_ticket` | |
| `close_price` | |
| position absent from `positions_get()` afterwards | |

**PASS gate:** order executed, position retrieved and matched, no duplicate
order, cleanup closes only the test position; unrelated/manual positions
untouched.

---

## Report 3 — Position / log reconciliation (Gate D, spec §8)

### Commands

```bash
$PY -m bonzo reconcile --config "$CFG" --env-file "$ENV" --state-dir "$STATE"
$PY -m bonzo reconcile ... --json       # machine-readable
$PY -m bonzo status   --config "$CFG" --state-dir "$STATE"   # halt flag + open records
```

### Per-record comparison (one row per execution record)

| BONZO field | Terminal value | Match? |
|---|---|---|
| record_id | — | |
| signal_id | — | |
| order_ticket | (orders_get) | |
| deal_ticket | (deals) | |
| position_id | (positions_get) | |
| symbol | | |
| direction | | |
| volume | | |
| entry_price | | |
| execution timestamp | | |
| expected state | | |
| actual state | | |
| close order / deal (if closed) | | |

### States the reconciler distinguishes (must all be demonstrable)

| State constant | Meaning |
|---|---|
| `signal_generated` | signal produced, no order submitted |
| `order_rejected` | order submitted and rejected |
| `order_accepted_not_filled` | accepted (retcode 10008) but no fill |
| `partially_filled` | partial fill |
| `fully_executed` | retcode 10009 |
| `position_open` | open position confirmed at the terminal |
| `position_closed` | closed (closing deal found) |
| `position_changed_external` | BONZO expects an open position, MT5 shows none |
| `result_uncertain` | outcome unprovable — never resent |
| `terminal_log_disagree` | position exists but symbol/magic differ from the record |

### Deliberate discrepancy test

Create a controlled disagreement (e.g. open a manual position with the BONZO
magic, or close the test position out-of-band) and confirm:

| Check | Expected | Observed |
|---|---|---|
| `reconcile` exit code | 4 on discrepancy | |
| `result:` line | `DISCREPANCY` | |
| `status` → `halted` | true | |
| `halt_reason` recorded | | |
| new `demo-order` refused while halted (exit 3) | yes | |
| unrelated/manual position left untouched | yes | |
| no compensating position created | yes | |

**PASS gate:** logs match terminal; the persisted halt blocks new submissions;
a foreign-magic/manual position is reported but never touched.

---

## Report 4 — Restart recovery (Gate D, spec §8 §9)

### Scenario A — restart with a demo position open

```bash
# 1. place the test order (Report 2) and leave it open
# 2. drop the bot:  sudo systemctl stop bonzo.service
# 3. bring it back:  sudo systemctl start bonzo.service      (ExecStartPre re-validates)
# 4. reconcile:      $OPS reconcile
# 5. status:         $PY -m bonzo status --config "$CFG" --state-dir "$STATE"
```

| Check | Expected | Observed |
|---|---|---|
| `validate` passes on restart | yes | |
| open record reconstructed from the state store | yes | |
| `reconcile` matches BONZO vs terminal | MATCH | |
| **no new order placed by the restart** | yes | |
| pricing/volume/stops unchanged | yes | |

### Scenario B — position vanishes (closed outside BONZO)

| Check | Expected | Observed |
|---|---|---|
| `reconcile` reports `position_changed_external` | yes | |
| store halted | yes | |
| new order submission refused | yes | |
| no compensating position created | yes | |

### Scenario C — EC2 reboot

```bash
sudo reboot
# after it returns:
systemctl is-active bonzo-mt5.service bonzo.service
$OPS validate
$OPS reconcile
```

| Check | Value |
|---|---|
| both units active after reboot | |
| terminal auto-logged-in (no manual step) | |
| `validate` PASS | |
| open position reconstructed | |
| no order placed during/after reboot | |

**PASS gate:** a restart/reboot never implies permission to trade; state is
reconstructed from persisted records before any execution is allowed.

---

## Report 5 — Full-stack hardware feasibility (Gate E, spec §2 §13)

Follow the measurement procedure in
[`bonzo_level1_ec2_benchmark.md`](bonzo_level1_ec2_benchmark.md) §4 and paste the
completed tables here.

| Measurement | On EC2 (MiB) |
|---|---:|
| Idle Debian (services stopped) | |
| Wine `wineserver` only | |
| MT5 `terminal64.exe` idle | |
| BONZO Python RSS (steady) | |
| BONZO peak RSS (`VmHWM`) | |
| Xvfb | |
| **Whole-stack peak** (`free -m` used) | |
| Swap used at steady state | |

| Timing / CPU | On EC2 |
|---|---:|
| MT5 reachable after unit start (s) | |
| `validate` wall time (s) | |
| Cold start → first `cycle_status` (s) | |
| Inference latency, median of 20 (ms) | |
| Idle CPU % (whole instance) | |
| CPU % during feature+inference cycle | |

Soak checks (spec §2 §6 of the benchmark):

```bash
sudo journalctl -k --since '-24h' | grep -iE 'out of memory|oom-kill|killed process' || echo 'no OOM events'
vmstat 5 12
systemctl is-active bonzo-mt5.service bonzo.service
```

| Check | Result |
|---|---|
| OOM kills (multi-hour run) | |
| Sustained swapping (`si/so` ≈ 0) | |
| `cycle_status` still accumulating | |
| Instance type actually used | |

**PASS gate:** whole-stack peak stays within the budget with headroom, no OOM
kills, no sustained swapping, and MT5 + BONZO remain operational together.  If
not, report the measured bottleneck and the smallest instance change that keeps
the model and strategy byte-identical.

---

## Appendix — Gate A–E checklist

### Gate A — Headless installation
- [ ] Debian 13 install documented
- [ ] MT5 installed under Wine
- [ ] Wine configured (`win64` prefix, no Mono/Gecko)
- [ ] No full desktop environment
- [ ] Headless operation verified (Xvfb `:99`)
- [ ] Minimal display benchmarked
- [ ] Terminal survives SSH disconnect
- [ ] Terminal starts after EC2 reboot

### Gate B — Startup validation
- [ ] Python connects to MT5
- [ ] Account verified DEMO
- [ ] Broker server verified
- [ ] XAUUSD validation passes
- [ ] ≥ 800 completed candles
- [ ] Feature parity passes
- [ ] RF loads and inference succeeds
- [ ] All 25 checks PASS in `validate-only`

### Gate C — Actual demo execution
- [ ] Confirmed demo order submitted
- [ ] MT5 reports success
- [ ] Actual position retrieved
- [ ] Identifiers + details recorded
- [ ] No duplicate order
- [ ] Cleanup works safely

### Gate D — Reconciliation & recovery
- [ ] BONZO logs match MT5 order/deal/position
- [ ] Position state matches terminal
- [ ] Detects deliberate discrepancies
- [ ] Restart reconstructs an open position
- [ ] Unrelated positions untouched
- [ ] Reconciliation failure blocks execution

### Gate E — Hardware feasibility
- [ ] Runs on the specified instance
- [ ] Peak memory measured
- [ ] CPU behaviour measured
- [ ] No recurring OOM kills
- [ ] No sustained swapping
- [ ] Inference reliable
- [ ] MT5 + BONZO operational together
