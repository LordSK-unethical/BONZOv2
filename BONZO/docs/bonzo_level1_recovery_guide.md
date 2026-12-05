# BONZO Level 1 — operations, recovery & troubleshooting

Practical runbook for the EC2 deployment (spec §8, §9, §10).  Pairs with
[`bonzo_level1_ec2_deployment.md`](bonzo_level1_ec2_deployment.md).

---

## 1. Service topology

| Unit | What it runs | Ordering |
|---|---|---|
| `bonzo-mt5.service` | `deploy/mt5-launch.sh` → Xvfb + `wine terminal64.exe /config:…` | starts first |
| `bonzo.service` | `python -m bonzo run` | `Requires=`/`After=` the MT5 unit |
| `bonzo-reconcile.service` | `python -m bonzo reconcile` (oneshot) | `Requires=` the MT5 unit |
| `bonzo-reconcile.timer` | fires `bonzo-reconcile.service` every 5 min | — |

**Invariant:** the bot never trades without the terminal, and a restart is never
permission to trade.  `bonzo.service` re-runs full validation in `ExecStartPre`;
if it fails the bot does not start.

---

## 2. Everyday operations

```bash
OPS=/opt/bonzo/BONZO/deploy/bonzo-ops.sh
$OPS status                 # both units + BONZO state store summary
$OPS validate               # 25-check startup validation (never places an order)
$OPS reconcile              # compare BONZO records vs the terminal
$OPS resources              # RSS / swap / CPU snapshot + top processes
$OPS logs bonzo-mt5.service # journal tail
sudo systemctl start|stop bonzo.service
sudo systemctl start|stop bonzo-mt5.service
```

Structured logs:

* BONZO JSONL: `/opt/bonzo/BONZO/logs/level1/bonzo_level1.jsonl` (configurable;
  path is `BONZO/logs/level1` relative to `/opt/bonzo`).
* Unit stdout/stderr: `/var/log/bonzo/{mt5,bonzo}.{out,err}.log` and the journal.

Every record carries a timestamp and an event name.  A demo order's whole life
is reconstructible from: `order_request` → `order_result` →
`demo_execution_*` → reconciliation report.

---

## 3. Recovery scenarios

### 3.1 MT5 terminal crash

`bonzo-mt5.service` has `Restart=always`.  systemd restarts the launcher, which
re-creates Xvfb and re-runs the terminal with the startup INI (auto-login +
algo trading).  `bonzo.service` is **not** automatically restarted with it, but
the engine already tolerates transient disconnects: it logs `cycle_error`,
waits `reconnect_seconds`, calls `reconnect()`, re-seeds the window, and resumes
without reprocessing handled candles.

To force a clean recovery:

```bash
sudo systemctl restart bonzo-mt5.service
sleep 45 && $OPS validate
sudo systemctl restart bonzo.service
```

### 3.2 Python (bot) crash

`bonzo.service` has `Restart=on-failure`.  On restart `ExecStartPre` re-runs
`validate`; the engine re-seeds the window from the terminal.  **No order is
placed as part of a restart** — `trading_enabled` and the demo-only guard still
apply, and the config is unchanged.

### 3.3 Broker disconnect

Handled inside the engine (`_recover`): reconnect + re-seed, up to
`max_reconnect_attempts` (0 = unlimited).  Watch for `reconnect_failed` /
`reconnected` events.

### 3.4 EC2 reboot

Both units are enabled and `WantedBy=multi-user.target`.  After reboot the
terminal starts, then the bot validates and starts.  Verify:

```bash
systemctl is-active bonzo-mt5.service bonzo.service
$OPS validate
```

### 3.5 Restart with a demo position open (spec §8)

The engine treats the **terminal as authoritative**.  Before allowing any new
execution the operator (or the reconcile timer) runs:

```bash
$OPS reconcile
```

The reconciler re-queries positions and deal history and:

* reconstructs an open record that matches the terminal → **OK**;
* if BONZO believes a position is open but the terminal does not (or vice
  versa) → **halt** (`store.halted=true`) and a report listing the orders,
  deals and positions for investigation.  **It never guesses and never opens a
  compensating position.**

A persisted halt **blocks new order submissions** and survives a restart.
After investigating, clear it deliberately:

```bash
# Inspect first (no writes):
/opt/bonzo/.venv-live/bin/python -m bonzo status \
  --config /opt/bonzo/BONZO/config/level1.ec2.json --state-dir /var/lib/bonzo/state
# Then, only once the terminal state is understood:
/opt/bonzo/.venv-live/bin/python - <<'PY'
from pathlib import Path
from bonzo.live.reconciliation import ExecutionStateStore
s = ExecutionStateStore(Path("/var/lib/bonzo/state/execution_state.json"))
print("halted:", s.halted, "reason:", s.halt_reason)
s.clear_halt()          # deliberate operator action
s.save()
PY
```

### 3.6 Ambiguous execution (timeout / no response)

`demo-order` never blindly resends after an ambiguous timeout.  It records the
attempt as `uncertain`, **halts the store**, then reconciles the terminal to
decide whether the order actually landed.  If it landed it adopts the position;
if not, nothing is resent.  Investigate with `$OPS reconcile` before clearing
the halt.

### 3.7 Unrelated / manual positions

The bot only ever touches positions whose `magic` equals `mt5.magic` **and**
whose symbol equals `mt5.symbol` (`ExecutionEngine.bot_positions`).  A position
you opened by hand (different magic) is ignored and never closed.  A position
carrying the BONZO magic but **not** tracked in the state store is a
discrepancy → halt, and it is left untouched.

---

## 4. Troubleshooting

| Symptom | Likely cause | Check / fix |
|---|---|---|
| `validate` FAIL on `terminal_process` | Wine/MT5 not up | `systemctl status bonzo-mt5.service`, `$OPS logs bonzo-mt5.service` |
| `validate` FAIL on `init_ok` | Python bridge can't reach the terminal | `/opt/bonzo/BONZO/deploy/mt5-connection-test.sh` |
| `validate` FAIL on `demo_account` | terminal logged into a real account | check `MT5_LOGIN`/`MT5_SERVER`; `demo_only=true` refuses it |
| `demo-order` exit 3 "refused" | missing `--volume`/`--confirm-demo-order`, or live account, or store halted | read the message; run `$OPS status` |
| `order_send` retcode `10027` | "Allow algorithmic trading" is off | re-render the INI (`$OPS render-mt5-config`) and restart the MT5 unit |
| `order_send` retcode `10004` | requote | engine respects `deviation_points`; retry on next cycle |
| `order_send` retcode `10006` | broker rejected the request | check volume/spread/market hours; nothing is resent automatically |
| `10030`/`Unsupported filling mode` | order filling enum ≠ symbol bitmask | executor picks a supported mode from `filling_mode` |
| credentials error on start | `/etc/bonzo/env` perms not `600` or a key missing | `ls -l /etc/bonzo/env`, `chmod 600`, `chown bonzo:bonzo` |
| `model paths not found` | runtime copied without the locked model bundle | re-copy `training/experiments/bonzo_structural_leg_prediction_20261204T211843Z_42/` |
| OOM-kill of `python` | instance too small | see [`bonzo_level1_ec2_benchmark.md`](bonzo_level1_ec2_benchmark.md) |

Retcodes are defined in `src/bonzo/live/mt5_interface.py` and handled in
`src/bonzo/live/demo_execution.py`.

---

## 5. Safety reminders

* `mt5.trading_enabled` stays `false` for this validation phase; `run` then
  performs the pipeline and logs but submits nothing.
* `mt5.demo_only` stays `true`; a non-demo account is refused at startup.
* Never edit the state store JSON by hand.  Use the CLI (`status`, `reconcile`)
  and `clear_halt()` only after the terminal state is understood.
* Never place a live order from this phase.
