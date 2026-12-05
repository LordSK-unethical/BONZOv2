# BONZO Level 1 — EC2 deployment validation: final report

Status of the *headless EC2 deployment, MT5 validation & demo-execution* phase.
This report is the index for the phase; the evidence sheets that the operator
completes on the instance are in
[`bonzo_level1_ec2_acceptance_reports.md`](bonzo_level1_ec2_acceptance_reports.md).

> **Honesty statement (spec §15).** This document was produced **locally**.  The
> repository audit, the resource measurements, the deploy scripts and the whole
> test suite are real and reproducible.  The Wine/MT5 install and every brokered
> step (startup validation, demo execution, terminal/log reconciliation, restart
> recovery, whole-stack benchmark) were **not** executed here — they require the
> EC2 instance and a live demo account.  Those items are marked **[EC2]** and
> must be filled in on the instance.  No EC2 number is claimed.

---

## 1. What was implemented

| Area | Artifact | Spec |
|---|---|---|
| Startup validation | `src/bonzo/live/startup.py` — 25 ordered PASS/FAIL/SKIP checks; `python -m bonzo validate` (alias `--validate-only`) | §6 |
| Secure credentials | `src/bonzo/live/credentials.py` — `0600` enforcement, fail-closed, password never rendered/logged; `deploy/env.example` | §4 |
| Symbol/account validation | inside `startup.py` (`symbol_tradable`, `market_data`, `broker_server`, `demo_account`) using real MT5 properties | §5 |
| Gated demo execution | `src/bonzo/live/demo_execution.py` — `demo-order` / `cleanup`, dedicated test magic `999001` + comment `BONZO-DEMO-TEST`, volume/margin preflight, no blind resend | §7 |
| Reconciliation + durable state | `src/bonzo/live/reconciliation.py` — `ExecutionStateStore` (atomic JSON), `Reconciler`, 10 execution states, persistent halt | §8 |
| Supervision / recovery | `deploy/systemd/*.service`, `*.timer`, `deploy/bonzo-ops.sh`, `deploy/mt5-launch.sh` | §9 |
| Observability | structured JSONL logs, `src/bonzo/live/resources.py` (`bonzo-ops.sh resources`) | §10 |
| Deploy automation | `deploy/install_debian13.sh`, `deploy/setup_headless_mt5.sh`, `deploy/mt5-connection-test.sh`, `bonzo-ops.sh` | §3 §12 |
| Docs | deployment guide, benchmark, recovery guide, acceptance reports, known limitations, this report | §12 §15 |

The **Random Forest, feature pipeline, structure, Fibonacci AOI, BOS/CHoCH
interpretation and counter-trend semantics are unchanged** (spec constraints).

## 2. What was tested

* Local: the full `tests/live` suite against `MockMT5` (**no real orders**).
* Local: BONZO-process RSS / peak-RSS / model-load / inference profiling.
* Local: shell syntax of every deploy script (`bash -n`).
* **[EC2] not yet done:** Wine/MT5 install, `--validate-only` against a real
  terminal, the demo order, terminal/log reconciliation, restart recovery, and
  the whole-stack benchmark.  These are the operator's steps (§4–§8 of the
  acceptance reports).

## 3. Which tests passed / failed

| Suite | Result |
|---|---|
| Baseline (`tests/live`, 85) | **85 passed** (preserved unchanged) |
| Deployment-validation (71 new) | **71 passed** |
| **Total** | **156 passed, 0 failed** (~22 s) |
| Pre-existing non-live visualization tests | 2 collection errors (`plotly` not installed locally); unrelated to the live runtime |

Detail and per-scenario mapping: [`bonzo_level1_test_report.md`](bonzo_level1_test_report.md).

## 4. Actual EC2 RAM and CPU measurements — **[EC2]**

Not measured here.  Locally measured BONZO process (portable to x86_64 Linux):
steady RSS **≈985 MiB**, peak **990.6 MiB**, RF load **+714.5 MiB / 0.56 s**,
inference median **54.6 ms**.  The EC2 whole-stack tables (Debian, Wine, MT5,
Xvfb, swap, CPU) are blanks in Report 5 of the acceptance reports and in the
benchmark report §4.  **Paste them back to complete this section.**

## 5. MT5 headless startup validation results — **[EC2]**

Procedure ready (`install_debian13.sh`, `setup_headless_mt5.sh`,
`mt5-launch.sh`, `render-mt5-config`, `mt5-connection-test.sh`, `validate`).
Results pending: fill Report 1 of the acceptance reports.

## 6. Actual demo execution evidence — **[EC2]**

Procedure ready (`python -m bonzo demo-order … --confirm-demo-order`).  Pending:
fill Report 2 (retcode, order/deal/position ids, entry price, cleanup).

## 7. Terminal/log reconciliation evidence — **[EC2]**

Procedure ready (`python -m bonzo reconcile`, `status`).  Pending: fill Report 3
(per-record comparison + deliberate discrepancy test).

## 8. Restart recovery results — **[EC2]**

Procedure ready (stop/start `bonzo.service`, reboot, reconcile).  Pending: fill
Report 4.

## 9. Remaining blockers

| # | Blocker | Owner |
|---|---|---|
| 1 | Everything in Reports 1–5 must be run on EC2 | operator |
| 2 | `t3.small` (2 GiB) is below the measured requirement; use `t3.medium` (4 GiB) | decided |
| 3 | `RealMT5` is not exercised by automated tests; only the EC2 run proves the real bridge | operator |
| 4 | Demo credentials must be placed in `/etc/bonzo/env` (`0600`) | operator |

## 10. Exact commands to run on EC2

```bash
# --- one-off build (as root where noted) ---
sudo apt-get update && sudo apt-get install -y git rsync
sudo rsync -a --delete \
  --exclude '.git/' --exclude '.venv*/' --exclude '__pycache__/' \
  --exclude 'BONZO/data/' --exclude 'BONZO/reports/' --exclude 'BONZO/benchmarks/' \
  --exclude 'BONZO/training/experiments/bonzo_feature_ablation_*' \
  --exclude '*.parquet' --exclude '*.feather' --exclude '*.html' --exclude '*.ipynb' \
  ./ /opt/bonzo/
sudo REPO_DIR=/opt/bonzo bash /opt/bonzo/BONZO/deploy/install_debian13.sh

# --- credentials ---
sudo install -m 600 /opt/bonzo/BONZO/deploy/env.example /etc/bonzo/env
sudo chown bonzo:bonzo /etc/bonzo/env && sudo -e /etc/bonzo/env   # MT5_LOGIN/PASSWORD/SERVER

# --- headless MT5 + startup INI + services ---
sudo -u bonzo -H bash /opt/bonzo/BONZO/deploy/setup_headless_mt5.sh
sudo -u bonzo -H /opt/bonzo/BONZO/deploy/bonzo-ops.sh render-mt5-config
sudo install -m 644 /opt/bonzo/BONZO/deploy/systemd/bonzo-*.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now bonzo-mt5.service bonzo-reconcile.timer

# --- Gate B ---
/opt/bonzo/BONZO/deploy/mt5-connection-test.sh
/opt/bonzo/BONZO/deploy/bonzo-ops.sh validate

# --- Gate C (gated demo execution) ---
PY=/opt/bonzo/.venv-live/bin/python; CFG=/opt/bonzo/BONZO/config/level1.ec2.json
$PY -m bonzo demo-order --config "$CFG" --env-file /etc/bonzo/env \
    --state-dir /var/lib/bonzo/state --direction BUY --volume 0.01 --confirm-demo-order
$PY -m bonzo reconcile --config "$CFG" --env-file /etc/bonzo/env --state-dir /var/lib/bonzo/state
$PY -m bonzo cleanup   --config "$CFG" --env-file /etc/bonzo/env \
    --state-dir /var/lib/bonzo/state --record-id <id> --confirm-cleanup

# --- Gate E benchmark ---
/opt/bonzo/BONZO/deploy/bonzo-ops.sh resources
free -m ; swapon --show ; vmstat 5 12
```

Full command reference: [`bonzo_level1_ec2_deployment.md`](bonzo_level1_ec2_deployment.md) §10.

## 11. Is `t3.small` sufficient?

**No.**  The measured BONZO process alone is ≈985 MiB (the Random Forest is
~714 MiB of it).  Debian + Wine + MT5 + Xvfb push the total past 2 GiB; the
benchmark budget reserves ≈2240 MiB.  **`t3.medium` (4 GiB)** is the smallest
practical instance and changes nothing in the model or strategy.  This must be
re-confirmed with the EC2 numbers in Report 5.

## 12. Necessary infrastructure changes

1. Use **`t3.medium` (4 GiB)** instead of `t3.small` (2 GiB).
2. Add a **2 GiB swap file** as an OOM safety net (`vm.swappiness=10`), not as
   extra RAM — see benchmark §3.
3. No GPU, no desktop environment, no extra services; a private Xvfb on `:99`
   is the only display requirement.

---

### Unresolved strategy / risk decisions (must not be guessed)

Per spec §14, these are **not** invented here and must be decided by the
operator before any live use (they do not affect this deployment-validation
phase): protective stop-loss / take-profit and a maximum risk per trade are
**absent by design**.  See
[`bonzo_level1_known_limitations.md`](bonzo_level1_known_limitations.md) §3.1.
