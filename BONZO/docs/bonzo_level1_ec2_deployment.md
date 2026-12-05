# BONZO Level 1 — AWS EC2 (Debian 13) headless deployment guide

Deploys the complete BONZO Level 1 runtime on a Debian 13 x86_64 EC2 instance
with **no desktop environment and no interactive MT5 window**.  The terminal
still runs — the `MetaTrader5` Python integration requires a live terminal
process — but it runs under Wine on a private Xvfb display, supervised by
systemd.

Everything in this guide uses the scripts in [`../deploy/`](../deploy) and the
`python -m bonzo` CLI.  Credentials are never hardcoded.

> **Honesty note.** The repository audit, the resource measurements in
> [`bonzo_level1_ec2_resource_feasibility.md`](bonzo_level1_ec2_resource_feasibility.md)
> and the automated test suite were produced locally.  The Wine/MT5 install and
> all brokered execution steps below are written from the official MetaTrader 5
> documentation and must be executed **on EC2**; they are not yet
> machine-verified here.  Each step ends with the exact evidence to capture.

---

## 0. Target and assumptions

| Item | Value |
|---|---|
| Instance | `t3.medium` (see §9 — `t3.small` was measured insufficient) |
| OS | Debian 13 (trixie) x86_64 |
| Runtime root | `/opt/bonzo` |
| Service user | `bonzo` |
| Wine prefix | `/home/bonzo/.wine-mt5` |
| Headless display | Xvfb on `:99` |
| Python | 3.13 (Debian 13 default) — required by the `MetaTrader5` wheel |

Two systemd units:

* `bonzo-mt5.service` — the terminal (Wine + Xvfb).
* `bonzo.service` — the bot; `Requires=`/`After=` the terminal unit.

A `bonzo-reconcile.timer` runs the reconciliation command every five minutes.

---

## 1. Base host

```bash
sudo apt-get update && sudo apt-get install -y git rsync
sudo install -d -m 0755 /opt/bonzo
# Bring the runtime to the box (this repo, without the research datasets):
sudo rsync -a --delete \
  --exclude '.git/' --exclude '.venv*/' --exclude '__pycache__/' \
  --exclude 'BONZO/data/' --exclude 'BONZO/reports/' --exclude 'BONZO/benchmarks/' \
  --exclude 'BONZO/training/experiments/bonzo_feature_ablation_*' \
  --exclude '*.parquet' --exclude '*.feather' --exclude '*.html' --exclude '*.ipynb' \
  ./ /opt/bonzo/
```

`deploy/install_debian13.sh` performs the same copy for you when `REPO_DIR` is
set (see below), so this step is only needed if you prefer to copy by hand.

> **Runtime-only rule (spec §2).** The locked model bundle
> (`BONZO/training/experiments/bonzo_structural_leg_prediction_20261204T211843Z_42/`)
> ships; the 273 MiB `structural_features.parquet` and 102 MiB
> `xauusd_m5_market_structure.parquet` must **not**.  The EC2 box never trains.

---

## 2. Host bootstrap

```bash
cd /opt/bonzo
sudo REPO_DIR="/opt/bonzo" bash BONZO/deploy/install_debian13.sh
```

This installs Python 3.13 + venv, Wine (`wine64`/`wine32`, i386 enabled so the
32-bit MT5 installer runs), Xvfb + xauth, winbind and fonts; creates the `bonzo`
user and `/var/lib/bonzo`, `/var/log/bonzo`, `/etc/bonzo`; builds
`/opt/bonzo/.venv-live` and `pip install -e ".[live]" psutil`; and writes
`/etc/bonzo/deploy.env`.

Record the versions for the final report:

```bash
wine --version
/opt/bonzo/.venv-live/bin/python -c "import sys; print(sys.version)"
lsb_release -a 2>/dev/null || cat /etc/debian_version
```

---

## 3. Credentials (spec §4)

```bash
sudo install -m 600 /opt/bonzo/BONZO/deploy/env.example /etc/bonzo/env
sudo chown bonzo:bonzo /etc/bonzo/env
sudo -e /etc/bonzo/env      # set MT5_LOGIN / MT5_PASSWORD / MT5_SERVER
```

Rules enforced by `src/bonzo/live/credentials.py`:

* the file must be **owner-only** (`chmod 600`); group/other-read is rejected;
* a missing/blank key is a hard error;
* the password is never rendered by `repr()`/`str()`/`asdict()` and never logged;
* `--env-file` overrides the process environment.

The password is *also* rendered, once, into the terminal's startup INI (§5).
Both files stay `0600` and are git-ignored.

---

## 4. Headless MT5 install (spec §3)

```bash
sudo -u bonzo -H WINEPREFIX=/home/bonzo/.wine-mt5 \
  bash /opt/bonzo/BONZO/deploy/setup_headless_mt5.sh
```

The script creates a private `win64` prefix, suppresses the Mono/Gecko dialogs
(`WINEDLLOVERRIDES="mscoree,mshtml="`), downloads the MT5 installer and runs it
silently with `/auto` under `xvfb-run`, then waits for
`terminal64.exe`/`metatrader64.exe` to appear.

* Prefer your **broker's** installer:
  `MT5_INSTALLER=/path/to/broker-mt5setup.exe` (or `MT5_INSTALLER_URL=...`).
* The official MetaQuotes Linux helper (`mt5linux.sh`) is the reference
  procedure: <https://www.metatrader5.com/en/terminal/help/start_advanced/install_linux>.

If your broker ships an `.exe` and you want to confirm the terminal runs at all
before wiring the INI:

```bash
sudo -u bonzo -H WINEPREFIX=/home/bonzo/.wine-mt5 DISPLAY=:99 \
  xvfb-run -a wine "/home/bonzo/.wine-mt5/drive_c/Program Files/MetaTrader 5/terminal64.exe"
# then Ctrl-C; the real run is supervised by bonzo-mt5.service.
```

### 4.1 Which display solution?

MT5 is a GUI application; Wine renders it into an X display even when nobody is
watching.  There is no "no display" mode.  The lightest reliable option is a
**private Xvfb** (installed by §2) rather than a full desktop:

| Option | RAM cost | Verdict |
|---|---|---|
| Xvfb `:99` (1280×1024×24) | ~15–30 MiB | **chosen** — minimal, no WM |
| Xvfb + Wine virtual desktop (`wine explorer /desktop=…`) | +~30 MiB | fallback if the terminal needs a WM |
| Xorg dummy driver | heavier, needs config | unnecessary |
| GNOME/KDE | hundreds of MiB | explicitly out of scope |

`deploy/mt5-launch.sh` starts Xvfb itself; it is never run as a separate service.

---

## 5. Terminal startup INI (auto-login + algorithmic trading)

A headless terminal must be logged in and have **"Allow algorithmic trading"**
enabled, or `order_send` is rejected with retcode `10027`
(`TRADE_RETCODE_CLIENT_DISABLES_AT`).  Both are set through the official startup
configuration file read via the `/config:` switch
([official reference](https://www.metatrader5.com/en/terminal/help/start_advanced/start)):

```bash
sudo -u bonzo -H /opt/bonzo/BONZO/deploy/bonzo-ops.sh render-mt5-config
```

This reads `/etc/bonzo/env` and writes `/etc/bonzo/mt5/bonzo-mt5.ini` (mode
`0600`) containing `[Common] Login/Password/Server`, `[Experts]
AllowLiveTrading=1`, `AllowDllImport=1`, `Enabled=1`, and `[StartUp]
Symbol=XAUUSD / Period=M5`.  The launcher passes it as
`terminal64.exe /config:<win path>`.

> The `[Experts]` section name and the `AllowLiveTrading` key are exact; an
> incorrect section is accepted silently and does nothing.

---

## 6. systemd units (spec §9)

```bash
sudo install -m 644 /opt/bonzo/BONZO/deploy/systemd/bonzo-mt5.service        /etc/systemd/system/
sudo install -m 644 /opt/bonzo/BONZO/deploy/systemd/bonzo.service           /etc/systemd/system/
sudo install -m 644 /opt/bonzo/BONZO/deploy/systemd/bonzo-reconcile.service /etc/systemd/system/
sudo install -m 644 /opt/bonzo/BONZO/deploy/systemd/bonzo-reconcile.timer   /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now bonzo-mt5.service
sudo systemctl enable --now bonzo-reconcile.timer
# Do NOT enable bonzo.service until Gates B–D pass (§8).
```

Ordering guarantees:

* `bonzo.service` has `Requires=bonzo-mt5.service` and `After=…`, so the
  terminal unit is started first and the bot will not run without it.
* `ExecStartPre` waits for the launcher marker, then runs
  `python -m bonzo validate`; **if validation fails the bot does not start**.
* The default config has `trading_enabled=false`, so even a started bot submits
  no orders (deployment-validation phase).

Survives SSH disconnect and reboot: systemd units are enabled at boot; both
processes are detached from any login session.  Verify with:

```bash
sudo systemctl is-enabled bonzo-mt5.service bonzo-reconcile.timer
sudo reboot    # then, after it comes back:
systemctl status bonzo-mt5.service --no-pager
```

---

## 7. Startup validation (spec §6 / Gate B)

```bash
sudo -u bonzo -H /opt/bonzo/BONZO/deploy/bonzo-ops.sh validate
# equivalently:
/opt/bonzo/.venv-live/bin/python -m bonzo validate \
  --config /opt/bonzo/BONZO/config/level1.ec2.json --env-file /etc/bonzo/env
```

`validate` runs all 25 checks (runtime, deps, config, model bundle, feature
schema, terminal process, Python init, account + DEMO status, broker server,
XAUUSD selection, tick/market data, ≥800 completed M5 candles, ordering,
forming-candle exclusion, rolling window, feature generation + parity, RF
inference, structural interpretation, Fibonacci AOI, strategy engine, execution
safeguards, logging) and prints **PASS/FAIL** for each.  Exit **0** only if every
critical check passes; it never places an order.

Also prove the raw Python↔terminal link:

```bash
/opt/bonzo/BONZO/deploy/mt5-connection-test.sh
```

---

## 8. Gates C–D — demo execution and reconciliation

These require explicit operator confirmation and are **not** enabled by the
service units.

```bash
# One gated demo market order (never on a live account):
/opt/bonzo/.venv-live/bin/python -m bonzo demo-order \
  --config /opt/bonzo/BONZO/config/level1.ec2.json --env-file /etc/bonzo/env \
  --state-dir /var/lib/bonzo/state \
  --direction BUY --volume 0.01 --confirm-demo-order
# -> prints record_id=<id>; use it for cleanup.

/opt/bonzo/.venv-live/bin/python -m bonzo reconcile \
  --config /opt/bonzo/BONZO/config/level1.ec2.json --env-file /etc/bonzo/env \
  --state-dir /var/lib/bonzo/state

/opt/bonzo/.venv-live/bin/python -m bonzo cleanup \
  --config /opt/bonzo/BONZO/config/level1.ec2.json --env-file /etc/bonzo/env \
  --state-dir /var/lib/bonzo/state \
  --record-id <id> --confirm-cleanup
```

`demo-order` refuses to run without `--volume` and `--confirm-demo-order`, and
refuses any account whose `trade_mode` is not DEMO.  See
[`bonzo_level1_demo_deployment.md`](bonzo_level1_demo_deployment.md) for the
safety model and [`bonzo_level1_recovery_guide.md`](bonzo_level1_recovery_guide.md)
for handling ambiguity/restarts.

---

## 9. Hardware note

The measured BONZO process RSS is **≈985 MiB** and the Random Forest alone is
**≈714 MiB** in RAM.  Adding Debian, Wine and the MT5 terminal, **`t3.small`
(2 GiB) is not sufficient**; **`t3.medium` (4 GiB)** is the smallest practical
instance.  Full numbers and the memory budget are in
[`bonzo_level1_ec2_resource_feasibility.md`](bonzo_level1_ec2_resource_feasibility.md)
and [`bonzo_level1_ec2_benchmark.md`](bonzo_level1_ec2_benchmark.md).  A swap
file is a safety net against OOM-kill, **not** extra RAM — see §4 of the
benchmark report.

---

## 10. Exact command reference (EC2)

```bash
# lifecycle
sudo systemctl start  bonzo-mt5.service
sudo systemctl stop   bonzo-mt5.service
sudo systemctl start  bonzo.service
sudo systemctl stop   bonzo.service
sudo systemctl status bonzo-mt5.service bonzo.service --no-pager
# ops wrapper (same actions + one-shots)
/opt/bonzo/BONZO/deploy/bonzo-ops.sh {start-mt5|stop-mt5|start-bonzo|stop-bonzo|status}
/opt/bonzo/BONZO/deploy/bonzo-ops.sh validate
/opt/bonzo/BONZO/deploy/bonzo-ops.sh reconcile
/opt/bonzo/BONZO/deploy/bonzo-ops.sh resources
/opt/bonzo/BONZO/deploy/bonzo-ops.sh logs bonzo-mt5.service
```
