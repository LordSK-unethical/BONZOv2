# BONZO Level 1 — EC2 resource benchmark report

Companion to [`bonzo_level1_ec2_resource_feasibility.md`](bonzo_level1_ec2_resource_feasibility.md).
This report fixes the **memory budget**, the **swap policy**, and the exact
**measurement procedure** for the complete stack (Debian + Wine + MT5 + Python +
Random Forest) on the target instance.

> **Status.** §1–§3 are measured locally (BONZO process only). §4–§6 are the
> budget and the procedure; the EC2 numbers must be filled in on the instance —
> every table below has a `measured on EC2` column to record them, and §7 lists
> what to paste back for the final acceptance report.

---

## 1. Measured BONZO process profile (local, portable to x86_64 Linux)

Reproduced from the feasibility report; the live process is pure CPython, so
these numbers carry over.

| Stage | RSS (MiB) | Δ |
|---|---:|---:|
| Python + core imports | 15.2 | +15.2 |
| `import bonzo` (numpy, pandas, sklearn, numba, pyarrow) | 249.9 | +234.7 |
| Rolling window, 5000 candles | 254.9 | +5.0 |
| 2L/2R pivot detection | 260.8 | +5.9 |
| Feature engineering, 5000-bar window | 270.4 | +9.6 |
| **Random Forest load** | **984.9** | **+714.5** |
| RF inference (one row) | 985.5 | +0.6 |

| Metric | Measured |
|---|---:|
| Steady-state RSS | **≈ 985 MiB** |
| Peak RSS | **990.6 MiB** |
| Model on disk → in RAM | 358.8 MiB → ≈ 714 MiB (×1.99) |
| Model load time | 0.56 s |
| Inference latency | median 54.6 ms (min 47.6 / max 57.6) |
| Feature + pivot per cycle | ≈ 120 ms |
| Cold start → inference | 3.6 s |

**The Random Forest is ~72 % of the process.** The model artifact, not the bot
logic, decides feasibility.

---

## 2. Proposed memory budget

Headroom is reserved for the kernel, page cache and transient `pandas`
allocations (the feature builder copies the window).

| Line item | Budget (MiB) | Notes |
|---|---:|---|
| BONZO Python process (steady) | 1000 | measured 985 MiB + margin |
| Debian 13 minimal (no desktop) | 350 | systemd + sshd + journald |
| Wine `wineserver` + MT5 `terminal64.exe` | 450 | to be confirmed on EC2 |
| Xvfb `:99` | 40 | headless display |
| Kernel + page cache + slack | 400 | transient allocations |
| **Reserved total** | **≈ 2240 MiB** | |

* On **`t3.medium` (4 GiB)** this leaves > 1.7 GiB free — comfortable.
* On **`t3.small` (2 GiB)** the budget exceeds physical RAM; the high case from
  the feasibility report (~1.85 GiB) leaves < 200 MiB of slack, which is not
  enough.  **`t3.small` is rejected** (see §5).

---

## 3. Swap policy

Swap is a **fallback against OOM-kill**, never additional RAM and never normal
operation.

```bash
# 2 GiB swapfile, low swappiness so the working set stays resident.
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
# Prefer reclaim of page cache over swapping the working set.
echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-bonzo.conf
echo 'vm.vfs_cache_pressure=50' | sudo tee -a /etc/sysctl.d/99-bonzo.conf
sudo sysctl --system
```

Acceptance: **no sustained swapping** and **no OOM kills** (§6). Occasional
small swap-in during startup is acceptable; continuous paging is not.

---

## 4. Measurement procedure (run on EC2)

```bash
# Versions
wine --version
/opt/bonzo/.venv-live/bin/python -c "import sys;print(sys.version)"
cat /etc/debian_version

# Whole-instance memory / swap before the bot
free -m ; swapon --show

# Bring the stack up
sudo systemctl start bonzo-mt5.service
sleep 30
sudo systemctl start bonzo.service
sleep 60     # let the RF load and the first cycles run

# Per-process RSS (MT5 + Wine + Python), top 15 by RSS:
ps -eo pid,ppid,rss,%cpu,%mem,etime,comm --sort=-rss | head -n 15

# cgroup totals for the two units (effective for both MT5 and BONZO):
systemd-cgtop -b -n 1 | head

# BONZO's own snapshot (uses psutil, reports swap + CPU + CPU count):
/opt/bonzo/BONZO/deploy/bonzo-ops.sh resources

# Peak RSS of the bot process (ru_maxrss):
BONZO_PID=$(systemctl show -p MainPID --value bonzo.service)
grep VmHWM "/proc/$BONZO_PID/status"     # peak resident set

# Idle-OS baseline for comparison (stop services, re-measure):
sudo systemctl stop bonzo.service bonzo-mt5.service
free -m
```

Fill in:

| Measurement | On EC2 (MiB) |
|---|---:|
| Idle Debian (services stopped) | |
| Wine `wineserver` only | |
| MT5 `terminal64.exe` idle | |
| MT5 during M5 history download | |
| BONZO Python RSS (steady) | |
| BONZO peak RSS (`VmHWM`) | |
| Xvfb | |
| **Whole-stack peak** (`free -m` used) | |
| Swap used at steady state | |

| Timing | On EC2 |
|---|---:|
| MT5 terminal reachable after unit start | |
| `validate` wall time | |
| Cold start → first `cycle_status` | |
| Inference latency (median of 20 cycles) | |

| CPU | On EC2 |
|---|---:|
| Idle CPU % (whole instance) | |
| CPU % during feature+inference cycle | |
| CPU credit balance after 1 h | |

---

## 5. Verdict rule

* **`t3.medium` (4 GiB):** expected to pass — the budget in §2 fits with > 1.7 GiB
  of slack, same 2 vCPU as `t3.small`, no strategy/model change.
* **`t3.small` (2 GiB):** rejected unless the measured whole-stack peak is below
  ~1.7 GiB with no sustained swapping **and** no OOM kill across a multi-hour
  run.  Based on the measured BONZO baseline (985 MiB) plus Wine/MT5 this is not
  expected to hold.

If neither holds, the smallest change that keeps the model and strategy
byte-identical is a larger instance (more RAM), **not** shrinking the model.

---

## 6. Stability checks

```bash
# Any OOM kills since boot?
sudo journalctl -k --since '-24h' | grep -iE 'out of memory|oom-kill|killed process' || echo 'no OOM events'
# Sustained swap activity (should be ~0 in steady state):
vmstat 5 12
# Service health after a multi-hour soak:
systemctl is-active bonzo-mt5.service bonzo.service
sudo journalctl -u bonzo.service --since '-1h' | grep -c cycle_status
```

Acceptance: zero OOM kills, `si/so` columns of `vmstat` near zero in steady
state, and `cycle_status` events continuing to accumulate.

---

## 7. To complete this report, paste back

1. `free -m`, `swapon --show`, `nproc`, `wine --version`, `cat /etc/debian_version`.
2. The completed §4 tables.
3. `journalctl -k | grep -i oom` output (or "none").
4. `bonzo-ops.sh resources` output captured while the stack is running.
5. The instance type actually used.
