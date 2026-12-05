# BONZO Level 1 — EC2 resource feasibility report

> **Scope note (honesty):** every measurement in §3–§5 was taken on a **local
> Debian 13 / trixie x86_64 host** (16 vCPU, 13 GiB RAM), *not* on the target AWS
> EC2 `t3.small`. The live BONZO process is pure CPython and its RSS is
> platform-portable across x86_64 Debian, so the **BONZO-process numbers are
> directly applicable**. The OS baseline, Wine and the MT5 terminal were *not*
> installed locally and are therefore **not measured** here — they must be
> measured on EC2 (see §7). No number below is an estimate unless explicitly
> marked *"[ES] estimate / unverified"*.

---

## 1. Target specification

| Item | Value |
|---|---|
| Cloud | AWS EC2 |
| Instance | `t3.small` |
| vCPU | 2 (burstable, CPU credits) |
| RAM | **2 GiB** |
| OS | Debian 13 (trixie) x86_64 |
| Platform under test | MT5 terminal under Wine + Python 3.13 + RF model |

The constraint under evaluation is **2 GiB of RAM**, i.e. the complete stack
(Debian + Wine + MT5 + Python + BONZO + Random Forest) must coexist in 2 GiB.

---

## 2. Repository audit — what actually runs

| Component | File | Runtime cost driver |
|---|---|---|
| Model bundle | `training/experiments/bonzo_structural_leg_prediction_20261204T211843Z_42/models/random_forest.joblib` | **358.8 MiB on disk, uncompressed protocol-5 pickle** |
| Inference | `src/bonzo/live/inference.py` | loads the joblib; `predict_proba` per candle |
| Feature engine | `src/bonzo/live/features.py` | calls `bonzo.structural.features.build_structural_features` over the window |
| Structure | `src/bonzo/live/structure.py` | `PivotStreamDetector` + replay over the window |
| Window | `src/bonzo/live/data.py` | up to `warmup_bars` (default **5000**) completed candles |
| Execution | `src/bonzo/live/execution.py` | MT5 order round-trips only |

**Training artefacts are NOT part of the runtime.** The runtime needs only the
five model-bundle files (~359 MiB total). The 273 MiB `structural_features.parquet`
and 102 MiB market-structure parquet are **training/research inputs and must not
be deployed to EC2.**

---

## 3. Baseline test-suite result (measured locally)

Command:

```bash
cd BONZO
python -m pytest tests/live -q -p no:cacheprovider
```

| Metric | Result |
|---|---|
| Tests | **85 passed, 0 failed** |
| Wall time | **10.3 s** |
| Peak RSS of the pytest process | **1840.7 MiB** |

> The 1.84 GiB test peak is **not** a runtime figure: the suite loads the
> 376 MiB model **seven times** and reads the 273 MiB + 102 MiB research
> parquets. The test suite is a *tooling* load, not the live bot load. It is
> reported to satisfy the "record the baseline" requirement.

Environment: Python 3.13.5, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1,
numba, pyarrow 26.0.1, pytest.

---

## 4. Live-runtime RSS profile (measured locally, stage by stage)

Synthetic 5000-candle feed (same path as the live bot minus MT5 I/O), RF loaded
from the exact locked bundle:

| Stage | RSS (MiB) | Δ (MiB) |
|---|---:|---:|
| Python + core imports | 15.2 | +15.2 |
| `import bonzo` (numpy, pandas, sklearn, **numba**, pyarrow) | 249.9 | **+234.7** |
| Rolling window, 5000 candles | 254.9 | +5.0 |
| 2L/2R pivot detection | 260.8 | +5.9 |
| Feature engineering, full 5000-bar window | 270.4 | +9.6 |
| **Random Forest load** (`joblib`) | **984.9** | **+714.5** |
| RF inference (one row) | 985.5 | +0.6 |

| Metric | Measured |
|---|---|
| **BONZO live process RSS (steady state)** | **≈ 985 MiB** |
| Peak RSS (BONZO process) | **990.6 MiB** |
| Model ON-disk → IN-RAM expansion | 358.8 MiB → **≈ 714 MiB (+1.99×)** |
| Model load time | **0.56 s** |
| Inference latency | min 47.6 / median **54.6** / max 57.6 ms |
| Feature + pivot time per cycle | ~120 ms |
| Full cold start (imports→inference) | **3.6 s** |

**The Random Forest is the dominant cost: ~72 % of the BONZO process.** The
model bundle, not the bot logic, decides feasibility.

---

## 5. 2 GiB budget analysis

| Line item | Measured | Source |
|---|---:|---|
| BONZO Python process | **985 MiB** | §4 (measured) |
| Debian 13 minimal (no desktop, systemd) | ~180–320 MiB | "[ES] unverified on EC2" |
| Wine `wineserver` + MT5 terminal (`terminal64.exe`) | ~250–500 MiB | "[ES] unverified on EC2" |
| Xvfb (only if a display is required) | ~30–60 MiB | "[ES] unverified on EC2" |
| **Total (low case)** | **≈ 1.45 GiB** | |
| **Total (high case)** | **≈ 1.85 GiB** | |

Against **2048 MiB**, the high case leaves **< 200 MiB** of headroom — below what
the Linux kernel, page cache and `pandas` transient allocations (the feature
builder copies the window) can safely absorb. Any spike (a re-seed, a large
pandas concat, MT5 downloading M5 history) risks an OOM kill.

### Verdict

**`t3.small` (2 GiB) is NOT recommended for the complete stack as-is.** It is
*borderline-to-insufficient*. The measured bottleneck is the **376 MiB
uncompressed RF pickle expanding to ~714 MiB in RAM**, on top of a 985 MiB
process baseline.

**Smallest practical infrastructure change:** move to **`t3.medium` (2 vCPU,
4 GiB)**. That provides the ~2.0–2.4 GiB of free RAM the stack needs with real
headroom, at the same vCPU count (no strategy/behaviour change, no model change).

Do **not** treat swap as a fix: with a 985 MiB resident working set and MT5
running, swap would only mask the deficit and cause latency and sustained paging;
it must not become normal operation.

---

## 6. Optimisation options (only if 2 GiB must be kept)

Ordered by safety (none change strategy/direction/AOI/classes):

| Option | RAM saving | Risk / caveat |
|---|---|---|
| Add a **2–4 GiB swapfile** as an OOM backstop | 0 (safety net only) | Acceptable as a fallback; must not be the normal operating mode |
| Make **numba optional** (lazy import in `market_structure/__init__.py`; use the numpy path) | ~60–90 MiB | Code change; outputs must stay bit-identical. Currently `__init__` imports `atr_wilder_numba`, so numba is *de-facto required* — a latent packaging issue |
| Re-serialise the RF with `joblib.dump(..., compress=3)` | 0 RSS (smaller disk only) | Different artifact file; predictions unchanged if the estimator object is identical |
| Convert RF trees to **float32** / prune trees | several hundred MiB | **Changes the model artifact and can change predictions — requires explicit approval; NOT permitted in this phase** |
| Run MT5 and BONZO on the **same instance but stagger** | 0 | Doesn't reduce coexistence peak |

**Anything that changes the RF artifact or its features is out of scope** (spec
§3) and would require a strategy-behaviour decision from the operator.

---

## 7. What must still be measured on EC2 (not measurable locally)

- Idle Debian 13 RSS after the minimal install.
- Wine `wineserver` + MT5 `terminal64.exe` RSS (idle, downloading history,
  during order round-trip).
- Xvfb RSS if a headless display is required.
- Whole-instance `free`, swap-in/out counters, and CPU-credit balance under load.
- Real peak RSS **with Wine + MT5 + BONZO running together**.

These require the actual instance and cannot be produced from this host. The
commands to collect them are in the deployment guide.

---

## 8. Provisional conclusion

1. The BONZO **live process alone needs ≈ 985 MiB** — measured, portable.
2. Adding Debian + Wine + MT5, the complete stack needs **≈ 1.45–1.85 GiB**.
3. **2 GiB `t3.small` is not advisable** for this model; **`t3.medium` (4 GiB) is
   the smallest practical change.**
4. No strategy, model, or feature change is proposed to close the gap; only the
   optional, non-behavioural optimisations in §6 are available if 2 GiB is fixed.
