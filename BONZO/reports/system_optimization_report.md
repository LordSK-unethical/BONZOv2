# BONZO system optimization report

Generated: 2026-12-03T22:10:07+00:00  
Scope: ATR-based market-structure processing on the developer's laptop.  
Measured sample: **100,000** XAUUSD M5 candles.  
Full history: **1,700,699** candles (projected, not processed).

## 1. Hardware profile

| Component | Measured value |
|---|---|
| Laptop | LENOVO 83CR |
| CPU | AMD Ryzen 7 7730U with Radeon Graphics          (8C / 16T) |
| ISA features | SSE4_1, SSE4_2, AVX, AVX2 |
| Clocks | base/max 2000 MHz; current 2000 MHz |
| Cache | L2 4096 KB, L3 16384 KB |
| RAM | 13.84 GB total, 6.71 GB available |
| Storage | WD PC SN740 SDDPMQD-512G-1101 NVMe |
| GPU | AMD Radeon (TM) Graphics |
| OS | Microsoft Windows 11 IoT Enterprise LTSC Evaluation build 26100 |
| Python | 3.15.2 (tags/v3.15.2:5e58eaa, Oct 25 2026, 17:27:03) [MSC v.1951 64 bit (AMD64)] (venv) |

## 2. Original system configuration

| Setting | Value |
|---|---|
| Active power plan | Balanced |
| AC minimum processor state | 80% |
| AC maximum processor state | 100% |
| Battery / AC | AC / 100% |
| NumPy / pandas / PyArrow | 2.5.5 / 3.1.2 / 26.0.1 |
| Numba / llvmlite | 0.68.1 / 0.50.0 |
| Numba threads / layer | 16 / workqueue |
| Benchmark rows | 100,000 |

## 3. Optimizations tested

| Approach | What changed | Result |
|---|---|---|
| Pandas row loop | pandas ATR + `itertuples` state machine | 134.24 ms |
| NumPy loop | vectorised true range + array state machine | 134.93 ms |
| Numba (fused) | ATR + swing + labels + trend in one compiled pass | 2.68 ms |
| Numba + precomputed ATR | isolates the ATR cost | 2.49 ms |
| Chunked Numba | carries ATR/swing state across chunks for bounded memory | see chunk table |
| Process parallelism | independent copies of the series | see multi-process table |
| Parquet codecs | none / snappy / zstd / gzip | see storage table |
| Column pruning | read only timestamp/high/low/close | tail load measured separately |

What did **not** help: splitting one series across threads/processes would break the serial swing dependency; GPU offload is not justified (see section 9).

## 4. Benchmark comparisons

| Engine | Warm median | Throughput | Relative to pandas | Peak RSS |
|---|---:|---:|---:|---:|
| pandas | 134.24 ms | 744.9 k/s | 1.0x | 208.7 MB |
| numpy | 134.93 ms | 741.1 k/s | 1.0x | 206.5 MB |
| numba | 2.68 ms | 37.24 M/s | 50.0x | 238.7 MB |
| numba_precomputed | 2.49 ms | 40.10 M/s | 53.8x | 239.3 MB |

Chunked Numba (identical structures at every size):

| Chunk | Median | Throughput | Peak RSS | Result delta |
|---:|---:|---:|---:|---:|
| 5,000 | 4.46 ms | 22.41 M/s | 233.6 MB | 10.2 MB |
| 10,000 | 4.96 ms | 20.15 M/s | 233.6 MB | 10.2 MB |
| 25,000 | 5.97 ms | 16.75 M/s | 243.0 MB | 19.6 MB |
| 50,000 | 5.60 ms | 17.84 M/s | 245.6 MB | 22.3 MB |
| 100,000 | 6.05 ms | 16.53 M/s | 246.8 MB | 23.4 MB |

Multi-process aggregate throughput (independent copies):

| Processes | Aggregate | Efficiency |
|---:|---:|---:|
| 1 | 32.87 M/s | 100.0% |
| 2 | 68.26 M/s | 103.8% |
| 4 | 104.79 M/s | 79.7% |
| 8 | 112.81 M/s | 42.9% |

Efficiency is relative to the 1-process run; a single series is still sequential, so this only helps when several independent series are processed at once.

## 5. CPU and RAM usage

| Engine | Core utilisation | Machine utilisation | Back-to-back throughput | Peak RSS | Warm RSS growth |
|---|---:|---:|---:|---:|---:|
| pandas | 100.5% | 6.3% | 756.3 k/s | 208.7 MB | 16.4 MB |
| numpy | 101.2% | 6.3% | 747.6 k/s | 206.5 MB | 14.9 MB |
| numba | 101.2% | 6.3% | 37.36 M/s | 238.7 MB | 8.7 MB |
| numba_precomputed | 97.6% | 6.1% | 51.70 M/s | 239.3 MB | 7.7 MB |

Core utilisation is the process CPU-time delta divided by wall time over a 0.4 s back-to-back burst (100% = one logical core saturated); machine utilisation divides that by the logical CPU count. The Numba kernel saturates exactly one core: each bar depends on the previous bar's leg/extreme/ATR state, so a single series cannot use more cores. `engine_delta_mb` is the warm live-result working set (measured after the cold/JIT call); `peak_wset_mb` is the whole-process lifetime high-water mark and includes the JIT compiler and the loaded Parquet row group.

## 6. Correctness verification

- Structural parity across pandas, NumPy, Numba, precomputed-ATR Numba and 25k-chunked Numba: **PASS**.
- ATR bit-parity: **PASS**.
- unique timestamps: **PASS**.
- strictly increasing timestamps: **PASS**.
- swing price equals bar extreme: **PASS**.
- confirmation never before extreme: **PASS**.
- swing types alternate: **PASS**.
- trend changes only on confirmations: **PASS**.
- no ohlc mutation: **PASS**.
- Confirmed swings in the measured sample: 11,969; structural transitions: 6,026.
- Unit/integration suite: `BONZO/tests/test_market_structure.py` covers ATR warm-up, exact swing points, unconfirmed tails, equal extremes, gaps, chunk boundaries, the trend matrix, engine parity and real-data regression values.
- Manual spot check: the first confirmed swings are listed in `benchmark_results.json` under `correctness.first_swings`.

## 7. Full-dataset projection

| Item | Value |
|---|---|
| Measured rows | 100,000 |
| Best engine | `numba` |
| Measured throughput | 37.24 M/s |
| Estimated compute for 1,700,699 rows | 45.66 ms |
| Observed peak RSS (sample) | 238.7 MB |
| Fixed process overhead (imports, JIT, loaded frame) | 227.9 MB |
| Theoretical full-history working set | 183.3 MB |
| Projected peak RSS (fixed + full working set) | 411.2 MB |
| Lower-bound estimate (interpreter baseline + working set) | 265.7 MB |
| Recommended chunk if streaming | 5,000 |
| Full Parquet / CSV.GZ / SQLite sizes | 40.92 / 26.31 / 177.82 MB |

**Measured vs estimated:** the table above is an estimate obtained by linearly scaling the measured compute rate. It is not a measurement of the full dataset. The memory figure anchors on the measured sample peak (which includes imports, JIT and the loaded row group), replaces the sample working set with the theoretical full-history working set, and is therefore a more realistic figure than the interpreter-only lower bound. Add the Parquet read time from the performance report for an end-to-end estimate. The full 1.7M-row run is deliberately gated on approval.

## 8. Recommended implementation

- **Engine:** single-pass Numba kernel (ATR + swing state + labels + trend) (`numba`).
- **Parameters:** ATR period **14**, reversal multiplier **1.5**, close-based confirmation.
- **Execution:** batch for the full history (≈411.2 MB projected peak RSS); switch to **5,000-row chunks** if memory must stay bounded.
- **Threads:** 1 for one series. Use **one process per independent series; a single series is sequential**.
- **Speedup vs pandas:** 50.0x.
- **Persistence:** Parquet snappy/zstd, columns timestamp/high/low/close only.
- **Power:** AC power, Balanced plan, max processor 100%; consider lowering AC minimum processor state from 80% to 20-30% for thermal headroom (reversible, requires approval).

Numba first-ever compile (empty cache) is ≈1.380 s; with the normal cache a first call costs ≈151.64 ms. Compilation is paid once per machine/version, not per chunk or per run. The warm throughput is the relevant steady-state number.

## 9. Remaining bottlenecks and limits

1. **Serial dependency.** ATR, leg extremes and confirmation are causal; the per-bar loop cannot be split across threads without changing semantics.
2. **JIT startup.** A true first-ever Numba compile costs ~1.380 s (empty cache); with the cache present the first call is ~151.64 ms. Either way it is paid once per machine/version; for the full history it is negligible.
3. **I/O and Python startup.** Parquet load and interpreter/import time can exceed the compute time at this speed; use column pruning and a persistent process.
4. **Thermals/power.** The short probe recorded nominal 2000.0 MHz and temperature unavailable. A 10-15 s probe cannot certify sustained throttling; run a longer test before a multi-hour job.
5. **GPU.** The Radeon Vega 8 is an integrated GPU; the workload is a scalar, branch-heavy sequential scan. Data transfer and kernel-launch overhead would exceed the ~2.68 ms CPU time. No GPU dependency is recommended.
6. **Sample boundary.** The measured slice starts a fresh ATR warm-up (13 bars) and excludes earlier regimes. The full history has one warm-up, not one per chunk.
7. **Not done:** the full 1.7M-row run, model training, and any change to the validated dataset or power configuration.

## Approval gate

Before running the full history, confirm:
1. The sample benchmark and correctness gate are accepted.
2. Batch vs 5k-50k-chunked execution is chosen (all are bit-identical).
3. Any power-plan change is approved and applied manually; none was applied here.
4. The full run may write new analysis outputs but must not modify `xauusd_dataset/processed/*`.
