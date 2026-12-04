# BONZO performance benchmark

Generated: 2026-12-03T22:10:07+00:00  
Sample: **100,000** XAUUSD M5 candles (the most recent slice of the validated dataset)  
Full history for context: **1,700,699** candles. The full dataset was **not** processed.

## Machine

| Item | Value |
|---|---|
| Laptop | LENOVO 83CR |
| CPU | AMD Ryzen 7 7730U with Radeon Graphics          |
| Cores / threads | 8 / 16 |
| Max clock | 2000 MHz |
| L2 / L3 | 4096 KB / 16384 KB |
| RAM | 13.84 GB total, 6.71 GB available at profile time |
| OS | Microsoft Windows 11 IoT Enterprise LTSC Evaluation build 26100 |
| Python | 3.15.2 (tags/v3.15.2:5e58eaa, Oct 25 2026, 17:27:03) [MSC v.1951 64 bit (AMD64)] |
| NumPy / pandas / PyArrow | 2.5.5 / 3.1.2 / 26.0.1 |
| Numba / llvmlite | 0.68.1 / 0.50.0 |
| Power plan | Balanced |
| AC / battery | AC / 100% |

## Engine comparison (warm compute only)

| Engine | Median | Throughput | Speedup vs pandas | Peak RSS | Warm RSS growth |
|---|---:|---:|---:|---:|---:|
| pandas | 134.24 ms | 744.9 k/s | 1.0x | 208.7 MB | 16.4 MB |
| numpy | 134.93 ms | 741.1 k/s | 1.0x | 206.5 MB | 14.9 MB |
| numba | 2.68 ms | 37.24 M/s | 50.0x | 238.7 MB | 8.7 MB |
| numba_precomputed | 2.49 ms | 40.10 M/s | 53.8x | 239.3 MB | 7.7 MB |

Timing excludes Parquet loading and process startup. `first_call_s` in `benchmark_results.json` includes Numba JIT compilation; warm medians do not.

## JIT / cold start

| Engine | First call (incl. JIT) | Warm median | JIT overhead | Process wall |
|---|---:|---:|---:|---:|
| pandas | 136.75 ms | 134.24 ms | 0.0 us | 2.980 s |
| numpy | 135.06 ms | 134.93 ms | 0.0 us | 2.851 s |
| numba | 154.32 ms | 2.68 ms | 151.64 ms | 1.988 s |
| numba_precomputed | 14.40 ms | 2.49 ms | 11.91 ms | 2.022 s |
| numba, empty cache (true first-ever compile) | 1.380 s | 2.91 ms | 1.377 s | 3.030 s |

The rows above use the normal on-disk Numba cache, so `first call` mostly loads cached machine code. The `empty cache` row is a fresh process with `NUMBA_CACHE_DIR` pointed at an empty directory: it is the true cold compilation cost and is paid once per machine/version, not per run.

## Chunk size (Numba, state carried across boundaries)

| Chunk | Chunks | Median | Throughput | Peak RSS | Result delta |
|---:|---:|---:|---:|---:|---:|
| 5,000 | 20 | 4.46 ms | 22.41 M/s | 233.6 MB | 10.2 MB |
| 10,000 | 10 | 4.96 ms | 20.15 M/s | 233.6 MB | 10.2 MB |
| 25,000 | 4 | 5.97 ms | 16.75 M/s | 243.0 MB | 19.6 MB |
| 50,000 | 2 | 5.60 ms | 17.84 M/s | 245.6 MB | 22.3 MB |
| 100,000 | 1 | 6.05 ms | 16.53 M/s | 246.8 MB | 23.4 MB |

All chunk sizes produce bit-identical structural output and ATR values (verified by the correctness gate and the test suite).

## Scaling with row count (warm)

| Rows | Numba | Numba throughput | NumPy | NumPy throughput |
|---:|---:|---:|---:|---:|
| 25,000 | 452.8 us | 55.21 M/s | 32.99 ms | 757.9 k/s |
| 50,000 | 1.28 ms | 38.98 M/s | 66.93 ms | 747.1 k/s |
| 100,000 | 2.57 ms | 38.84 M/s | 134.75 ms | 742.1 k/s |
| 200,000 | 5.19 ms | 38.50 M/s | 266.89 ms | 749.4 k/s |

## Multi-process throughput (independent copies)

| Processes | Aggregate | Per process | Scaling efficiency | Wall |
|---:|---:|---|---:|---:|
| 1 | 32.87 M/s | 32.87 M/s | 100.0% | 1.846 s |
| 2 | 68.26 M/s | 38.58 M/s, 29.68 M/s | 103.8% | 1.994 s |
| 4 | 104.79 M/s | 22.97 M/s, 26.97 M/s, 24.78 M/s, 30.06 M/s | 79.7% | 2.431 s |
| 8 | 112.81 M/s | 8.13 M/s, 13.00 M/s, 25.31 M/s, 9.67 M/s, 17.26 M/s, 8.12 M/s, 21.57 M/s, 9.76 M/s | 42.9% | 3.451 s |

This measures aggregate throughput for *independent series*. A single price series has a serial dependency between bars, so splitting one series across processes would change the structural result. Efficiency is relative to the 1-process run in this table; the 2.7 ms kernel is short enough that run-to-run variance can nudge a value slightly above 100%.

## Storage: Parquet codecs (100,000 rows)

| Codec | Size | Write | Read median | Read throughput | Ratio vs raw |
|---|---:|---:|---:|---:|---:|
| none | 4.48 MB | 56.07 ms | 3.28 ms | 30.52 M rows/s | 1.02x |
| snappy | 3.30 MB | 55.07 ms | 4.24 ms | 23.57 M rows/s | 1.39x |
| zstd-1 | 2.63 MB | 63.46 ms | 4.24 ms | 23.57 M rows/s | 1.74x |
| zstd-3 | 2.46 MB | 71.38 ms | 3.95 ms | 25.29 M rows/s | 1.86x |
| gzip-6 | 2.36 MB | 317.80 ms | 4.97 ms | 20.11 M rows/s | 1.94x |
| CSV.GZ | 1.78 MB | 824.15 ms | 55.94 ms | 1.79 M rows/s | - |
| SQLite | 7.4 MB | 93.16 ms | 162.16 ms | 0.62 M rows/s | - |

### Full-history read paths (1.7M rows)

| Path | Time | Throughput |
|---|---:|---:|
| Parquet, full read | 55.77 ms | 30.50 M rows/s |
| Parquet, last row group + tail | 14.60 ms | 6.85 M rows/s (incl. 652k-row group read) |
| Parquet, iter_batches 10,000 | 46.47 ms | 36.60 M rows/s |
| Parquet, iter_batches 50,000 | 33.57 ms | 50.66 M rows/s |
| Parquet, iter_batches 100,000 | 28.08 ms | 60.56 M rows/s |
| Parquet, iter_batches 250,000 | 41.45 ms | 41.03 M rows/s |
| CSV.GZ, full read | 830.34 ms | 2.05 M rows/s |
| SQLite, full read | 2.846 s | 0.60 M rows/s |

## Correctness gate

- Structural parity across numpy, pandas, numba, numba_precomputed, numba_chunked_25000: **PASS**
- ATR bit-parity: **PASS**
- unique timestamps: **PASS**
- strictly increasing timestamps: **PASS**
- swing price equals bar extreme: **PASS**
- confirmation never before extreme: **PASS**
- swing types alternate: **PASS**
- trend changes only on confirmations: **PASS**
- no ohlc mutation: **PASS**
- Confirmed swings in the sample: **11,969**, transitions: **6,026**

## Projection to the full history

| Item | Value |
|---|---|
| Best measured engine | `numba` |
| Measured median (100,000 rows) | 2.68 ms |
| Measured throughput | 37.24 M/s |
| Estimated compute for 1,700,699 rows | 45.66 ms |
| Observed peak RSS (sample) | 238.7 MB |
| Sample working set inside that peak | 10.8 MB |
| Fixed process overhead (imports, JIT, loaded frame) | 227.9 MB |
| Theoretical full-history working set | 183.3 MB |
| Projected peak RSS (fixed + full working set) | 411.2 MB |
| Lower-bound estimate (interpreter baseline + working set) | 265.7 MB |
| Recommended chunk if streaming | 5,000 |

> This is a projection. The full 1.7M dataset was NOT processed in this benchmark. Compute is a linear extrapolation of measured throughput; add the Parquet load time (see above) for end-to-end. The main memory figure anchors on the measured sample peak, removes the sample's own working set and adds the theoretical full-history input + output working set (113 bytes/row). The lower bound omits libraries that are loaded at run time, so it is optimistic; allocator fragmentation or keeping the full pandas frame alive can push the real peak higher. Use 5k-50k chunks for a hard memory bound.

## Power and short thermal probe

| Metric | Value |
|---|---|
| Probe duration | 12.0 s |
| Sustained throughput | 38.96 M/s |
| Effective clock (mean / min) | 2000.0 / 2000.0 MHz (WMI nominal; turbo not exposed) |
| Power performance counter | 136%, 197% |
| Max temperature | unavailable (WMI thermal zone not exposed on this image) |
| Core / machine utilisation | 100.0% / 6.25% |

> short load probe; not a sustained thermal-throttling certification
> `PROCTHROTTLEMIN`/`MAX` and the power performance counter are reported from the live system; no power setting was changed by this benchmark.

## Files

- `benchmark_results.json` - every measurement
- `system_profile.json` - hardware / OS / power / library profile
- `../reports/system_optimization_report.md` - final report and recommendations
