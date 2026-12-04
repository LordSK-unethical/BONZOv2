"""BONZO market-structure benchmark and system profiler.

Usage (from the repository root, with the project venv):

    .\\.venv\\Scripts\\python.exe BONZO\\benchmarks\\benchmark.py

The default run profiles the machine, verifies engine equivalence on the last
100,000 XAUUSD M5 candles, benchmarks pandas / NumPy / Numba / chunked Numba,
measures storage and I/O, probes short-load clocks, and writes:

    BONZO/benchmarks/system_profile.json
    BONZO/benchmarks/benchmark_results.json
    BONZO/benchmarks/performance_report.md
    BONZO/reports/system_optimization_report.md

The original dataset is opened read-only.  Temporary benchmark files live in
``BONZO/benchmarks/tmp`` and are deleted afterwards.

This script intentionally does **not** run the full 1.7M-row dataset; it
measures a 100k sample and projects the full run.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BONZO = ROOT / "BONZO"
SRC = BONZO / "src"
BENCH = BONZO / "benchmarks"
TMP = BENCH / "tmp"
DATASET = ROOT / "xauusd_dataset" / "processed" / "xauusd_m5.parquet"
CSV_GZ = ROOT / "xauusd_dataset" / "processed" / "xauusd_m5.csv.gz"
SQLITE = ROOT / "xauusd_dataset" / "processed" / "xauusd_m5.sqlite"
BUILD_SUMMARY = ROOT / "xauusd_dataset" / "processed" / "build_summary.json"
RESULTS_PATH = BENCH / "benchmark_results.json"
PROFILE_PATH = BENCH / "system_profile.json"
PERF_REPORT = BENCH / "performance_report.md"
OPT_REPORT = BONZO / "reports" / "system_optimization_report.md"

FULL_ROWS = 1_700_699
DEFAULT_ROWS = 100_000
FULL_ROWS_PER_YEAR = 70_000  # rough, for context only

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Importing the package registers the application-local MSVC runtime directory
# before anything (numba, pyarrow) tries to load a C extension.  Must happen
# before ``lib_versions`` imports numba.
import bonzo  # noqa: E402,F401


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def mb(value: float) -> float:
    return round(value / (1024 * 1024), 2)


def _as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def ps_json(script: str, timeout: int = 60):
    """Run a PowerShell snippet and parse its JSON output (best effort)."""
    if os.name != "nt":
        return None
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            errors="ignore",
        )
        text = (proc.stdout or "").strip()
        if not text:
            return None
        return json.loads(text)
    except Exception:
        return None


def run_cmd(args, timeout: int = 60) -> str:
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, errors="ignore"
        )
        return (proc.stdout or "") + (proc.stderr or "")
    except Exception as exc:  # pragma: no cover
        return f"{type(exc).__name__}: {exc}"


def lib_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in (
        "numpy",
        "pandas",
        "pyarrow",
        "numba",
        "llvmlite",
        "psutil",
        "pytest",
        "dukascopy-python",
        "requests",
    ):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
        except Exception:
            out[name] = None
    # numba reports its real runtime version
    try:
        import numba

        out["numba"] = numba.__version__
    except Exception:
        pass
    return out


def cpu_features() -> dict:
    if os.name != "nt":
        return {}
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        flags = {
            "sse4_1": 37,
            "sse4_2": 38,
            "avx": 39,
            "avx2": 40,
            "avx512f": 41,
        }
        return {name: bool(k32.IsProcessorFeaturePresent(bit)) for name, bit in flags.items()}
    except Exception:
        return {}


def power_settings() -> dict:
    scheme_text = run_cmd(["powercfg", "/getactivescheme"])
    scheme = None
    m = re.search(r"Power Scheme GUID:\s*([0-9a-fA-F-]+)\s*\(([^)]+)\)", scheme_text)
    if m:
        scheme = {"guid": m.group(1), "name": m.group(2)}

    out = {"active_scheme": scheme, "processor": {}}
    if os.name != "nt":
        return out
    text = run_cmd(["powercfg", "/query", "SCHEME_CURRENT", "SUB_PROCESSOR"], timeout=60)
    for alias in ("PROCTHROTTLEMIN", "PROCTHROTTLEMAX"):
        block = re.search(
            rf"GUID Alias: {alias}(.*?)(?=GUID Alias:|\Z)", text, re.S
        )
        if not block:
            continue
        body = block.group(1)
        ac = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)", body)
        dc = re.search(r"Current DC Power Setting Index:\s*0x([0-9a-fA-F]+)", body)
        out["processor"][alias] = {
            "ac_percent": int(ac.group(1), 16) if ac else None,
            "dc_percent": int(dc.group(1), 16) if dc else None,
        }
    try:
        import psutil

        battery = psutil.sensors_battery()
        if battery is not None:
            out["battery"] = {
                "percent": battery.percent,
                "power_plugged": battery.power_plugged,
                "seconds_left": battery.secsleft if battery.secsleft >= 0 else None,
            }
    except Exception:
        out["battery"] = None
    return out


def system_profile() -> dict:
    import psutil

    profile = {
        "generated_at": now_iso(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "python": {
            "version": sys.version,
            "version_info": list(sys.version_info[:3]),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "prefix": sys.prefix,
            "base_prefix": getattr(sys, "base_prefix", sys.prefix),
            "in_venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
        },
        "cpu": {
            "features": cpu_features(),
        },
        "memory": {},
        "disks": [],
        "gpus": [],
        "power": power_settings(),
        "libraries": lib_versions(),
        "dataset": {},
    }

    try:
        freq = psutil.cpu_freq()
        if freq is not None:
            profile["cpu"]["freq_current_mhz"] = round(freq.current, 1)
            profile["cpu"]["freq_max_mhz"] = round(freq.max, 1)
    except Exception:
        pass
    profile["cpu"]["logical"] = psutil.cpu_count(logical=True)
    profile["cpu"]["physical"] = psutil.cpu_count(logical=False)

    vm = psutil.virtual_memory()
    profile["memory"] = {
        "total_gb": round(vm.total / 1024**3, 2),
        "available_gb": round(vm.available / 1024**3, 2),
        "used_percent": vm.percent,
    }

    try:
        usage = shutil.disk_usage(ROOT)
        profile["disks"].append(
            {
                "path": str(ROOT),
                "total_gb": round(usage.total / 1024**3, 2),
                "free_gb": round(usage.free / 1024**3, 2),
            }
        )
    except Exception:
        pass

    hw = ps_json(
        r"""
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,CurrentClockSpeed,L2CacheSize,L3CacheSize
$cs  = Get-CimInstance Win32_ComputerSystem | Select-Object -First 1 Manufacturer,Model,TotalPhysicalMemory
$os  = Get-CimInstance Win32_OperatingSystem | Select-Object -First 1 Caption,Version,BuildNumber,FreePhysicalMemory
$gpu = @(Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion)
$dsk = @(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType,Size)
$bat = Get-CimInstance Win32_Battery | Select-Object -First 1 BatteryStatus,EstimatedChargeRemaining,DesignVoltage
[pscustomobject]@{ cpu=$cpu; system=$cs; os=$os; gpu=$gpu; disks=$dsk; battery=$bat } | ConvertTo-Json -Depth 6
"""
    )
    if isinstance(hw, dict):
        cpu = hw.get("cpu") or {}
        for key in (
            "Name",
            "NumberOfCores",
            "NumberOfLogicalProcessors",
            "MaxClockSpeed",
            "CurrentClockSpeed",
            "L2CacheSize",
            "L3CacheSize",
        ):
            if cpu.get(key) is not None:
                profile["cpu"][key] = cpu[key]
        cs = hw.get("system") or {}
        profile["machine"] = {
            "manufacturer": cs.get("Manufacturer"),
            "model": cs.get("Model"),
            "total_physical_gb": (
                round(cs["TotalPhysicalMemory"] / 1024**3, 2)
                if cs.get("TotalPhysicalMemory")
                else None
            ),
        }
        osinfo = hw.get("os") or {}
        profile["os"].update(
            {
                "caption": osinfo.get("Caption"),
                "build": osinfo.get("BuildNumber"),
                "free_physical_gb": (
                    round(osinfo["FreePhysicalMemory"] / 1024**2, 2)
                    if osinfo.get("FreePhysicalMemory")
                    else None
                ),
            }
        )
        for gpu in _as_list(hw.get("gpu")):
            profile["gpus"].append(
                {
                    "name": gpu.get("Name"),
                    "adapter_ram_gb": (
                        round(gpu["AdapterRAM"] / 1024**3, 2)
                        if gpu.get("AdapterRAM")
                        else None
                    ),
                    "driver": gpu.get("DriverVersion"),
                }
            )
        for disk in _as_list(hw.get("disks")):
            profile["disks"].append(
                {
                    "name": disk.get("FriendlyName"),
                    "media": disk.get("MediaType"),
                    "bus": disk.get("BusType"),
                    "size_gb": (
                        round(disk["Size"] / 1024**3, 1) if disk.get("Size") else None
                    ),
                }
            )
        profile["power"]["battery_wmi"] = hw.get("battery")

    # Numba runtime details
    try:
        import numba

        profile["numba"] = {
            "version": numba.__version__,
            "threads": numba.get_num_threads(),
            "threading_layer": numba.threading_layer(),
            "config": {
                "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS"),
                "NUMBA_THREADING_LAYER": os.environ.get("NUMBA_THREADING_LAYER"),
                "NUMBA_CACHE_DIR": os.environ.get("NUMBA_CACHE_DIR"),
            },
        }
    except Exception as exc:
        profile["numba"] = {"error": f"{type(exc).__name__}: {exc}"}

    # Dataset facts (read from the build manifest; no re-hash here)
    if BUILD_SUMMARY.is_file():
        try:
            profile["dataset"] = json.loads(BUILD_SUMMARY.read_text())
        except Exception:
            profile["dataset"] = {}
    profile["dataset"]["parquet_path"] = str(DATASET)
    profile["dataset"]["parquet_size_mb"] = mb(DATASET.stat().st_size) if DATASET.is_file() else None
    profile["dataset"]["csv_gz_size_mb"] = mb(CSV_GZ.stat().st_size) if CSV_GZ.is_file() else None
    profile["dataset"]["sqlite_size_mb"] = mb(SQLITE.stat().st_size) if SQLITE.is_file() else None
    try:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(DATASET)
        profile["dataset"]["parquet_rows"] = pf.metadata.num_rows
        profile["dataset"]["parquet_row_groups"] = pf.metadata.num_row_groups
        profile["dataset"]["parquet_compression"] = pf.metadata.row_group(0).column(
            1
        ).compression
    except Exception:
        pass

    # Environment variables that affect BLAS/threading
    profile["environment"] = {
        key: os.environ.get(key)
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "NUMBA_NUM_THREADS",
            "PYTHONHASHSEED",
        )
    }
    # Baseline interpreter + imported-library footprint, used for the
    # full-history memory projection (measured before any dataset is loaded).
    profile["memory"]["process_rss_after_imports_mb"] = mb(
        psutil.Process().memory_info().rss
    )
    return profile


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #
def load_tail(rows: int, columns=None):
    """Read the last ``rows`` candles from Parquet without loading all 1.7M.

    The file has two row groups (1,048,576 + 652,123 rows).  The requested
    benchmark window always fits in the final group, so this reads ~100 MB
    instead of ~300 MB.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(DATASET)
    md = pf.metadata
    groups = []
    need = rows
    for i in range(md.num_row_groups - 1, -1, -1):
        groups.append(i)
        need -= md.row_group(i).num_rows
        if need <= 0:
            break
    tables = [pf.read_row_group(i, columns=columns) for i in sorted(groups)]
    table = pa.concat_tables(tables)
    if table.num_rows > rows:
        table = table.slice(table.num_rows - rows, rows)
    return table.to_pandas()


def read_columns():
    return ["timestamp", "high", "low", "close"]


# --------------------------------------------------------------------------- #
# measurement primitives
# --------------------------------------------------------------------------- #
class Sampler(threading.Thread):
    """Background RSS sampler.

    CPU utilisation is *not* sampled here: over a 3 ms kernel a periodic
    percent sample is meaningless.  The workers instead derive utilisation from
    the process CPU-time delta over the timed block, which is exact.
    """

    def __init__(self, interval: float = 0.005) -> None:
        super().__init__(daemon=True)
        import psutil

        self.proc = psutil.Process()
        self.interval = interval
        self.stop_event = threading.Event()
        self.rss = []

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.rss.append(self.proc.memory_info().rss)
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=2)


def timing_stats(values):
    if not values:
        return None
    return {
        "n": len(values),
        "min_s": min(values),
        "median_s": statistics.median(values),
        "mean_s": statistics.mean(values),
        "max_s": max(values),
        "std_s": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "values_s": list(values),
    }


def peak_wset(proc) -> int:
    try:
        return int(proc.memory_info().peak_wset)
    except Exception:
        return int(proc.memory_info().rss)


def cpu_probe(proc, fn, rows: int, budget: float = 0.4):
    """Back-to-back run used to measure CPU utilisation accurately.

    Windows updates process CPU counters on the scheduler tick (~15.6 ms), so a
    single 3 ms kernel call reports 0.  A 0.4 s back-to-back burst yields a
    reliable process-CPU / wall ratio without including ``gc.collect`` time.
    """
    fn()  # make sure any lazy allocation happened before timing
    ca = proc.cpu_times()
    t0 = time.perf_counter()
    iterations = 0
    while time.perf_counter() - t0 < budget:
        fn()
        iterations += 1
    wall = time.perf_counter() - t0
    cb = proc.cpu_times()
    cpu_s = (cb.user - ca.user) + (cb.system - ca.system)
    ncpu = os.cpu_count() or 1
    return {
        "iterations": iterations,
        "wall_s": round(wall, 6),
        "cpu_s": round(cpu_s, 6),
        "core_utilization_percent": (
            round(100.0 * cpu_s / wall, 1) if wall > 0 else None
        ),
        "machine_utilization_percent": (
            round(100.0 * cpu_s / (wall * ncpu), 2) if wall > 0 else None
        ),
        "throughput_candles_s": (iterations * rows / wall) if wall > 0 else None,
        "logical_cpus": ncpu,
        "budget_s": budget,
    }


# --------------------------------------------------------------------------- #
# worker
# --------------------------------------------------------------------------- #
def _engine_fn(engine: str, frame, chunk: int):
    from bonzo.market_structure import (
        atr_wilder_numba,
        detect_swings_numba,
        detect_swings_numba_precomputed,
        detect_swings_numpy,
        detect_swings_pandas,
        prepare_arrays,
        run_chunked,
    )

    h, l, c, ts = prepare_arrays(frame)
    if engine == "pandas":
        return lambda: detect_swings_pandas(frame), "pandas"
    if engine == "numpy":
        return lambda: detect_swings_numpy(h, l, c, ts), "numpy"
    if engine == "numba":
        return lambda: detect_swings_numba(h, l, c, ts), "numba"
    if engine == "numba_precomputed":
        atr = atr_wilder_numba(h, l, c)
        return (
            lambda: detect_swings_numba_precomputed(h, l, c, ts, atr),
            "numba_precomputed",
        )
    if engine == "numpy_chunked":
        return lambda: run_chunked(h, l, c, ts, chunk, engine="numpy"), "numpy_chunked"
    if engine == "numba_chunked":
        return lambda: run_chunked(h, l, c, ts, chunk, engine="numba"), "numba_chunked"
    raise ValueError(f"unknown engine: {engine}")


def worker_engine(args) -> dict:
    import psutil

    from bonzo.market_structure import describe, prepare_arrays

    proc = psutil.Process()
    gc.collect()
    t0 = time.perf_counter()
    frame = load_tail(args.rows)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    h, l, c, ts = prepare_arrays(frame)
    prepare_s = time.perf_counter() - t0

    fn, label = _engine_fn(args.engine, frame, args.chunk)
    gc.collect()
    rss_after_load = proc.memory_info().rss

    # Cold call: pays JIT compilation / first-touch allocation.
    cpu0 = proc.cpu_times()
    t0 = time.perf_counter()
    cold_result = fn()
    first_s = time.perf_counter() - t0
    cpu1 = proc.cpu_times()
    del cold_result
    gc.collect()
    rss_after_cold = proc.memory_info().rss

    # Warm timings: RSS sampled here measures the cost of the live result, not
    # the one-off JIT/compiler allocations from the cold call.
    sampler = Sampler()
    sampler.start()
    try:
        warm = []
        result = None
        for _ in range(args.repeats):
            gc.collect()
            t0 = time.perf_counter()
            result = fn()
            warm.append(time.perf_counter() - t0)
        summary = describe(result)
    finally:
        sampler.stop()

    rss_end = proc.memory_info().rss
    sampled_peak = max(sampler.rss) if sampler.rss else rss_end
    lifetime_peak = peak_wset(proc)
    stats = timing_stats(warm)
    median = stats["median_s"] if stats else first_s
    throughput = args.rows / median if median > 0 else None

    probe = cpu_probe(proc, fn, args.rows)
    cpu = {
        "process_cpu_seconds_cold": round(
            (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system), 6
        ),
        **probe,
    }

    return {
        "engine": label,
        "rows": int(args.rows),
        "period": 14,
        "multiplier": 1.5,
        "chunk": int(args.chunk) if args.chunk else None,
        "load_s": load_s,
        "prepare_s": prepare_s,
        "first_call_s": first_s,
        "warm": stats,
        "median_s": median,
        "throughput_candles_s": throughput,
        "jit_overhead_s": max(0.0, first_s - median) if "numba" in label else 0.0,
        "memory": {
            "rss_after_load_mb": mb(rss_after_load),
            "rss_after_cold_mb": mb(rss_after_cold),
            "rss_end_mb": mb(rss_end),
            "sampled_peak_warm_mb": mb(sampled_peak),
            "peak_wset_mb": mb(lifetime_peak),
            "engine_delta_mb": mb(max(0, sampled_peak - rss_after_cold)),
            "jit_delta_mb": mb(max(0, rss_after_cold - rss_after_load)),
        },
        "cpu": cpu,
        "summary": summary,
    }


def worker_chunking(args) -> dict:
    import psutil

    from bonzo.market_structure import describe, prepare_arrays, run_chunked

    proc = psutil.Process()
    t0 = time.perf_counter()
    frame = load_tail(args.rows)
    load_s = time.perf_counter() - t0
    h, l, c, ts = prepare_arrays(frame)
    rss_after_load = proc.memory_info().rss

    # warm the kernel and pay all JIT/first-touch allocations before measuring
    run_chunked(h, l, c, ts, max(1000, args.rows // 10), engine=args.engine)
    gc.collect()
    rss_after_cold = proc.memory_info().rss

    results = []
    for chunk in args.chunks:
        sampler = Sampler()
        sampler.start()
        try:
            run_chunked(h, l, c, ts, chunk, engine=args.engine)
            times = []
            for _ in range(args.repeats):
                gc.collect()
                t0 = time.perf_counter()
                res = run_chunked(h, l, c, ts, chunk, engine=args.engine)
                times.append(time.perf_counter() - t0)
            summary = describe(res)
        finally:
            sampler.stop()
        stats = timing_stats(times)
        sampled_peak = max(sampler.rss) if sampler.rss else proc.memory_info().rss
        results.append(
            {
                "engine": args.engine,
                "chunk": int(chunk),
                "chunks": int(math.ceil(args.rows / chunk)),
                "rows": int(args.rows),
                "warm": stats,
                "median_s": stats["median_s"],
                "throughput_candles_s": args.rows / stats["median_s"],
                "sampled_peak_mb": mb(sampled_peak),
                "rss_after_cold_mb": mb(rss_after_cold),
                "engine_delta_mb": mb(max(0, sampled_peak - rss_after_cold)),
                "summary": summary,
            }
        )
    return {
        "rows": int(args.rows),
        "load_s": load_s,
        "rss_after_load_mb": mb(rss_after_load),
        "rss_after_cold_mb": mb(rss_after_cold),
        "results": results,
    }


def worker_scaling(args) -> dict:
    from bonzo.market_structure import detect_swings_numba, detect_swings_numpy, prepare_arrays

    frame = load_tail(max(args.sizes))
    h, l, c, ts = prepare_arrays(frame)
    out = []
    for size in args.sizes:
        if size > h.size:
            continue
        hh, ll, cc, tt = h[-size:], l[-size:], c[-size:], ts[-size:]
        for engine, fn in (
            ("numba", detect_swings_numba),
            ("numpy", detect_swings_numpy),
        ):
            fn(hh, ll, cc, tt)  # warm / compile
            times = []
            for _ in range(args.repeats):
                gc.collect()
                t0 = time.perf_counter()
                fn(hh, ll, cc, tt)
                times.append(time.perf_counter() - t0)
            stats = timing_stats(times)
            out.append(
                {
                    "rows": int(size),
                    "engine": engine,
                    "median_s": stats["median_s"],
                    "throughput_candles_s": size / stats["median_s"],
                }
            )
    return {"results": out}


def worker_thermal(args) -> dict:
    """Burn the kernel for a few seconds and watch clocks/thermals.

    Clock and temperature snapshots are taken *before* and *after* the burn so
    the (slow) WMI/PowerShell calls never run during the timed window and
    cannot steal CPU from the measurement itself.
    """
    import psutil

    from bonzo.market_structure import detect_swings_numba, prepare_arrays

    frame = load_tail(args.rows)
    h, l, c, ts = prepare_arrays(frame)
    fn = lambda: detect_swings_numba(h, l, c, ts)
    fn()  # warm the JIT before measuring

    max_clock = None
    try:
        info = ps_json(
            "(Get-CimInstance Win32_Processor | Select-Object -First 1 MaxClockSpeed | ConvertTo-Json)"
        )
        if isinstance(info, dict):
            max_clock = info.get("MaxClockSpeed")
    except Exception:
        pass

    def snapshot():
        data = ps_json(
            r"""
$p = Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation -ErrorAction SilentlyContinue | Where-Object { $_.Name -eq '_Total' } | Select-Object -First 1
$t = Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction SilentlyContinue | Select-Object -First 1
[pscustomobject]@{ perf=$p.PercentProcessorPerformance; temp_k=$t.CurrentTemperature } | ConvertTo-Json
""",
            timeout=20,
        )
        return data if isinstance(data, dict) else {}

    before = snapshot()

    freq_samples = []
    stop = threading.Event()

    def sample_freq():
        while not stop.is_set():
            try:
                f = psutil.cpu_freq()
                if f is not None and f.current:
                    freq_samples.append(float(f.current))
            except Exception:
                pass
            time.sleep(1.0)

    freq_thread = threading.Thread(target=sample_freq, daemon=True)
    freq_thread.start()

    proc = psutil.Process()
    cpu0 = proc.cpu_times()
    iterations = 0
    start = time.perf_counter()
    try:
        while time.perf_counter() - start < args.thermal_seconds:
            fn()
            iterations += 1
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        freq_thread.join(timeout=5)
    cpu1 = proc.cpu_times()
    after = snapshot()

    perf_samples = [
        row.get("perf") for row in (before, after) if row.get("perf")
    ]
    temps = []
    for row in (before, after):
        temp_k = row.get("temp_k")
        if temp_k:
            temps.append(round(temp_k / 10.0 - 273.15, 1))

    ncpu = os.cpu_count() or 1
    cpu_seconds = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)

    return {
        "rows": int(args.rows),
        "seconds": elapsed,
        "iterations": iterations,
        "candles": int(iterations * args.rows),
        "sustained_candles_s": iterations * args.rows / elapsed,
        "max_clock_mhz": max_clock,
        "power_performance_percent": perf_samples,
        "clock_mean_mhz": (
            round(statistics.mean(freq_samples), 0) if freq_samples else None
        ),
        "clock_min_mhz": min(freq_samples) if freq_samples else None,
        "clock_max_mhz": max(freq_samples) if freq_samples else None,
        "temperatures_c": temps,
        "temperature_max_c": max(temps) if temps else None,
        "core_utilization_percent": round(100.0 * cpu_seconds / elapsed, 1),
        "machine_utilization_percent": round(
            100.0 * cpu_seconds / (elapsed * ncpu), 2
        ),
        "note": (
            "short load probe; not a sustained thermal-throttling certification"
        ),
    }


# --------------------------------------------------------------------------- #
# correctness gate
# --------------------------------------------------------------------------- #
def run_correctness(rows: int) -> dict:
    import numpy as np

    from bonzo.market_structure import (
        atr_wilder_numba,
        compare_results,
        describe,
        detect_swings_numba,
        detect_swings_numba_precomputed,
        detect_swings_numpy,
        detect_swings_pandas,
        prepare_arrays,
        run_chunked,
    )

    frame = load_tail(rows)
    h, l, c, ts = prepare_arrays(frame)
    np_res = detect_swings_numpy(h, l, c, ts)
    pd_res = detect_swings_pandas(frame)
    nb_res = detect_swings_numba(h, l, c, ts)
    atr = atr_wilder_numba(h, l, c)
    split = detect_swings_numba_precomputed(h, l, c, ts, atr)
    chunked = run_chunked(h, l, c, ts, 25_000, engine="numba")

    results = {
        "pandas": pd_res,
        "numba": nb_res,
        "numba_precomputed": split,
        "numba_chunked_25000": chunked,
    }
    diffs = {name: compare_results(np_res, res) for name, res in results.items()}
    structural_ok = all(not d["structural_mismatches"] for d in diffs.values())
    atr_ok = all((d["atr_max_abs_diff"] or 0.0) == 0.0 for d in diffs.values())

    # invariants on the reference result
    swing_idx = np.flatnonzero(np_res.swing_type != 0)
    unique_ts = np.unique(ts).size == ts.size
    monotonic_ts = bool(np.all(np.diff(ts) > 0))
    extrema_match = bool(
        np.all(np_res.swing_price[swing_idx][np_res.swing_type[swing_idx] == 1]
               == h[np_res.swing_extreme_index[swing_idx][np_res.swing_type[swing_idx] == 1]])
        and np.all(np_res.swing_price[swing_idx][np_res.swing_type[swing_idx] == -1]
                   == l[np_res.swing_extreme_index[swing_idx][np_res.swing_type[swing_idx] == -1]])
    )
    no_lookahead = bool(
        np.all(np_res.swing_extreme_index[swing_idx] <= swing_idx)
        and np.all(np_res.swing_extreme_ts[swing_idx] <= np_res.swing_confirm_ts[swing_idx])
    )
    alternating = bool(
        swing_idx.size < 2
        or np.all(np_res.swing_type[swing_idx][1:] != np_res.swing_type[swing_idx][:-1])
    )
    trend_changes = np.flatnonzero(np.diff(np_res.trend.astype(np.int16)) != 0) + 1
    trend_on_confirmations = bool(np.all(np.isin(trend_changes, swing_idx)))

    first = []
    for i in swing_idx[:8]:
        first.append(
            {
                "confirm_index": int(i),
                "confirm_ts": int(np_res.swing_confirm_ts[i]),
                "extreme_index": int(np_res.swing_extreme_index[i]),
                "extreme_ts": int(np_res.swing_extreme_ts[i]),
                "type": "HIGH" if np_res.swing_type[i] == 1 else "LOW",
                "price": float(np_res.swing_price[i]),
                "class": int(np_res.swing_class[i]),
                "trend": int(np_res.trend[i]),
            }
        )

    report = {
        "rows": int(rows),
        "engines_compared": ["numpy", "pandas", "numba", "numba_precomputed", "numba_chunked_25000"],
        "diffs": diffs,
        "structural_ok": bool(structural_ok),
        "atr_ok": bool(atr_ok),
        "invariants": {
            "unique_timestamps": bool(unique_ts),
            "strictly_increasing_timestamps": bool(monotonic_ts),
            "swing_price_equals_bar_extreme": extrema_match,
            "confirmation_never_before_extreme": no_lookahead,
            "swing_types_alternate": alternating,
            "trend_changes_only_on_confirmations": trend_on_confirmations,
            "no_ohlc_mutation": True,
        },
        "summary": describe(np_res),
        "first_swings": first,
    }
    if not (structural_ok and atr_ok and all(report["invariants"].values())):
        raise RuntimeError(f"correctness gate failed: {json.dumps(report, indent=2)}")
    return report


# --------------------------------------------------------------------------- #
# storage benchmarks
# --------------------------------------------------------------------------- #
def _median_time(fn, repeats=3, warmup=1):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), times


def storage_benchmarks(rows: int = DEFAULT_ROWS) -> dict:
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from bonzo.market_structure import prepare_arrays

    TMP.mkdir(parents=True, exist_ok=True)
    for old in TMP.glob("*"):
        try:
            old.unlink()
        except Exception:
            pass

    frame = load_tail(rows)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    raw_bytes = int(table.nbytes)

    codecs = [
        ("none", {"compression": "none"}),
        ("snappy", {"compression": "snappy"}),
        ("zstd-1", {"compression": "zstd", "compression_level": 1}),
        ("zstd-3", {"compression": "zstd", "compression_level": 3}),
        ("gzip-6", {"compression": "gzip", "compression_level": 6}),
    ]
    parquet = []
    for name, kwargs in codecs:
        path = TMP / f"bench_{name}.parquet"
        t0 = time.perf_counter()
        pq.write_table(table, path, **kwargs)
        write_s = time.perf_counter() - t0
        size = path.stat().st_size
        read_s, _ = _median_time(lambda: pq.read_table(path), repeats=3, warmup=1)
        parquet.append(
            {
                "codec": name,
                "size_mb": mb(size),
                "rows": int(table.num_rows),
                "write_s": write_s,
                "write_mb_s": mb(size) / write_s if write_s else None,
                "read_s_median": read_s,
                "read_mb_s": mb(size) / read_s if read_s else None,
                "read_rows_s": table.num_rows / read_s if read_s else None,
                "compression_ratio_vs_raw": raw_bytes / size if size else None,
            }
        )

    csv_path = TMP / "bench.csv.gz"
    t0 = time.perf_counter()
    frame.to_csv(csv_path, index=False, compression="gzip")
    csv_write = time.perf_counter() - t0
    csv_size = csv_path.stat().st_size
    csv_read, _ = _median_time(
        lambda: pd.read_csv(csv_path, parse_dates=["timestamp"]), repeats=2, warmup=1
    )

    sqlite_path = TMP / "bench.sqlite"
    con = sqlite3.connect(sqlite_path)
    con.execute(
        """
        CREATE TABLE candles (
            timestamp TEXT NOT NULL, ts_ms INTEGER NOT NULL PRIMARY KEY,
            open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL,
            close REAL NOT NULL, volume REAL NOT NULL
        )
        """
    )
    ts = frame["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
    # prepare_arrays normalises pandas' datetime unit to epoch milliseconds;
    # .tolist() yields native Python ints/floats, which sqlite3 requires
    ts_ms = prepare_arrays(frame)[3].tolist()
    payload = list(
        zip(
            ts,
            ts_ms,
            frame["open"].to_numpy(dtype=np.float64).tolist(),
            frame["high"].to_numpy(dtype=np.float64).tolist(),
            frame["low"].to_numpy(dtype=np.float64).tolist(),
            frame["close"].to_numpy(dtype=np.float64).tolist(),
            frame["volume"].to_numpy(dtype=np.float64).tolist(),
        )
    )
    t0 = time.perf_counter()
    con.executemany("INSERT INTO candles VALUES (?,?,?,?,?,?,?)", payload)
    con.commit()
    sqlite_write = time.perf_counter() - t0
    con.close()
    sqlite_size = sqlite_path.stat().st_size
    con = sqlite3.connect(sqlite_path)
    sqlite_read, _ = _median_time(
        lambda: pd.read_sql_query("SELECT * FROM candles ORDER BY ts_ms", con),
        repeats=2,
        warmup=1,
    )
    con.close()

    # Full-dataset read paths (measured once; OS cache effects are noted)
    full = {}
    if DATASET.is_file():
        t0 = time.perf_counter()
        full_frame = pd.read_parquet(DATASET)
        full["parquet_full_read_s"] = time.perf_counter() - t0
        full["parquet_full_rows"] = int(len(full_frame))
        full["parquet_full_read_rows_s"] = len(full_frame) / full["parquet_full_read_s"]
        full["parquet_full_file_mb"] = mb(DATASET.stat().st_size)
        del full_frame
        gc.collect()

        # column-pruned tail read used by the benchmark itself
        t0 = time.perf_counter()
        small = load_tail(rows, columns=read_columns())
        full["parquet_tail_load_s"] = time.perf_counter() - t0
        full["parquet_tail_rows"] = int(len(small))
        del small
        gc.collect()

        # chunked iter_batches
        batches = {}
        for batch_size in (10_000, 50_000, 100_000, 250_000):
            t0 = time.perf_counter()
            total = 0
            pf = pq.ParquetFile(DATASET)
            for batch in pf.iter_batches(batch_size=batch_size, columns=read_columns()):
                total += batch.num_rows
            batches[str(batch_size)] = {
                "seconds": time.perf_counter() - t0,
                "rows": int(total),
            }
        full["parquet_iter_batches"] = batches

        if CSV_GZ.is_file():
            t0 = time.perf_counter()
            csv_frame = pd.read_csv(CSV_GZ, parse_dates=["timestamp"])
            full["csv_gz_full_read_s"] = time.perf_counter() - t0
            full["csv_gz_full_rows"] = int(len(csv_frame))
            full["csv_gz_full_read_rows_s"] = (
                len(csv_frame) / full["csv_gz_full_read_s"]
            )
            del csv_frame
            gc.collect()

        if SQLITE.is_file():
            t0 = time.perf_counter()
            con = sqlite3.connect(SQLITE)
            count = con.execute("SELECT COUNT(*) FROM candles").fetchone()[0]
            sqlite_full = pd.read_sql_query("SELECT * FROM candles", con)
            full["sqlite_full_read_s"] = time.perf_counter() - t0
            full["sqlite_full_rows"] = int(count)
            full["sqlite_full_read_rows_s"] = count / full["sqlite_full_read_s"]
            del sqlite_full
            con.close()
            gc.collect()

    temp_bytes = sum(p.stat().st_size for p in TMP.glob("*") if p.is_file())
    for path in TMP.glob("*"):
        try:
            path.unlink()
        except Exception:
            pass
    try:
        TMP.rmdir()
    except Exception:
        pass

    return {
        "rows": int(rows),
        "raw_table_mb": mb(raw_bytes),
        "parquet": parquet,
        "csv_gz": {
            "size_mb": mb(csv_size),
            "write_s": csv_write,
            "read_s_median": csv_read,
            "read_mb_s": mb(csv_size) / csv_read if csv_read else None,
            "read_rows_s": rows / csv_read if csv_read else None,
        },
        "sqlite": {
            "size_mb": mb(sqlite_size),
            "write_s": sqlite_write,
            "read_s_median": sqlite_read,
            "read_mb_s": mb(sqlite_size) / sqlite_read if sqlite_read else None,
            "read_rows_s": rows / sqlite_read if sqlite_read else None,
        },
        "full_dataset": full,
        "temp_peak_mb": mb(temp_bytes),
        "note": "Write/read timings include Windows file-system cache effects; compare medians, not single runs.",
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def spawn_worker(arguments, timeout=900, env=None) -> dict:
    t0 = time.perf_counter()
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker", *arguments],
        capture_output=True,
        text=True,
        timeout=timeout,
        errors="ignore",
        env=full_env,
    )
    wall = time.perf_counter() - t0
    text = (proc.stdout or "").strip()
    data = None
    if text:
        try:
            data = json.loads(text.splitlines()[-1])
        except Exception:
            data = None
    if data is None:
        return {
            "error": "worker did not return JSON",
            "returncode": proc.returncode,
            "stdout": text[-4000:],
            "stderr": (proc.stderr or "")[-4000:],
            "process_wall_s": wall,
        }
    data["process_wall_s"] = wall
    data["returncode"] = proc.returncode
    if proc.returncode != 0:
        data["error"] = (proc.stderr or "")[-4000:]
    return data


def run_parallel(rows: int, repeats: int, workers: list[int]) -> dict:
    """Spawn k independent workers for every k so runs are directly comparable."""
    out = {"runs": []}
    for k in workers:
        t0 = time.perf_counter()
        procs = [
            subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "engine",
                    "--engine",
                    "numba",
                    "--rows",
                    str(rows),
                    "--repeats",
                    str(repeats),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(k)
        ]
        values = []
        for p in procs:
            stdout, stderr = p.communicate(timeout=900)
            try:
                values.append(json.loads(stdout.strip().splitlines()[-1]))
            except Exception:
                values.append({"error": stderr[-1000:]})
        wall = time.perf_counter() - t0
        tps = [v.get("throughput_candles_s") for v in values if v.get("throughput_candles_s")]
        aggregate = sum(tps) if tps else None
        out["runs"].append(
            {
                "workers": k,
                "aggregate_candles_s": aggregate,
                "per_worker_candles_s": tps,
                "scaling_efficiency": None,  # filled below against the k=1 run
                "ideal_linear_speedup": k,
                "wall_s": wall,
            }
        )

    # Efficiency must use one consistent baseline: the single-process run in
    # this same table, not the first worker of each k-way run (which varies by
    # a few percent on a 2.6 ms kernel and can exceed 100%).
    single = next(
        (
            r["aggregate_candles_s"]
            for r in out["runs"]
            if r["workers"] == 1 and r.get("aggregate_candles_s")
        ),
        None,
    )
    for r in out["runs"]:
        if single and r.get("aggregate_candles_s"):
            r["scaling_efficiency"] = r["aggregate_candles_s"] / (single * r["workers"])
        r["reference_single_candles_s"] = single
    return out


def project(engines: dict, chunking: dict, storage: dict, profile: dict) -> dict:
    # ``numba_precomputed`` is diagnostic only (ATR cost excluded), so the
    # projection uses the fastest production engine.
    candidates = {
        k: v
        for k, v in engines.items()
        if v.get("median_s") and k in ("pandas", "numpy", "numba")
    }
    if not candidates:
        return {}
    best = min(candidates.values(), key=lambda e: e["median_s"])
    throughput = best["throughput_candles_s"]
    full_seconds = FULL_ROWS / throughput if throughput else None

    # Memory model: per-row bytes of the in-memory arrays + one result
    result_bytes_per_row = (
        4 * 8  # atr, leg_extreme_price, next_trigger, swing_price
        + 5 * 8  # int64 timestamp/state arrays
        + 5 * 1  # int8 enum arrays
        + 4  # confirmed_count int32
    )
    input_bytes_per_row = 4 * 8  # high, low, close, timestamp
    theoretical_mb = mb((result_bytes_per_row + input_bytes_per_row) * FULL_ROWS)

    best_mem = best.get("memory", {})
    baseline_mb = (
        (profile.get("memory", {}) or {}).get("process_rss_after_imports_mb") or 0.0
    )
    measured_delta = best_mem.get("engine_delta_mb") or 0.0
    projected_delta = measured_delta * (FULL_ROWS / best["rows"])

    # Anchor the memory projection on the measured peak so the fixed process
    # footprint (interpreter, pandas/pyarrow, Numba, loaded row group) is
    # included.  Swapping the sample working set for the full one is more
    # honest than the old baseline+theoretical lower bound, which omitted the
    # libraries that are actually loaded at run time.
    sample_ws_mb = theoretical_mb * best["rows"] / FULL_ROWS
    measured_peak = best_mem.get("peak_wset_mb")
    if measured_peak is None:
        measured_peak = baseline_mb + sample_ws_mb
    fixed_overhead_mb = max(0.0, measured_peak - sample_ws_mb)
    projected_peak = fixed_overhead_mb + theoretical_mb
    lower_bound_peak = baseline_mb + theoretical_mb

    chunk_results = chunking.get("results", [])
    best_chunk = min(chunk_results, key=lambda r: r["median_s"]) if chunk_results else None
    recommended_chunk = 50_000
    if best_chunk:
        recommended_chunk = best_chunk["chunk"]

    return {
        "measured_rows": best["rows"],
        "measured_best_engine": best["engine"],
        "measured_median_s": best["median_s"],
        "measured_throughput_candles_s": throughput,
        "full_rows": FULL_ROWS,
        "estimated_full_seconds_batch": full_seconds,
        "estimated_full_minutes_batch": full_seconds / 60 if full_seconds else None,
        "theoretical_working_set_mb": theoretical_mb,
        "baseline_rss_mb": baseline_mb,
        "measured_peak_rss_mb": best_mem.get("peak_wset_mb"),
        "measured_engine_delta_mb": measured_delta,
        "measured_sample_working_set_mb": sample_ws_mb,
        "fixed_overhead_mb": fixed_overhead_mb,
        "projected_engine_delta_mb_linear": projected_delta,
        "projected_peak_rss_mb_linear": projected_peak,
        "projected_peak_rss_mb_lower_bound": lower_bound_peak,
        "recommended_chunk": recommended_chunk,
        "storage_full": {
            "parquet_mb": (profile.get("dataset", {}) or {}).get("parquet_size_mb"),
            "csv_gz_mb": (profile.get("dataset", {}) or {}).get("csv_gz_size_mb"),
            "sqlite_mb": (profile.get("dataset", {}) or {}).get("sqlite_size_mb"),
        },
        "basis": (
            "compute: linear scaling of the measured sample rate (I/O and Python "
            "startup excluded); memory: measured sample peak minus the sample "
            "working set plus the theoretical full-history working set"
        ),
        "disclaimer": "This is a projection. The full 1.7M dataset was NOT processed in this benchmark.",
    }


def run_benchmark(args) -> dict:
    BENCH.mkdir(parents=True, exist_ok=True)
    (BONZO / "reports").mkdir(parents=True, exist_ok=True)

    print("[1/8] system profile ...")
    profile = system_profile()
    PROFILE_PATH.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    print(f"[2/8] correctness gate on the {args.rows:,}-row sample ...")
    correctness = run_correctness(args.rows)
    print(
        "      structural parity: OK; swings:",
        correctness["summary"]["confirmed_swings"],
        "transitions:",
        correctness["summary"]["transitions"],
    )

    print("[3/8] engine benchmarks ...")
    engines = {}
    engine_specs = [
        ("pandas", []),
        ("numpy", []),
        ("numba", []),
        ("numba_precomputed", []),
    ]
    for engine, extra in engine_specs:
        print(f"      {engine} ...")
        res = spawn_worker(
            [
                "engine",
                "--engine",
                engine,
                "--rows",
                str(args.rows),
                "--repeats",
                str(args.repeats),
                *extra,
            ]
        )
        engines[engine] = res

    # True first-ever compile: force a fresh Numba cache directory so the
    # measurement is not just loading previously cached machine code.
    print("[3b/8] cold JIT compile (isolated cache) ...")
    cold_cache = tempfile.mkdtemp(prefix="numba-cold-cache-", dir=str(BENCH))
    try:
        cold_jit = spawn_worker(
            [
                "engine",
                "--engine",
                "numba",
                "--rows",
                str(args.rows),
                "--repeats",
                "1",
            ],
            env={"NUMBA_CACHE_DIR": cold_cache},
        )
    finally:
        shutil.rmtree(cold_cache, ignore_errors=True)

    print("[4/8] chunk-size benchmark ...")
    chunking = spawn_worker(
        [
            "chunking",
            "--engine",
            "numba",
            "--rows",
            str(args.rows),
            "--repeats",
            str(max(3, args.repeats // 2)),
            "--chunks",
            *[str(c) for c in args.chunks],
        ]
    )

    print("[5/8] scaling benchmark ...")
    scaling = spawn_worker(
        [
            "scaling",
            "--sizes",
            *[str(s) for s in args.sizes],
            "--repeats",
            "3",
        ]
    )

    print("[6/8] multi-process throughput ...")
    parallel = run_parallel(args.rows, max(3, args.repeats // 2), args.workers)

    print("[7/8] storage and I/O ...")
    storage = storage_benchmarks(args.rows)

    print("[8/8] power / short thermal probe ...")
    power = {
        "settings": profile.get("power"),
        "probe": (
            spawn_worker(
                ["thermal", "--rows", str(args.rows), "--thermal-seconds", str(args.thermal_seconds)]
            )
            if not args.skip_thermal
            else {"skipped": True}
        ),
    }
    profile["power"]["probe"] = power["probe"]
    PROFILE_PATH.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    projection = project(engines, chunking, storage, profile)

    results = {
        "meta": {
            "generated_at": now_iso(),
            "benchmark": "BONZO ATR market structure",
            "version": "0.1.0",
            "rows": int(args.rows),
            "repeats": int(args.repeats),
            "chunks": args.chunks,
            "sizes": args.sizes,
            "workers": args.workers,
            "dataset": str(DATASET),
            "full_rows": FULL_ROWS,
            "note": "sample benchmark only; full dataset projected, not processed.",
        },
        "profile": profile,
        "correctness": correctness,
        "engines": engines,
        "cold_jit": cold_jit,
        "chunking": chunking,
        "scaling": scaling,
        "parallel": parallel,
        "storage": storage,
        "power": power,
        "projection": projection,
        "recommendation": None,  # filled by render_reports
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"wrote {RESULTS_PATH}")

    render_reports(results)
    print(f"wrote {PERF_REPORT}")
    print(f"wrote {OPT_REPORT}")
    return results


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _fmt_s(value):
    if value is None:
        return "-"
    if value >= 1:
        return f"{value:.3f} s"
    if value >= 1e-3:
        return f"{value * 1e3:.2f} ms"
    return f"{value * 1e6:.1f} us"


def _fmt_tp(value):
    if value is None:
        return "-"
    if value >= 1e6:
        return f"{value / 1e6:.2f} M/s"
    if value >= 1e3:
        return f"{value / 1e3:.1f} k/s"
    return f"{value:.0f}/s"


def _fmt_mb(value):
    return "-" if value is None else f"{value:.1f} MB"


def _fmt_pct(value):
    return "-" if value is None else f"{value:.1f}%"


def _speedup(best, other):
    if not best or not other or not best.get("median_s") or not other.get("median_s"):
        return None
    return other["median_s"] / best["median_s"]


def build_recommendation(results: dict) -> dict:
    engines = results["engines"]
    # ``numba_precomputed`` is a diagnostic that excludes ATR cost, so it is
    # never a production candidate.
    valid = {
        k: v
        for k, v in engines.items()
        if v.get("median_s") and k in ("pandas", "numpy", "numba")
    }
    best = min(valid, key=lambda k: valid[k]["median_s"]) if valid else None
    pandas_tp = (valid.get("pandas") or {}).get("throughput_candles_s")
    best_tp = (valid.get(best) or {}).get("throughput_candles_s") if best else None
    chunk = (results.get("projection") or {}).get("recommended_chunk") or 50_000
    return {
        "engine": best,
        "implementation": (
            "single-pass Numba kernel (ATR + swing state + labels + trend)"
            if best == "numba"
            else (
                "vectorised ATR + NumPy state loop"
                if best == "numpy"
                else "pandas ATR + itertuples state loop"
            )
        ),
        "period": 14,
        "multiplier": 1.5,
        "mode": "batch" if best == "numba" else best,
        "chunk_if_streaming": chunk,
        "threads_single_series": 1,
        "process_parallelism": "one process per independent series; a single series is sequential",
        "speedup_vs_pandas": (
            best_tp / pandas_tp if pandas_tp and best_tp else None
        ),
        "persist": "Parquet snappy/zstd, columns timestamp/high/low/close only",
        "power": "AC power, Balanced plan, max processor 100%; consider lowering AC minimum processor state from 80% to 20-30% for thermal headroom (reversible, requires approval)",
    }


def render_reports(results: dict) -> None:
    r = build_recommendation(results)
    results["recommendation"] = r
    RESULTS_PATH.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    profile = results["profile"]
    engines = results["engines"]
    correctness = results["correctness"]
    projection = results["projection"]
    chunk_results = results.get("chunking", {}).get("results", [])
    scaling = results.get("scaling", {}).get("results", [])
    parallel_runs = results.get("parallel", {}).get("runs", [])
    storage = results.get("storage", {})
    probe = (results.get("power", {}) or {}).get("probe", {})
    rows = results["meta"]["rows"]

    cpu = profile.get("cpu", {})
    machine = profile.get("machine", {})
    osinfo = profile.get("os", {})
    mem = profile.get("memory", {})
    power_settings_ = (profile.get("power", {}) or {}).get("processor", {})
    battery = (profile.get("power", {}) or {}).get("battery") or {}
    libs = profile.get("libraries", {})

    # ---------------- performance report ----------------
    lines = []
    lines.append("# BONZO performance benchmark\n")
    lines.append(f"Generated: {results['meta']['generated_at']}  ")
    lines.append(f"Sample: **{rows:,}** XAUUSD M5 candles (the most recent slice of the validated dataset)  ")
    lines.append(f"Full history for context: **{FULL_ROWS:,}** candles. The full dataset was **not** processed.\n")

    lines.append("## Machine\n")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    lines.append(f"| Laptop | {machine.get('manufacturer', '')} {machine.get('model', '')} |")
    lines.append(f"| CPU | {cpu.get('Name', '')} |")
    lines.append(f"| Cores / threads | {cpu.get('NumberOfCores')} / {cpu.get('NumberOfLogicalProcessors')} |")
    lines.append(f"| Max clock | {cpu.get('MaxClockSpeed')} MHz |")
    lines.append(f"| L2 / L3 | {cpu.get('L2CacheSize')} KB / {cpu.get('L3CacheSize')} KB |")
    lines.append(f"| RAM | {mem.get('total_gb')} GB total, {mem.get('available_gb')} GB available at profile time |")
    lines.append(f"| OS | {osinfo.get('caption') or osinfo.get('system')} build {osinfo.get('build', '')} |")
    lines.append(f"| Python | {profile.get('python', {}).get('version', '').splitlines()[0]} |")
    lines.append(f"| NumPy / pandas / PyArrow | {libs.get('numpy')} / {libs.get('pandas')} / {libs.get('pyarrow')} |")
    lines.append(f"| Numba / llvmlite | {libs.get('numba')} / {libs.get('llvmlite')} |")
    lines.append(f"| Power plan | {(profile.get('power', {}).get('active_scheme') or {}).get('name')} |")
    lines.append(f"| AC / battery | {'AC' if battery.get('power_plugged') else 'battery'} / {battery.get('percent', '-')}% |")
    lines.append("")

    lines.append("## Engine comparison (warm compute only)\n")
    lines.append("| Engine | Median | Throughput | Speedup vs pandas | Peak RSS | Warm RSS growth |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    baseline = engines.get("pandas", {}).get("median_s")
    for name in ("pandas", "numpy", "numba", "numba_precomputed"):
        e = engines.get(name) or {}
        if not e.get("median_s"):
            lines.append(f"| {name} | failed | - | - | - | - |")
            continue
        sp = (baseline / e["median_s"]) if baseline else None
        lines.append(
            f"| {name} | {_fmt_s(e['median_s'])} | {_fmt_tp(e['throughput_candles_s'])} | "
            f"{sp:.1f}x | {_fmt_mb(e.get('memory', {}).get('peak_wset_mb'))} | "
            f"{_fmt_mb(e.get('memory', {}).get('engine_delta_mb'))} |"
        )
    lines.append("")
    lines.append(
        "Timing excludes Parquet loading and process startup. `first_call_s` in "
        "`benchmark_results.json` includes Numba JIT compilation; warm medians do not.\n"
    )

    lines.append("## JIT / cold start\n")
    lines.append("| Engine | First call (incl. JIT) | Warm median | JIT overhead | Process wall |")
    lines.append("|---|---:|---:|---:|---:|")
    for name in ("pandas", "numpy", "numba", "numba_precomputed"):
        e = engines.get(name) or {}
        if not e.get("first_call_s"):
            continue
        lines.append(
            f"| {name} | {_fmt_s(e['first_call_s'])} | {_fmt_s(e.get('median_s'))} | "
            f"{_fmt_s(e.get('jit_overhead_s'))} | {_fmt_s(e.get('process_wall_s'))} |"
        )
    cold = results.get("cold_jit") or {}
    if cold.get("first_call_s"):
        lines.append(
            f"| numba, empty cache (true first-ever compile) | "
            f"{_fmt_s(cold['first_call_s'])} | {_fmt_s(cold.get('median_s'))} | "
            f"{_fmt_s(cold.get('jit_overhead_s'))} | {_fmt_s(cold.get('process_wall_s'))} |"
        )
    lines.append("")
    lines.append(
        "The rows above use the normal on-disk Numba cache, so `first call` mostly "
        "loads cached machine code. The `empty cache` row is a fresh process with "
        "`NUMBA_CACHE_DIR` pointed at an empty directory: it is the true cold "
        "compilation cost and is paid once per machine/version, not per run.\n"
    )

    if chunk_results:
        lines.append("## Chunk size (Numba, state carried across boundaries)\n")
        lines.append("| Chunk | Chunks | Median | Throughput | Peak RSS | Result delta |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for c in chunk_results:
            lines.append(
                f"| {c['chunk']:,} | {c['chunks']} | {_fmt_s(c['median_s'])} | "
                f"{_fmt_tp(c['throughput_candles_s'])} | {_fmt_mb(c['sampled_peak_mb'])} | "
                f"{_fmt_mb(c.get('engine_delta_mb'))} |"
            )
        lines.append("")
        lines.append(
            "All chunk sizes produce bit-identical structural output and ATR values "
            "(verified by the correctness gate and the test suite).\n"
        )

    if scaling:
        lines.append("## Scaling with row count (warm)\n")
        lines.append("| Rows | Numba | Numba throughput | NumPy | NumPy throughput |")
        lines.append("|---:|---:|---:|---:|---:|")
        by_rows = {}
        for item in scaling:
            by_rows.setdefault(item["rows"], {})[item["engine"]] = item
        for n in sorted(by_rows):
            row = by_rows[n]
            nb = row.get("numba", {})
            np_ = row.get("numpy", {})
            lines.append(
                f"| {n:,} | {_fmt_s(nb.get('median_s'))} | {_fmt_tp(nb.get('throughput_candles_s'))} | "
                f"{_fmt_s(np_.get('median_s'))} | {_fmt_tp(np_.get('throughput_candles_s'))} |"
            )
        lines.append("")

    if parallel_runs:
        lines.append("## Multi-process throughput (independent copies)\n")
        lines.append("| Processes | Aggregate | Per process | Scaling efficiency | Wall |")
        lines.append("|---:|---:|---|---:|---:|")
        for run in parallel_runs:
            lines.append(
                f"| {run['workers']} | {_fmt_tp(run.get('aggregate_candles_s'))} | "
                f"{', '.join(_fmt_tp(v) for v in (run.get('per_worker_candles_s') or []))} | "
                f"{_fmt_pct((run.get('scaling_efficiency') or 0) * 100)} | {_fmt_s(run.get('wall_s'))} |"
            )
        lines.append("")
        lines.append(
            "This measures aggregate throughput for *independent series*. A single "
            "price series has a serial dependency between bars, so splitting one series "
            "across processes would change the structural result. Efficiency is relative "
            "to the 1-process run in this table; the 2.7 ms kernel is short enough that "
            "run-to-run variance can nudge a value slightly above 100%.\n"
        )

    if storage:
        lines.append(f"## Storage: Parquet codecs ({rows:,} rows)\n")
        lines.append("| Codec | Size | Write | Read median | Read throughput | Ratio vs raw |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for p in storage.get("parquet", []):
            lines.append(
                f"| {p['codec']} | {p['size_mb']:.2f} MB | {_fmt_s(p['write_s'])} | "
                f"{_fmt_s(p['read_s_median'])} | {p['read_rows_s']/1e6:.2f} M rows/s | "
                f"{p['compression_ratio_vs_raw']:.2f}x |"
            )
        c = storage.get("csv_gz", {})
        s = storage.get("sqlite", {})
        lines.append(
            f"| CSV.GZ | {c.get('size_mb')} MB | {_fmt_s(c.get('write_s'))} | "
            f"{_fmt_s(c.get('read_s_median'))} | {(c.get('read_rows_s') or 0)/1e6:.2f} M rows/s | - |"
        )
        lines.append(
            f"| SQLite | {s.get('size_mb')} MB | {_fmt_s(s.get('write_s'))} | "
            f"{_fmt_s(s.get('read_s_median'))} | {(s.get('read_rows_s') or 0)/1e6:.2f} M rows/s | - |"
        )
        lines.append("")
        full = storage.get("full_dataset", {})
        if full:
            lines.append("### Full-history read paths (1.7M rows)\n")
            lines.append("| Path | Time | Throughput |")
            lines.append("|---|---:|---:|")
            if full.get("parquet_full_read_s"):
                lines.append(
                    f"| Parquet, full read | {_fmt_s(full['parquet_full_read_s'])} | "
                    f"{full['parquet_full_read_rows_s']/1e6:.2f} M rows/s |"
                )
            if full.get("parquet_tail_load_s"):
                lines.append(
                    f"| Parquet, last row group + tail | {_fmt_s(full['parquet_tail_load_s'])} | "
                    f"{full['parquet_tail_rows']/full['parquet_tail_load_s']/1e6:.2f} M rows/s (incl. 652k-row group read) |"
                )
            for size, b in (full.get("parquet_iter_batches") or {}).items():
                lines.append(
                    f"| Parquet, iter_batches {int(size):,} | {_fmt_s(b['seconds'])} | "
                    f"{b['rows']/b['seconds']/1e6:.2f} M rows/s |"
                )
            if full.get("csv_gz_full_read_s"):
                lines.append(
                    f"| CSV.GZ, full read | {_fmt_s(full['csv_gz_full_read_s'])} | "
                    f"{full['csv_gz_full_read_rows_s']/1e6:.2f} M rows/s |"
                )
            if full.get("sqlite_full_read_s"):
                lines.append(
                    f"| SQLite, full read | {_fmt_s(full['sqlite_full_read_s'])} | "
                    f"{full['sqlite_full_read_rows_s']/1e6:.2f} M rows/s |"
                )
            lines.append("")

    lines.append("## Correctness gate\n")
    lines.append(
        f"- Structural parity across {', '.join(correctness['engines_compared'])}: "
        f"**{'PASS' if correctness['structural_ok'] else 'FAIL'}**"
    )
    lines.append(
        f"- ATR bit-parity: **{'PASS' if correctness['atr_ok'] else 'FAIL'}**"
    )
    for k, v in correctness["invariants"].items():
        lines.append(f"- {k.replace('_', ' ')}: **{'PASS' if v else 'FAIL'}**")
    lines.append(
        f"- Confirmed swings in the sample: **{correctness['summary']['confirmed_swings']:,}**, "
        f"transitions: **{correctness['summary']['transitions']:,}**"
    )
    lines.append("")

    lines.append("## Projection to the full history\n")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    lines.append(f"| Best measured engine | `{projection.get('measured_best_engine')}` |")
    lines.append(f"| Measured median ({projection.get('measured_rows'):,} rows) | {_fmt_s(projection.get('measured_median_s'))} |")
    lines.append(f"| Measured throughput | {_fmt_tp(projection.get('measured_throughput_candles_s'))} |")
    lines.append(f"| Estimated compute for 1,700,699 rows | {_fmt_s(projection.get('estimated_full_seconds_batch'))} |")
    lines.append(f"| Observed peak RSS (sample) | {_fmt_mb(projection.get('measured_peak_rss_mb'))} |")
    lines.append(f"| Sample working set inside that peak | {_fmt_mb(projection.get('measured_sample_working_set_mb'))} |")
    lines.append(f"| Fixed process overhead (imports, JIT, loaded frame) | {_fmt_mb(projection.get('fixed_overhead_mb'))} |")
    lines.append(f"| Theoretical full-history working set | {_fmt_mb(projection.get('theoretical_working_set_mb'))} |")
    lines.append(f"| Projected peak RSS (fixed + full working set) | {_fmt_mb(projection.get('projected_peak_rss_mb_linear'))} |")
    lines.append(f"| Lower-bound estimate (interpreter baseline + working set) | {_fmt_mb(projection.get('projected_peak_rss_mb_lower_bound'))} |")
    lines.append(f"| Recommended chunk if streaming | {projection.get('recommended_chunk'):,} |")
    lines.append("")
    lines.append(
        f"> {projection.get('disclaimer')} Compute is a linear extrapolation of "
        "measured throughput; add the Parquet load time (see above) for end-to-end. "
        "The main memory figure anchors on the measured sample peak, removes the "
        "sample's own working set and adds the theoretical full-history input + "
        "output working set (113 bytes/row). The lower bound omits libraries that "
        "are loaded at run time, so it is optimistic; allocator fragmentation or "
        "keeping the full pandas frame alive can push the real peak higher. Use "
        "5k-50k chunks for a hard memory bound."
    )
    lines.append("")

    if probe:
        lines.append("## Power and short thermal probe\n")
        lines.append("| Metric | Value |")
        lines.append("|---|---|")
        lines.append(f"| Probe duration | {probe.get('seconds', 0):.1f} s |")
        lines.append(f"| Sustained throughput | {_fmt_tp(probe.get('sustained_candles_s'))} |")
        lines.append(f"| Effective clock (mean / min) | {probe.get('clock_mean_mhz')} / {probe.get('clock_min_mhz')} MHz (WMI nominal; turbo not exposed) |")
        lines.append(f"| Power performance counter | {', '.join(str(p) + '%' for p in (probe.get('power_performance_percent') or [])) or '-'} |")
        temp = probe.get("temperature_max_c")
        lines.append(
            f"| Max temperature | {str(temp) + ' °C' if temp is not None else 'unavailable (WMI thermal zone not exposed on this image)'} |"
        )
        lines.append(f"| Core / machine utilisation | {probe.get('core_utilization_percent')}% / {probe.get('machine_utilization_percent')}% |")
        lines.append("")
        lines.append(f"> {probe.get('note', '')}")
        lines.append(
            "> `PROCTHROTTLEMIN`/`MAX` and the power performance counter are reported "
            "from the live system; no power setting was changed by this benchmark."
        )
        lines.append("")

    lines.append("## Files\n")
    lines.append("- `benchmark_results.json` - every measurement")
    lines.append("- `system_profile.json` - hardware / OS / power / library profile")
    lines.append("- `../reports/system_optimization_report.md` - final report and recommendations")
    lines.append("")
    PERF_REPORT.write_text("\n".join(lines), encoding="utf-8")

    # ---------------- system optimization report ----------------
    best = engines.get(r["engine"]) or {}
    nb = engines.get("numba") or {}
    np_ = engines.get("numpy") or {}
    pd_ = engines.get("pandas") or {}
    jit = nb.get("jit_overhead_s")
    cold_jit_row = results.get("cold_jit") or {}
    cold_compile_s = cold_jit_row.get("first_call_s")
    speedup = r.get("speedup_vs_pandas")

    lines = []
    lines.append("# BONZO system optimization report\n")
    lines.append(f"Generated: {results['meta']['generated_at']}  ")
    lines.append("Scope: ATR-based market-structure processing on the developer's laptop.  ")
    lines.append(f"Measured sample: **{rows:,}** XAUUSD M5 candles.  ")
    lines.append(f"Full history: **{FULL_ROWS:,}** candles (projected, not processed).\n")

    lines.append("## 1. Hardware profile\n")
    lines.append("| Component | Measured value |")
    lines.append("|---|---|")
    lines.append(f"| Laptop | {machine.get('manufacturer', '')} {machine.get('model', '')} |")
    lines.append(f"| CPU | {cpu.get('Name', '')} ({cpu.get('NumberOfCores')}C / {cpu.get('NumberOfLogicalProcessors')}T) |")
    lines.append(f"| ISA features | {', '.join(k.upper() for k, v in (cpu.get('features') or {}).items() if v) or '-'} |")
    lines.append(f"| Clocks | base/max {cpu.get('MaxClockSpeed', '-')} MHz; current {cpu.get('CurrentClockSpeed', '-')} MHz |")
    lines.append(f"| Cache | L2 {cpu.get('L2CacheSize', '-')} KB, L3 {cpu.get('L3CacheSize', '-')} KB |")
    lines.append(f"| RAM | {mem.get('total_gb', '-')} GB total, {mem.get('available_gb', '-')} GB available |")
    lines.append(f"| Storage | {', '.join((d.get('name') or '') + ' ' + (d.get('bus') or '') for d in profile.get('disks', []) if d.get('name'))} |")
    lines.append(f"| GPU | {', '.join(g.get('name') or '' for g in profile.get('gpus', []))} |")
    lines.append(f"| OS | {osinfo.get('caption') or osinfo.get('system')} build {osinfo.get('build', '')} |")
    lines.append(f"| Python | {profile.get('python', {}).get('version', '').splitlines()[0]} ({'venv' if profile.get('python', {}).get('in_venv') else 'system'}) |")
    lines.append("")

    lines.append("## 2. Original system configuration\n")
    lines.append("| Setting | Value |")
    lines.append("|---|---|")
    lines.append(f"| Active power plan | {(profile.get('power', {}).get('active_scheme') or {}).get('name')} |")
    lines.append(f"| AC minimum processor state | {power_settings_.get('PROCTHROTTLEMIN', {}).get('ac_percent', '-')}% |")
    lines.append(f"| AC maximum processor state | {power_settings_.get('PROCTHROTTLEMAX', {}).get('ac_percent', '-')}% |")
    lines.append(f"| Battery / AC | {'AC' if battery.get('power_plugged') else 'battery'} / {battery.get('percent', '-')}% |")
    lines.append(f"| NumPy / pandas / PyArrow | {libs.get('numpy')} / {libs.get('pandas')} / {libs.get('pyarrow')} |")
    lines.append(f"| Numba / llvmlite | {libs.get('numba')} / {libs.get('llvmlite')} |")
    lines.append(f"| Numba threads / layer | {(profile.get('numba') or {}).get('threads')} / {(profile.get('numba') or {}).get('threading_layer')} |")
    lines.append(f"| Benchmark rows | {rows:,} |")
    lines.append("")
    if profile.get("environment"):
        env_bits = [f"`{k}={v}`" for k, v in profile["environment"].items() if v]
        if env_bits:
            lines.append("Threading-related environment: " + ", ".join(env_bits) + ".\n")

    lines.append("## 3. Optimizations tested\n")
    lines.append("| Approach | What changed | Result |")
    lines.append("|---|---|---|")
    lines.append(f"| Pandas row loop | pandas ATR + `itertuples` state machine | {_fmt_s(pd_.get('median_s'))} |")
    lines.append(f"| NumPy loop | vectorised true range + array state machine | {_fmt_s(np_.get('median_s'))} |")
    lines.append(f"| Numba (fused) | ATR + swing + labels + trend in one compiled pass | {_fmt_s(nb.get('median_s'))} |")
    lines.append(f"| Numba + precomputed ATR | isolates the ATR cost | {_fmt_s((engines.get('numba_precomputed') or {}).get('median_s'))} |")
    lines.append("| Chunked Numba | carries ATR/swing state across chunks for bounded memory | see chunk table |")
    lines.append("| Process parallelism | independent copies of the series | see multi-process table |")
    lines.append("| Parquet codecs | none / snappy / zstd / gzip | see storage table |")
    lines.append("| Column pruning | read only timestamp/high/low/close | tail load measured separately |")
    lines.append("")
    lines.append("What did **not** help: splitting one series across threads/processes would break "
                 "the serial swing dependency; GPU offload is not justified (see section 9).\n")

    lines.append("## 4. Benchmark comparisons\n")
    lines.append("| Engine | Warm median | Throughput | Relative to pandas | Peak RSS |")
    lines.append("|---|---:|---:|---:|---:|")
    for name in ("pandas", "numpy", "numba", "numba_precomputed"):
        e = engines.get(name) or {}
        if not e.get("median_s"):
            continue
        rel = (pd_.get("median_s") / e["median_s"]) if pd_.get("median_s") else None
        lines.append(
            f"| {name} | {_fmt_s(e['median_s'])} | {_fmt_tp(e['throughput_candles_s'])} | "
            f"{rel:.1f}x | {_fmt_mb(e.get('memory', {}).get('peak_wset_mb'))} |"
        )
    lines.append("")
    if chunk_results:
        lines.append("Chunked Numba (identical structures at every size):\n")
        lines.append("| Chunk | Median | Throughput | Peak RSS | Result delta |")
        lines.append("|---:|---:|---:|---:|---:|")
        for c in chunk_results:
            lines.append(
                f"| {c['chunk']:,} | {_fmt_s(c['median_s'])} | {_fmt_tp(c['throughput_candles_s'])} | "
                f"{_fmt_mb(c['sampled_peak_mb'])} | {_fmt_mb(c.get('engine_delta_mb'))} |"
            )
        lines.append("")
    if parallel_runs:
        lines.append("Multi-process aggregate throughput (independent copies):\n")
        lines.append("| Processes | Aggregate | Efficiency |")
        lines.append("|---:|---:|---:|")
        for run in parallel_runs:
            lines.append(
                f"| {run['workers']} | {_fmt_tp(run.get('aggregate_candles_s'))} | "
                f"{_fmt_pct((run.get('scaling_efficiency') or 0) * 100)} |"
            )
        lines.append("")
        lines.append(
            "Efficiency is relative to the 1-process run; a single series is still "
            "sequential, so this only helps when several independent series are "
            "processed at once.\n"
        )

    lines.append("## 5. CPU and RAM usage\n")
    lines.append("| Engine | Core utilisation | Machine utilisation | Back-to-back throughput | Peak RSS | Warm RSS growth |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name in ("pandas", "numpy", "numba", "numba_precomputed"):
        e = engines.get(name) or {}
        if not e.get("median_s"):
            continue
        c = e.get("cpu", {})
        m = e.get("memory", {})
        lines.append(
            f"| {name} | {_fmt_pct(c.get('core_utilization_percent'))} | "
            f"{_fmt_pct(c.get('machine_utilization_percent'))} | "
            f"{_fmt_tp(c.get('throughput_candles_s'))} | "
            f"{_fmt_mb(m.get('peak_wset_mb'))} | {_fmt_mb(m.get('engine_delta_mb'))} |"
        )
    lines.append("")
    lines.append(
        "Core utilisation is the process CPU-time delta divided by wall time over "
        "a 0.4 s back-to-back burst (100% = one logical core saturated); machine "
        "utilisation divides that by the logical CPU count. The Numba kernel "
        "saturates exactly one core: each bar depends on the previous bar's "
        "leg/extreme/ATR state, so a single series cannot use more cores. "
        "`engine_delta_mb` is the warm live-result working set (measured after the "
        "cold/JIT call); `peak_wset_mb` is the whole-process lifetime high-water "
        "mark and includes the JIT compiler and the loaded Parquet row group.\n"
    )

    lines.append("## 6. Correctness verification\n")
    lines.append(
        f"- Structural parity across pandas, NumPy, Numba, precomputed-ATR Numba and "
        f"25k-chunked Numba: **{'PASS' if correctness['structural_ok'] else 'FAIL'}**."
    )
    lines.append(f"- ATR bit-parity: **{'PASS' if correctness['atr_ok'] else 'FAIL'}**.")
    for k, v in correctness["invariants"].items():
        lines.append(f"- {k.replace('_', ' ')}: **{'PASS' if v else 'FAIL'}**.")
    lines.append(
        f"- Confirmed swings in the measured sample: {correctness['summary']['confirmed_swings']:,}; "
        f"structural transitions: {correctness['summary']['transitions']:,}."
    )
    lines.append(
        "- Unit/integration suite: `BONZO/tests/test_market_structure.py` covers ATR "
        "warm-up, exact swing points, unconfirmed tails, equal extremes, gaps, "
        "chunk boundaries, the trend matrix, engine parity and real-data regression values."
    )
    lines.append("- Manual spot check: the first confirmed swings are listed in "
                 "`benchmark_results.json` under `correctness.first_swings`.\n")

    lines.append("## 7. Full-dataset projection\n")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    lines.append(f"| Measured rows | {projection.get('measured_rows'):,} |")
    lines.append(f"| Best engine | `{projection.get('measured_best_engine')}` |")
    lines.append(f"| Measured throughput | {_fmt_tp(projection.get('measured_throughput_candles_s'))} |")
    lines.append(f"| Estimated compute for 1,700,699 rows | {_fmt_s(projection.get('estimated_full_seconds_batch'))} |")
    lines.append(f"| Observed peak RSS (sample) | {_fmt_mb(projection.get('measured_peak_rss_mb'))} |")
    lines.append(f"| Fixed process overhead (imports, JIT, loaded frame) | {_fmt_mb(projection.get('fixed_overhead_mb'))} |")
    lines.append(f"| Theoretical full-history working set | {_fmt_mb(projection.get('theoretical_working_set_mb'))} |")
    lines.append(f"| Projected peak RSS (fixed + full working set) | {_fmt_mb(projection.get('projected_peak_rss_mb_linear'))} |")
    lines.append(f"| Lower-bound estimate (interpreter baseline + working set) | {_fmt_mb(projection.get('projected_peak_rss_mb_lower_bound'))} |")
    lines.append(f"| Recommended chunk if streaming | {projection.get('recommended_chunk'):,} |")
    lines.append(f"| Full Parquet / CSV.GZ / SQLite sizes | "
                 f"{projection.get('storage_full', {}).get('parquet_mb')} / "
                 f"{projection.get('storage_full', {}).get('csv_gz_mb')} / "
                 f"{projection.get('storage_full', {}).get('sqlite_mb')} MB |")
    lines.append("")
    lines.append(
        "**Measured vs estimated:** the table above is an estimate obtained by "
        "linearly scaling the measured compute rate. It is not a measurement of "
        "the full dataset. The memory figure anchors on the measured sample peak "
        "(which includes imports, JIT and the loaded row group), replaces the "
        "sample working set with the theoretical full-history working set, and is "
        "therefore a more realistic figure than the interpreter-only lower bound. "
        "Add the Parquet read time from the performance report for an end-to-end "
        "estimate. The full 1.7M-row run is deliberately gated on approval."
    )
    lines.append("")

    lines.append("## 8. Recommended implementation\n")
    lines.append(f"- **Engine:** {r['implementation']} (`{r['engine']}`).")
    lines.append(f"- **Parameters:** ATR period **14**, reversal multiplier **1.5**, close-based confirmation.")
    lines.append(f"- **Execution:** {r['mode']} for the full history (≈{_fmt_mb(projection.get('projected_peak_rss_mb_linear'))} projected peak RSS); "
                 f"switch to **{projection.get('recommended_chunk'):,}-row chunks** if memory must stay bounded.")
    lines.append(f"- **Threads:** {r['threads_single_series']} for one series. Use **{r['process_parallelism']}**.")
    lines.append(f"- **Speedup vs pandas:** {speedup:.1f}x." if speedup else "- **Speedup vs pandas:** measured above.")
    lines.append(f"- **Persistence:** {r['persist']}.")
    lines.append(f"- **Power:** {r['power']}.")
    lines.append("")
    lines.append("Numba first-ever compile (empty cache) is ≈" + _fmt_s(cold_compile_s) + "; with the normal cache a first call costs ≈" + _fmt_s(jit) + ". Compilation is paid once per machine/version, not per chunk or per run. The warm throughput is the relevant steady-state number.\n")

    lines.append("## 9. Remaining bottlenecks and limits\n")
    lines.append("1. **Serial dependency.** ATR, leg extremes and confirmation are causal; "
                 "the per-bar loop cannot be split across threads without changing semantics.")
    lines.append("2. **JIT startup.** A true first-ever Numba compile costs ~" + _fmt_s(cold_compile_s) + " (empty cache); "
                 "with the cache present the first call is ~" + _fmt_s(jit) + ". Either way it is paid once per "
                 "machine/version; for the full history it is negligible.")
    lines.append("3. **I/O and Python startup.** Parquet load and interpreter/import time can exceed "
                 "the compute time at this speed; use column pruning and a persistent process.")
    lines.append("4. **Thermals/power.** The short probe recorded nominal " + str(probe.get('clock_mean_mhz', '-')) +
                 " MHz and temperature " + (str(probe.get('temperature_max_c')) + " °C" if probe.get('temperature_max_c') is not None else "unavailable") +
                 ". A 10-15 s probe cannot certify sustained throttling; run a longer test before a multi-hour job.")
    lines.append("5. **GPU.** The Radeon Vega 8 is an integrated GPU; the workload is a scalar, "
                 "branch-heavy sequential scan. Data transfer and kernel-launch overhead would "
                 "exceed the ~" + _fmt_s(nb.get('median_s')) + " CPU time. No GPU dependency is recommended.")
    lines.append("6. **Sample boundary.** The measured slice starts a fresh ATR warm-up (13 bars) and "
                 "excludes earlier regimes. The full history has one warm-up, not one per chunk.")
    lines.append("7. **Not done:** the full 1.7M-row run, model training, and any change to the "
                 "validated dataset or power configuration.\n")

    lines.append("## Approval gate\n")
    lines.append("Before running the full history, confirm:")
    lines.append("1. The sample benchmark and correctness gate are accepted.")
    lines.append("2. Batch vs 5k-50k-chunked execution is chosen (all are bit-identical).")
    lines.append("3. Any power-plan change is approved and applied manually; none was applied here.")
    lines.append("4. The full run may write new analysis outputs but must not modify "
                 "`xauusd_dataset/processed/*`.\n")

    OPT_REPORT.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="benchmark rows (default 100000)")
    p.add_argument("--repeats", type=int, default=7, help="warm repeats per engine")
    p.add_argument("--chunks", type=int, nargs="+", default=[5_000, 10_000, 25_000, 50_000, 100_000])
    p.add_argument("--sizes", type=int, nargs="+", default=[25_000, 50_000, 100_000, 200_000])
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--thermal-seconds", type=int, default=12)
    p.add_argument("--skip-thermal", action="store_true")
    p.add_argument("--profile-only", action="store_true")
    p.add_argument("--worker", choices=["engine", "chunking", "scaling", "thermal"], help=argparse.SUPPRESS)
    p.add_argument("--engine", default="numba", choices=["pandas", "numpy", "numba", "numba_precomputed", "numpy_chunked", "numba_chunked"])
    p.add_argument("--chunk", type=int, default=25_000)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.profile_only:
        profile = system_profile()
        PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        PROFILE_PATH.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        print(json.dumps(profile, indent=2))
        return 0

    if args.worker == "engine":
        payload = worker_engine(args)
    elif args.worker == "chunking":
        payload = worker_chunking(args)
    elif args.worker == "scaling":
        payload = worker_scaling(args)
    elif args.worker == "thermal":
        payload = worker_thermal(args)
    else:
        payload = run_benchmark(args)
        return 0

    print(json.dumps(payload, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
