"""Lightweight resource monitoring suitable for a t3.small (spec §10).

Reads RAM, swap and CPU from ``psutil`` when available and falls back to
``/proc`` + :mod:`resource` so the module still works on a minimal image.  CPU
credits are only meaningful on burstable AWS instances; the value is best-effort
and ``None`` when it cannot be read.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

try:  # psutil is the preferred probe
    import psutil  # type: ignore
except Exception:  # pragma: no cover - fallback path
    psutil = None  # type: ignore

_MIB = 1024 * 1024


@dataclass(frozen=True)
class ResourceSnapshot:
    rss_mib: float
    system_total_mib: float
    system_available_mib: float
    swap_total_mib: float
    swap_used_mib: float
    cpu_percent: float
    cpu_count: int
    cpu_credits: float | None = None
    extra: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def process_rss_mib() -> float:
    """Current RSS of this process in MiB."""

    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / _MIB
    import resource  # pragma: no cover - fallback

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is KiB on Linux, bytes on macOS.
    import sys

    divisor = 1024 if sys.platform != "darwin" else _MIB
    return usage / divisor


def peak_rss_mib() -> float:
    """Peak (max) RSS of this process in MiB."""

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    import sys

    divisor = 1024 if sys.platform != "darwin" else _MIB
    return usage / divisor


def _read_meminfo() -> dict[str, float]:
    values: dict[str, float] = {}
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            key, _, rest = line.partition(":")
            number = rest.strip().split()[0] if rest.strip() else "0"
            values[key] = float(number) / 1024.0  # KiB -> MiB
    except OSError:  # pragma: no cover - non-Linux
        pass
    return values


def _read_cpu_credits() -> float | None:  # pragma: no cover - requires AWS metadata
    try:
        import urllib.request

        req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        with urllib.request.urlopen(req, timeout=1) as _:
            pass
    except Exception:
        return None
    return None


def snapshot() -> ResourceSnapshot:
    """Return a point-in-time resource snapshot (never raises)."""

    cpu_count = os.cpu_count() or 1
    if psutil is not None:
        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        return ResourceSnapshot(
            rss_mib=round(process_rss_mib(), 2),
            system_total_mib=round(vm.total / _MIB, 2),
            system_available_mib=round(vm.available / _MIB, 2),
            swap_total_mib=round(sm.total / _MIB, 2),
            swap_used_mib=round(sm.used / _MIB, 2),
            cpu_percent=round(psutil.cpu_percent(interval=0.1), 2),
            cpu_count=cpu_count,
            cpu_credits=_read_cpu_credits(),
        )

    mem = _read_meminfo()  # pragma: no cover - fallback path
    total = mem.get("MemTotal", 0.0)
    available = mem.get("MemAvailable", mem.get("MemFree", 0.0))
    return ResourceSnapshot(
        rss_mib=round(process_rss_mib(), 2),
        system_total_mib=round(total, 2),
        system_available_mib=round(available, 2),
        swap_total_mib=round(mem.get("SwapTotal", 0.0), 2),
        swap_used_mib=round(mem.get("SwapTotal", 0.0) - mem.get("SwapFree", 0.0), 2),
        cpu_percent=0.0,
        cpu_count=cpu_count,
        cpu_credits=None,
    )


def render(snap: ResourceSnapshot) -> str:
    lines = [
        "BONZO resource snapshot",
        "-" * 48,
        f"  process RSS      {snap.rss_mib:>10.1f} MiB",
        f"  system total     {snap.system_total_mib:>10.1f} MiB",
        f"  system available {snap.system_available_mib:>10.1f} MiB",
        f"  swap total       {snap.swap_total_mib:>10.1f} MiB",
        f"  swap used        {snap.swap_used_mib:>10.1f} MiB",
        f"  CPU percent      {snap.cpu_percent:>10.2f} %",
        f"  CPU count        {snap.cpu_count:>10d}",
    ]
    if snap.cpu_credits is not None:
        lines.append(f"  CPU credits      {snap.cpu_credits:>10.1f}")
    return "\n".join(lines)
