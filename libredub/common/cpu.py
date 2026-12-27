"""CPU thread counts that fit the container instead of the whole host."""

from __future__ import annotations

import os
from pathlib import Path

MAX_CPU_THREADS = 16


def _cgroup_cpu_quota(root: Path) -> float | None:
    """CPUs allowed by the cgroup v2 or v1 quota, or `None` without one."""
    try:
        if (v2 := root / "cpu.max").exists():
            quota, period = v2.read_text(encoding="utf-8").split()
        else:
            quota = (root / "cpu" / "cpu.cfs_quota_us").read_text(encoding="utf-8")
            period = (root / "cpu" / "cpu.cfs_period_us").read_text(encoding="utf-8")
        cpus = int(quota) / int(period)
    except (OSError, ValueError, ZeroDivisionError):  # no cgroup limit files, or v2 `max`
        return None
    return cpus if cpus > 0 else None  # v1 uses -1 for no quota


def available_cpus(cgroup_root: Path = Path("/sys/fs/cgroup")) -> int:
    """Whole CPUs this process may use: the smaller of its affinity and its cgroup quota.

    `os.cpu_count()` ignores the quota, so a container limited to 27 CPUs of a big host can report 255.
    """
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    quota = _cgroup_cpu_quota(cgroup_root)
    return max(1, cpus if quota is None else min(cpus, int(quota)))


def cpu_threads() -> int:
    return min(MAX_CPU_THREADS, available_cpus())


def limit_math_threads() -> None:
    """Size the torch/NumPy CPU thread pools. Call it before either is imported: they read this only once.

    MKL and OpenBLAS also follow `OMP_NUM_THREADS` unless their own variable is set.
    """
    if not os.environ.get("OMP_NUM_THREADS"):
        os.environ["OMP_NUM_THREADS"] = str(cpu_threads())
