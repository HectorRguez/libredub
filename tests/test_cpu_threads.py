"""CPU thread counts must follow the container's quota, not the host's CPU count."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from libredub.common import cpu


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({}, 255),
        ({"cpu.max": "max 100000\n"}, 255),
        ({"cpu.max": "2720000 100000\n"}, 27),
        ({"cpu.max": "250000 100000\n"}, 2),
        ({"cpu.max": "50000 100000\n"}, 1),
        ({"cpu.max": "99900000 100000\n"}, 255),
        ({"cpu/cpu.cfs_quota_us": "800000\n", "cpu/cpu.cfs_period_us": "100000\n"}, 8),
        ({"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, 255),
    ],
    ids=["no-quota", "v2-max", "v2", "v2-fractional", "v2-below-one", "v2-above-affinity", "v1", "v1-unlimited"],
)
def test_available_cpus_follows_affinity_and_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, str], expected: int
) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(255)), raising=False)
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert cpu.available_cpus(tmp_path) == expected


@pytest.mark.parametrize(("cpus", "preset", "expected"), [(255, None, "16"), (4, None, "4"), (4, "", "4"), (4, "9", "9")])
def test_limit_math_threads_caps_and_respects_the_user(
    monkeypatch: pytest.MonkeyPatch, cpus: int, preset: str | None, expected: str
) -> None:
    monkeypatch.setattr(cpu, "available_cpus", lambda: cpus)
    monkeypatch.setenv("OMP_NUM_THREADS", preset or "")
    if preset is None:
        monkeypatch.delenv("OMP_NUM_THREADS")
    cpu.limit_math_threads()
    assert os.environ["OMP_NUM_THREADS"] == expected
