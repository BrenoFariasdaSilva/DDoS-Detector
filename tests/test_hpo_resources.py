"""Admission, conservation and quota changes for the opt-in HPO coordinator."""

from pathlib import Path
import random
from types import SimpleNamespace

import pytest

from utils import hpo_resources as resources
from utils.hpo_resources import Limits, Request, limits, plan


@pytest.mark.parametrize(
    "cpu,threads,cap,expected",
    [
        (8, -1, 8, [2, 2, 2, 2]),
        (8, -1, 8, [3, 3, 2]),
        (8, -1, 8, [4, 4]),
        (8, -1, 8, [8]),
        (23, -1, 23, [6, 6, 6, 5]),
        (8, -1, 1, [1, 3, 2, 2]),
        (10, -1, 1, [1, 3, 3, 3]),
        (14, -1, 2, [2, 4, 4, 4]),
        (8, 3, 8, [3, 2, 2, 1]),
    ],
)
def test_fair_sharing(cpu, threads, cap, expected):
    """Calculate a whole cohort before distributing spare CPU slots."""
    queue = {str(i): Request(-1, cpu, 100) for i in range(len(expected))}
    queue["0"] = Request(threads, cap, 100)
    decision = plan(queue, {}, Limits(cpu, 4, 400))
    assert list(decision.target.values()) == expected
    assert decision.grants == decision.target
    assert not decision.waiting


@pytest.mark.parametrize("legacy", [-1, -2])
@pytest.mark.parametrize("request_cpu,expected", [(-1, 24), (-2, 23), (8, 8), (300, 24)])
def test_reservation_only_once(monkeypatch, legacy, request_cpu, expected):
    """Explicit CPU policies replace legacy sentinel arithmetic."""
    monkeypatch.setattr(resources, "_capacity", lambda: (24, 1024, []))
    options = {"classifier_workers": -1, "classifier_cpu_budget": request_cpu}
    resolved = limits(options, n_jobs=legacy)
    assert resolved.cpu == resolved.workers == expected
    assert limits({}, n_jobs=legacy).cpu == 24 + 1 + legacy
    assert limits({}, n_jobs=3).cpu == 3
    assert limits({}).workers == 1


def test_no_capacity_and_single_usable_cpu(monkeypatch):
    """Preserve hard restrictions even on the one-slot fallback path."""
    monkeypatch.setattr(resources, "_capacity", lambda: (1, 1024, []))
    single = limits({"classifier_cpu_budget": -2})
    assert single.cpu == 1 and any("cannot reserve" in item for item in single.reasons)
    monkeypatch.setattr(resources, "_capacity", lambda: (0, 1024, []))
    zero = limits({"classifier_cpu_budget": -2})
    assert zero.cpu == 0
    with pytest.raises(RuntimeError, match="CPU"):
        plan({"A": Request(-1, 1, 1)}, {}, zero)


def test_cpu_and_memory_intersection(monkeypatch, tmp_path):
    """A parent's tighter quota and a child's cpuset both restrict a host."""
    monkeypatch.setattr(resources.os, "cpu_count", lambda: 48)
    monkeypatch.setattr(resources.joblib, "cpu_count", lambda: 30)
    monkeypatch.setattr(resources, "_affinity", lambda: {0, 2, 3, 4, 5, 6})
    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=8000 * 1024**2))
    for name in ("SLURM_CPUS_ON_NODE", "NSLOTS", "PBS_NP", "LOKY_MAX_CPU_COUNT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "5")
    leaf = tmp_path / "child"
    leaf.mkdir()
    monkeypatch.setattr(resources, "_groups", lambda: [tmp_path, leaf])
    options = {"classifier_cpu_budget": -1}
    assert limits(options).cpu == 5
    (leaf / "cpuset.cpus.effective").write_text("1-3,5-6")
    assert limits(options).cpu == 4
    (leaf / "cpu.max").write_text("350000 100000")
    (tmp_path / "cpu.max").write_text("220000 100000")
    (tmp_path / "memory.max").write_text(str(3000 * 1024**2))
    (tmp_path / "memory.high").write_text(str(2000 * 1024**2))
    (tmp_path / "memory.current").write_text(str(1000 * 1024**2))
    resolved = limits(options, shared_mb=100, resident_mb=60)
    assert resolved.cpu == 2 and "quota=220000/100000->2" in resolved.reasons
    assert resolved.memory_mb == 910
    assert limits(options, staging_mb=100, low_memory=True).memory_mb == 375
    options["classifier_memory_budget_mb"] = 700
    assert limits(options, shared_mb=100, resident_mb=60).memory_mb == 600
    (tmp_path / "cpu.max").unlink()
    (tmp_path / "cpu.cfs_quota_us").write_text("50000")
    (tmp_path / "cpu.cfs_period_us").write_text("100000")
    assert limits(options).cpu == 1
    (tmp_path / "memory.current").unlink()
    with pytest.raises(ValueError):
        limits(options)


def test_mount_namespaces(monkeypatch):
    """Use visible ancestor restrictions on remapped v1 and v2 mounts."""
    files = {
        "/proc/self/cgroup": "0::/parent/a/b\n2:cpu,cpuacct:/batch/process",
        "/proc/self/mountinfo": (
            "4 3 0:5 /parent /unified rw - cgroup2 cgroup rw\n8 3 0:7 /batch /legacy rw - cgroup cgroup rw,cpu,cpuacct"
        ),
    }
    monkeypatch.setattr(resources.sys, "platform", "linux")
    monkeypatch.setattr(resources, "_read", lambda path: files[str(path)])
    groups = resources._groups()
    assert {Path("/unified/a/b"), Path("/unified/a"), Path("/legacy"), Path("/legacy/process")} <= set(groups)
    assert Path("/") not in groups


def test_missing_host_and_affinity(monkeypatch):
    """Missing platform APIs must not turn a joblib estimate into permission to expand."""
    monkeypatch.setattr(resources.os, "cpu_count", lambda: None)
    monkeypatch.setattr(resources.joblib, "cpu_count", lambda: 12)
    monkeypatch.setattr(resources, "_affinity", lambda: None)
    monkeypatch.setattr(resources, "_groups", lambda: [])
    assert limits({"classifier_cpu_budget": -1}).cpu == 1


def test_drain_before_reallocation():
    """Do not count a target reduction as a release or regrow before replacements."""
    queue = {key: Request(-1, 8, 100) for key in "ABCD"}
    budget = Limits(8, 4, 1000)
    held = {"A": 4, "B": 4}
    waiting = plan(queue, held, budget)
    assert waiting.target == dict.fromkeys(queue, 2)
    assert not waiting.grants
    assert held == {"A": 4, "B": 4}
    held.pop("B")
    partial = plan(queue, held, budget)
    assert partial.grants == {"B": 2, "C": 1, "D": 1}
    held.update(partial.grants)
    assert plan(queue, held, Limits(5, 4, 1000)).grants == {}
    del held["D"]
    assert not plan(queue, held, Limits(5, 4, 1000)).grants
    del held["A"]
    assert plan(queue, held, Limits(5, 4, 1000)).grants == {"A": 1, "D": 1}


def test_fixed_priority_and_exclusive_admission():
    """A stalled donor may delay a larger fixed request but no smaller job may overtake it."""
    queue = {key: Request(slots, 8, 100) for key, slots in zip("ABCD", [-1, 3, 1, 1])}
    budget = Limits(8, 4, 600)
    assert not plan(queue, {"A": 6}, budget).grants
    assert plan(queue, {}, budget).grants == {"A": 3, "B": 3, "C": 1, "D": 1}
    queue["B"] = Request(3, 8, 100, exclusive=True)
    assert plan(queue, {}, budget).grants == {"A": 8}
    del queue["A"]
    assert plan(queue, {}, budget).grants == {"B": 3}
    assert not plan(queue, {"B": 3}, budget).grants
    del queue["B"]
    assert plan(queue, {}, budget).grants == {"C": 1, "D": 1}


def test_memory_pressure_and_fixed_queue():
    """Private estimates bound growth and leave slots idle when peers cannot scale."""
    queue = {key: Request(1, 8, 100) for key in "ABCD"}
    assert plan(queue, {}, Limits(2, 4, 800)).grants == {"A": 1, "B": 1}
    assert plan(queue, {}, Limits(8, 4, 150)).grants == {"A": 1}
    assert not plan(queue, {"A": 1}, Limits(8, 4, 0)).grants
    with pytest.raises(RuntimeError, match="memory"):
        plan(queue, {}, Limits(8, 4, 0))
    queue = {"A": Request(-1, 8, 100, 50), "B": Request(-1, 8, 100, 10)}
    assert plan(queue, {}, Limits(8, 4, 320)).grants == {"A": 2, "B": 2}


def test_asynchronous_transitions():
    """Simulate retries, cancellations, completions, quota drops and serial phases."""
    rng = random.Random(57)
    for capacity in range(1, 25):
        queue = {str(i): Request(rng.choice([-1, 1, 3]), rng.choice([1, 8]), 100, 5) for i in range(12)}
        held: dict[str, int] = {}
        for step in range(100):
            budget = Limits(rng.randint(1, capacity), rng.randint(1, 6), rng.randint(3, 12) * 100)
            before = held.copy()
            decision = plan(queue, held, budget)
            assert decision == plan(queue, held, budget)
            assert held == before and held.keys().isdisjoint(decision.grants)
            assert sum(decision.target.values()) <= budget.cpu
            assert len(decision.target) <= budget.workers
            held.update(decision.grants)
            if decision.grants:
                assert len(held) <= budget.workers
                assert sum(held.values()) <= budget.cpu
                assert sum(queue[k].memory(n) for k, n in held.items()) <= budget.memory_mb
                assert all(1 <= n <= queue[k].cap for k, n in held.items())
            assert held
            key = rng.choice(list(held))
            del held[key]
            if step % 3 == 0:
                del queue[key]
            if not queue:
                break
        assert not queue and not held
