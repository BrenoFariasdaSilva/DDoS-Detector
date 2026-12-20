"""Exercise post-staging headroom and current-phase commitments in exact bytes."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from utils.stacking import run_budget as ledger
from utils.stacking.run_budget import Reservation, RunBudget, RunTask, decide, probe


def test_staged_disk_is_evidence_and_shared_pages_reserved_once():
    """Account for two overlapping views of the same immutable population."""
    first = RunTask(2, None, 30, 7, resident_bytes=12)
    second = RunTask(6, None, 42, 5, resident_bytes=15)
    limits = RunBudget(97, 12, 2)

    def pair(budget: RunBudget) -> dict:
        return decide(second, budget=budget, shared_bytes=55_012_687_934, overhead=5, active=[Reservation(first, 5)])

    result = pair(limits)
    assert result['allowed']
    assert result['required_memory_bytes'] == 30 + 42 + 15 + 2 * 5
    assert result['required_scratch_bytes'] == 12
    assert pair(replace(limits, memory_bytes=96))['reason'] == 'memory capacity'
    assert pair(replace(limits, scratch_bytes=11))['reason'] == 'scratch capacity'


def test_replacement_credits_only_current_consumption_of_each_owner():
    """Replace one old peak. Neither a stale grant nor an overrun can pay another lane's cost."""
    first = RunTask(2, None, 40, 12)
    old = RunTask(6, None, 70, 12)
    new = replace(old, private_bytes=30, scratch_bytes=5)
    active = [Reservation(first, 5, observed=50, scratch_used=8), Reservation(old)]
    result = decide(new, budget=RunBudget(16, 9, 2), observed=14, active=active)
    assert result['allowed']
    assert result['reserved_private_bytes'] == 75
    assert result['credited_private_bytes'] == 45 + 14
    assert result['required_memory_bytes'] == 16
    assert result['required_scratch_bytes'] == 9
    # The next observation can shrink, including to zero for vanished processes.
    result = decide(new, budget=RunBudget(74, 17, 2), active=[Reservation(first, 5)])
    assert result['reason'] == 'memory capacity'
    assert result['credited_private_bytes'] == result['credited_scratch_bytes'] == 0


def test_split_scratch_cannot_pay_for_future_output_or_a_different_ratio(tmp_path):
    """Credit run-owned allocated blocks, never the snapshot, another run, links or old ratios."""
    root = tmp_path / 'run-2'
    ratio = root / 'active-ratio'
    ratio.mkdir(parents=True)
    source = tmp_path / 'metadata.joblib'
    source.write_bytes(b'example' * 1024)
    (root / 'metadata.joblib').symlink_to(source)
    (root / 'split.joblib').write_bytes(b'a' * 4096)
    (ratio / 'train.dat').write_bytes(b'b' * 4096)
    details = {'split_disk_bytes': 8192, 'ratio_disk_bytes': 4096, 'output_bytes': 500}
    task = RunTask(2, None, 5, 12800, details=details)
    assert ledger.observed_scratch(tmp_path, task) == 8192
    assert ledger.observed_scratch(tmp_path, replace(task, run_id=6)) == 0
    details['ratio_disk_bytes'] = 0
    assert ledger.observed_scratch(tmp_path, task) == 4096
    budget = RunBudget(10, 0, 2, output_bytes=499)
    assert decide(task, budget=budget, scratch_used=99999)['reason'] == 'output capacity'
    shared = replace(budget, output_bytes=None, scratch_bytes=499)
    assert decide(task, budget=shared, scratch_used=99999)['reason'] == 'scratch capacity'


def test_host_affinity_and_all_cgroup_ancestors(monkeypatch, tmp_path):
    """The tightest current limit wins even if the leaf reports max."""
    parent = tmp_path / 'parent'
    child = parent / 'child'
    child.mkdir(parents=True)
    monkeypatch.setattr(ledger.sys, 'platform', 'linux')
    monkeypatch.setattr(ledger, '_CGROUP', tmp_path)
    monkeypatch.setattr(ledger, 'read_cgroup_paths', lambda: [child, tmp_path / '..' / 'unrelated'])
    monkeypatch.setattr(ledger.os, 'sched_getaffinity', lambda pid: set(range(6)), raising=False)
    monkeypatch.setattr(ledger.psutil, 'virtual_memory', lambda: SimpleNamespace(total=1000, available=500))
    (tmp_path / 'memory.max').write_text('700')
    (tmp_path / 'memory.current').write_text('301')
    (parent / 'memory.high').write_text('500')
    (parent / 'memory.current').write_text('250')
    (parent / 'memory.peak').write_text('450')
    (parent / 'memory.events').write_text('oom 0')
    (parent / 'cpu.max').write_text('280000 100000')
    (child / 'memory.max').write_text('max')
    (child / 'cpu.max').write_text('max 100000')
    result = probe({}, tmp_path)
    assert result.memory_bytes == 200
    assert result.evidence["memory_limiter"] == "cgroup[1].memory.high"
    assert result.cpus == 2
    assert result.evidence['affinity_cpus'] == 6
    assert result.evidence['cgroups'][1]['memory.peak'] == '450'
    assert result.evidence['cgroups'][1]['memory.events'] == 'oom 0'
    (parent / 'memory.high').write_text('max')
    assert probe({}, tmp_path).memory_bytes == 329
    (tmp_path / 'memory.max').write_text('max')
    assert probe({}, tmp_path).memory_bytes == 400
    (child / 'memory.high').write_text('50')
    with pytest.raises(ledger.AdmissionError, match='memory.high'):
        probe({}, tmp_path)


def test_probe_existing_mount_without_creating_output(monkeypatch, tmp_path):
    """Apply the free-space reserve once per device and resolve missing output parents read-only."""
    absent = tmp_path / 'missing' / 'results'
    monkeypatch.setattr(ledger.shutil, 'disk_usage', lambda path: SimpleNamespace(free=103))
    limits = probe({}, tmp_path, absent)
    assert not absent.parent.exists()
    assert limits.scratch_bytes == 92
    assert limits.output_bytes is None
    assert limits.evidence['scratch']['device'] == tmp_path.stat().st_dev
    monkeypatch.setattr(ledger, '_disk', lambda path: {'device': int(path == absent), 'usable_bytes': 92})
    assert probe({}, tmp_path, absent).output_bytes == 92


def test_accelerator_and_explicit_cpu_policy():
    """Use exclusive CPU oversubscription and fail closed for unmeasured device demand."""
    gpu = RunTask(2, None, 10, accelerator_bytes=51)
    cpu = RunTask(6, None, 10)
    limits = RunBudget(1000, 10, 2)
    assert decide(gpu, budget=limits)['reason'] == 'accelerator capacity unknown'
    assert decide(gpu, budget=replace(limits, accelerator_bytes=50))['reason'] == 'accelerator capacity'
    assert decide(gpu, budget=replace(limits, accelerator_bytes=51))['allowed']
    assert decide(cpu, budget=limits, cpus=4)['oversubscribed']
    assert decide(cpu, budget=limits, cpus=4)['allowed']
    assert decide(cpu, budget=limits, cpus=4, active=[Reservation(gpu)])['reason'] == 'CPU capacity'
    assert decide(cpu, budget=limits, active=[Reservation(gpu)])['allowed']
    other = replace(gpu, run_id=6)
    assert (
        decide(other, budget=replace(limits, accelerator_bytes=200), active=[Reservation(gpu)])['reason']
        == 'accelerator in use'
    )


def test_linux_private_probe_excludes_file_rss_and_stale_measurements(monkeypatch):
    """Never infer future interpreter cost from file-backed or swapped data."""
    from utils.stacking.memory_telemetry import parse_rollup

    text = 'Rss: 5000 kB\nPss_Anon: 300 kB\nPrivate_Dirty: 280 kB\nSwap: 100 kB\n'
    monkeypatch.setattr(ledger.sys, 'platform', 'linux')
    monkeypatch.setattr(ledger, 'sample_process', lambda *args, **kwargs: parse_rollup(text))
    assert ledger.interpreter_private(1) == 280 * 1024
    text = 'Private_Dirty: 280 kB\n'
    assert ledger.interpreter_private(1) == 0
    assert ledger.observed_private(1) == 0


def test_unsupported_estimate_is_never_a_resource_grant():
    """Keep the unknown policy explicit, even if the machine has spare resources."""
    task = RunTask(2, None, 1, details={'confidence': 'unknown', 'classifier': 'unregistered'})
    result = decide(task, budget=RunBudget(1024, 1024, 4))
    assert result['reason'] == 'unknown demand'
    assert 'unregistered' in str(ledger.refusal(2, result))


def test_recorded_preparation_and_fit_headroom():
    """Replay logged commitments. Only the original map is shared between preparations."""
    raw = 26_492_732_544
    overhead = 170_016_768
    prepare = RunTask(1, None, 67_899_644_376, resident_bytes=27_366_332_544, details={'original_resident_bytes': raw})
    peer = RunTask(2, None, prepare.private_bytes, resident_bytes=raw)
    fit = RunTask(1, None, 91_959_727_464)
    for task, active, credit, available, required, reserved, resident in (
        (peer, prepare, 0, 116840065024, 163505654832, 136139322288, 27366332544),
        (prepare, None, 0, 116840065024, 95435993688, 68069661144, 27366332544),
        (prepare, None, 73007104, 116348835840, 95362986584, 68069661144, 27366332544),
        (peer, prepare, 73007104, 116341897216, 163432647728, 136139322288, 27366332544),
        (fit, None, 0, 115954145280, 92129744232, 92129744232, 0),
        (peer, fit, 0, 115952896000, 186692137920, 160199405376, 26492732544),
    ):
        result = decide(
            task,
            budget=RunBudget(available, 0, 64),
            overhead=overhead,
            observed=credit if active is None else 0,
            active=[Reservation(active, overhead, credit)] if active else [],
        )
        assert result['required_memory_bytes'] == required
        assert result['reserved_private_bytes'] == reserved
        assert result['credited_private_bytes'] == credit
        assert result['resident_bytes'] == resident
        assert result['allowed'] == (active is None)


def test_anonymous_dirty_intersection_can_be_empty(monkeypatch):
    """Even a fresh, owned process can have no provable private overlap."""
    report = dict(
        tgid=17, started=12.0, rss_source='smaps_rollup', rss_bytes=100, anonymous_bytes=40, private_dirty_bytes=55
    )
    monkeypatch.setattr(ledger.sys, 'platform', 'linux')
    monkeypatch.setattr(ledger, 'sample_process', lambda *args, **kwargs: report)
    monkeypatch.setattr(ledger, 'is_fresh', lambda report: True)
    assert ledger.observed_private(17, expected_start=12.0) == 0
    report['anonymous_bytes'] = 70
    assert ledger.observed_private(17, expected_start=12.0) == 25
    assert ledger.observed_private(17, expected_start=13.0) == 0
