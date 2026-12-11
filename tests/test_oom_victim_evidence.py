"""Attribute primary OOM kills using bounded, offline kernel journal fixtures."""

import json
import multiprocessing
from pathlib import Path
import re
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils import oom_restart
from utils.stacking import worker_lifecycle

BOOT = '11111111111111111111111111111111'


def _record(**changes):
    return {
        '_BOOT_ID': BOOT,
        '_TRANSPORT': 'kernel',
        '_SOURCE_BOOTTIME_TIMESTAMP': '95000000',
        'MESSAGE': 'Out of memory: Killed process 4242 (python) total-vm:123kB',
        **changes,
    }


@pytest.fixture
def evidence(monkeypatch):
    monkeypatch.setattr(oom_restart.sys, 'platform', 'linux')
    monkeypatch.setattr(oom_restart.os, 'getpid', lambda: 777)
    monkeypatch.setattr(oom_restart.time, 'monotonic', lambda: 100.0)
    monkeypatch.setattr(oom_restart.time, 'CLOCK_BOOTTIME', 7, raising=False)
    monkeypatch.setattr(oom_restart.time, 'clock_gettime', lambda _clock: 100.0)
    delta = Mock(return_value={'confirmed': True, 'increases': {'/scope': 1}})
    monkeypatch.setattr(oom_restart, 'oom_kill_delta', delta)
    original = Path.read_text

    def proc_text(path, *args, **kwargs):
        if str(path) == '/proc/self/status':
            return 'Name:\tpython\nNSpid:\t777\n'
        if str(path) == '/proc/sys/kernel/random/boot_id':
            return BOOT
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', proc_text)
    journal = Mock(return_value=SimpleNamespace(returncode=0, stdout=json.dumps(_record()).encode()))
    monkeypatch.setattr(oom_restart.subprocess, 'run', journal)
    return SimpleNamespace(journal=journal, delta=delta)


@pytest.mark.parametrize('prefix', ['Out of memory', 'Memory cgroup out of memory'])
def test_fresh_kernel_victim_and_cgroup_delta_are_both_required(evidence, prefix):
    evidence.journal.return_value.stdout = json.dumps(
        _record(MESSAGE=f'{prefix}: Killed process 4242 (python) total-vm:123kB')
    ).encode()
    result = oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)
    assert result['confirmed'] is True
    assert result['victim_pid'] == 4242
    command = evidence.journal.call_args.args[0]
    assert command[0] == '/usr/bin/journalctl'
    assert '--dmesg' in command and f'--boot={BOOT}' in command
    assert '--kernel' not in command
    assert '--grep=^(?:Out of memory|Memory cgroup out of memory): Killed process 4242 \\(' in command
    assert '--case-sensitive=yes' in command
    assert '--lines=256' in command and '--no-pager' in command
    assert evidence.journal.call_args.kwargs['timeout'] == 2
    assert evidence.journal.call_args.kwargs['check'] is False


def test_query_filters_unrelated_kernel_traffic_before_the_record_limit(evidence):
    records = [_record(MESSAGE=f'ordinary kernel boot event {index}') for index in range(300)]
    records.extend(
        [
            _record(MESSAGE='Out of memory: Killed process 42420 (other)'),
            _record(MESSAGE='Out of memory: Killed process 4243 (other)'),
            _record(),
        ]
    )

    def filtered_query(command, **_kwargs):
        expression = next(argument.partition('=')[2] for argument in command if argument.startswith('--grep='))
        selected = [record for record in records if re.search(expression, record['MESSAGE'])]
        assert selected == [_record()]
        return SimpleNamespace(returncode=0, stdout='\n'.join(json.dumps(row) for row in selected[-256:]).encode())

    evidence.journal.side_effect = filtered_query
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is True


@pytest.mark.parametrize(
    'changes',
    [
        {'_BOOT_ID': '22222222222222222222222222222222'},
        {'_TRANSPORT': 'stdout'},
        {'_TRANSPORT': 'syslog'},
        {'_SOURCE_BOOTTIME_TIMESTAMP': '89000000'},
        {'_SOURCE_BOOTTIME_TIMESTAMP': '101000000'},
        {'_SOURCE_BOOTTIME_TIMESTAMP': 'not-a-clock'},
        {'_SOURCE_BOOTTIME_TIMESTAMP': ['95000000', '96000000']},
        {'MESSAGE': 'Out of memory: Killed process 4243 (python) total-vm:123kB'},
        {'MESSAGE': 'application OOM error: Killed process 4242 (python)'},
        {'MESSAGE': 'Out of memory: Killed process 42420 (python)'},
        {'MESSAGE': ['Out of memory: Killed process 4242 (python)']},
        {'MESSAGE': 'oom-kill:task=python,pid=4242'},
    ],
)
def test_unrelated_stale_untrusted_or_ambiguous_records_never_confirm(evidence, changes):
    evidence.journal.return_value.stdout = json.dumps(_record(**changes)).encode()
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is False


def test_journal_receive_time_does_not_substitute_for_kernel_source_time(evidence):
    record = _record()
    record.pop('_SOURCE_BOOTTIME_TIMESTAMP')
    record['__MONOTONIC_TIMESTAMP'] = '95000000'
    evidence.journal.return_value.stdout = json.dumps(record).encode()
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is False


def test_historical_kernel_source_timestamp_is_supported(evidence):
    record = _record()
    record['_SOURCE_MONOTONIC_TIMESTAMP'] = record.pop('_SOURCE_BOOTTIME_TIMESTAMP')
    evidence.journal.return_value.stdout = json.dumps(record).encode()
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is True


def test_suspend_cannot_make_a_stale_pid_record_fresh(evidence, monkeypatch):
    monkeypatch.setattr(oom_restart.time, 'clock_gettime', lambda _clock: 200.0)
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is False
    evidence.journal.return_value.stdout = json.dumps(_record(_SOURCE_BOOTTIME_TIMESTAMP='195000000')).encode()
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is True


def test_missing_or_unchanged_cgroup_counter_avoids_journal_query(evidence):
    evidence.delta.return_value = {'confirmed': False}
    assert oom_restart.confirm_primary_oom({}, 4242, 90.0)['confirmed'] is False
    evidence.journal.assert_not_called()


@pytest.mark.parametrize(
    'failure', [FileNotFoundError(), PermissionError(), subprocess.TimeoutExpired('journalctl', 2)]
)
def test_unavailable_or_timed_out_journal_fails_closed(evidence, failure):
    evidence.journal.side_effect = failure
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is False


@pytest.mark.parametrize('output', [b'{bad json}', b'[]', b'\xff', b'x' * (1024 * 1024 + 1)])
def test_corrupt_or_oversized_journal_fails_closed(evidence, output):
    evidence.journal.return_value.stdout = output
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is False


def test_trailing_corruption_cannot_be_hidden_by_an_earlier_matching_record(evidence):
    evidence.journal.return_value.stdout = json.dumps(_record()).encode() + b'\n{bad json}'
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is False


def test_record_limit_is_a_refusal_even_if_matching_victim_is_present(evidence):
    evidence.journal.return_value.stdout = ('\n'.join(json.dumps(_record()) for _ in range(256))).encode()
    result = oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)
    assert result['confirmed'] is False
    assert result['reason'] == 'kernel evidence query reached its bounded record limit'


def test_nonzero_query_status_never_confirms(evidence):
    evidence.journal.return_value.returncode = 1
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is False


@pytest.mark.parametrize('status', ['Name:\tpython\n', 'NSpid:\t777\t2\n', 'NSpid:\t999\n'])
def test_unavailable_or_detectably_nested_pid_namespace_fails_closed(evidence, monkeypatch, status):
    original = Path.read_text

    def proc_text(path, *args, **kwargs):
        return status if str(path) == '/proc/self/status' else original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', proc_text)
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is False
    evidence.journal.assert_not_called()


@pytest.mark.parametrize('platform', ['darwin', 'win32'])
def test_unsupported_platform_avoids_evidence_io(evidence, monkeypatch, platform):
    monkeypatch.setattr(oom_restart.sys, 'platform', platform)
    assert oom_restart.confirm_primary_oom({'/scope': 0}, 4242, 90.0)['confirmed'] is False
    evidence.delta.assert_not_called()
    evidence.journal.assert_not_called()


@pytest.mark.parametrize('pid, started', [(0, 90.0), (-1, 90.0), (True, 90.0), (4242, -1), (4242, float('nan'))])
def test_invalid_child_identity_or_clock_never_queries_evidence(evidence, pid, started):
    assert oom_restart.confirm_primary_oom({'/scope': 0}, pid, started)['confirmed'] is False
    evidence.journal.assert_not_called()


@pytest.fixture
def unreaped(monkeypatch):
    monkeypatch.setattr(oom_restart.sys, 'platform', 'linux')
    for name, value in {'P_PID': 1, 'WEXITED': 4, 'WNOHANG': 1, 'WNOWAIT': 0x1000000, 'CLD_KILLED': 2}.items():
        monkeypatch.setattr(oom_restart.os, name, value, raising=False)
    waitid = Mock(return_value=None)
    confirm = Mock(return_value={'confirmed': True, 'victim_pid': 4242})
    monkeypatch.setattr(oom_restart.os, 'waitid', waitid, raising=False)
    monkeypatch.setattr(oom_restart, 'confirm_primary_oom', confirm)
    return SimpleNamespace(waitid=waitid, confirm=confirm)


def test_running_child_observation_is_nonblocking_and_does_not_collect_evidence(unreaped):
    assert oom_restart.capture_unreaped_oom(4242, {'/scope': 0}, 90.0) is None
    unreaped.waitid.assert_called_once_with(os.P_PID, 4242, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    unreaped.confirm.assert_not_called()


def test_unreaped_sigkill_collects_evidence_with_the_same_pid_and_launch_bound(unreaped):
    unreaped.waitid.return_value = SimpleNamespace(si_pid=4242, si_code=os.CLD_KILLED, si_status=signal.SIGKILL)
    result = oom_restart.capture_unreaped_oom(4242, {'/scope': 0}, 90.0)
    assert result == {'confirmed': True, 'victim_pid': 4242}
    unreaped.confirm.assert_called_once_with({'/scope': 0}, 4242, 90.0)


@pytest.mark.parametrize('code,status,pid', [(1, 0, 4242), (1, 137, 4242), (2, 15, 4242), (3, 9, 4242), (2, 9, 999)])
def test_ordinary_or_different_terminal_child_never_collects_oom_evidence(unreaped, code, status, pid):
    unreaped.waitid.return_value = SimpleNamespace(si_pid=pid, si_code=code, si_status=status)
    result = oom_restart.capture_unreaped_oom(4242, {'/scope': 0}, 90.0)
    assert result is not None and result['confirmed'] is False
    unreaped.confirm.assert_not_called()


@pytest.mark.parametrize(
    'failure', [ChildProcessError(), ProcessLookupError(), PermissionError(), NotImplementedError()]
)
def test_reaped_unowned_or_unavailable_child_observation_fails_closed(unreaped, failure):
    unreaped.waitid.side_effect = failure
    result = oom_restart.capture_unreaped_oom(4242, {'/scope': 0}, 90.0)
    assert result is not None and result['confirmed'] is False
    unreaped.confirm.assert_not_called()


@pytest.mark.parametrize('platform,pid', [('darwin', 4242), ('win32', 4242), ('linux', 0), ('linux', True)])
def test_unsupported_or_invalid_child_identity_never_observes_process(unreaped, monkeypatch, platform, pid):
    monkeypatch.setattr(oom_restart.sys, 'platform', platform)
    result = oom_restart.capture_unreaped_oom(pid, {'/scope': 0}, 90.0)
    assert result is not None and result['confirmed'] is False
    unreaped.waitid.assert_not_called()
    unreaped.confirm.assert_not_called()


@pytest.mark.skipif(sys.platform != 'linux', reason='actual Linux WNOWAIT zombie ownership')
def test_real_sigkill_child_remains_unreaped_during_evidence_capture(monkeypatch):
    waitid = getattr(os, 'waitid')
    child = subprocess.Popen([sys.executable, '-c', 'import os, signal; os.kill(os.getpid(), signal.SIGKILL)'])
    started = time.monotonic()
    calls = []

    def confirm(baseline, pid, launch_bound):
        observed = waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        assert observed is not None and observed.si_pid == pid and observed.si_status == signal.SIGKILL
        assert (Path('/proc') / str(pid)).exists()
        calls.append((baseline, pid, launch_bound))
        return {'confirmed': True, 'victim_pid': pid}

    monkeypatch.setattr(oom_restart, 'confirm_primary_oom', confirm)
    try:
        waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        result = oom_restart.capture_unreaped_oom(child.pid, {'/scope': 0}, started)
        assert result == {'confirmed': True, 'victim_pid': child.pid}
        assert calls == [({'/scope': 0}, child.pid, started)]
        assert child.wait(timeout=5) == -signal.SIGKILL
        result = oom_restart.capture_unreaped_oom(child.pid, {'/scope': 0}, started)
        assert result is not None and result['confirmed'] is False
        assert len(calls) == 1
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)


def test_worker_record_captures_terminal_evidence_once_without_polling(monkeypatch):
    class UnpolledWorker:
        pid = 4242

        @property
        def exitcode(self):
            raise AssertionError('evidence must be transferred before exitcode can reap the worker')

        def is_alive(self):
            raise AssertionError('evidence capture must not poll the worker')

        def join(self):
            raise AssertionError('evidence capture must not join the worker')

    proof = {'confirmed': True, 'victim_pid': 4242, 'reason': 'injected trusted victim'}
    capture = Mock(side_effect=[None, proof])
    monkeypatch.setattr(worker_lifecycle, 'capture_unreaped_oom', capture)
    record = {'process': UnpolledWorker(), 'started_monotonic': 90.0}
    worker_lifecycle._capture_worker_oom(record, {'/scope': 0})
    assert 'oom_victim_evidence' not in record
    worker_lifecycle._capture_worker_oom(record, {'/scope': 0})
    assert record['oom_victim_evidence'] is proof
    worker_lifecycle._capture_worker_oom(record, {'/scope': 1})
    assert record['oom_victim_evidence'] is proof
    assert capture.call_count == 2
    capture.assert_called_with(4242, {'/scope': 0}, 90.0)


def _spawn_sigkill_worker():
    os.kill(os.getpid(), signal.SIGKILL)


@pytest.mark.skipif(sys.platform != 'linux', reason='actual Linux spawn worker and WNOWAIT PID reservation')
def test_spawn_worker_transfers_victim_evidence_before_multiprocessing_reaps(monkeypatch):
    waitid = getattr(os, 'waitid')
    process = multiprocessing.get_context('spawn').Process(target=_spawn_sigkill_worker)
    process.start()
    record = {'process': process, 'started_monotonic': time.monotonic()}
    baseline = {'/scope': 0}
    calls = []

    def confirm(observed_baseline, pid, launch_bound):
        observed = waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        assert observed is not None and observed.si_pid == pid and observed.si_status == signal.SIGKILL
        calls.append((observed_baseline, pid, launch_bound))
        return {'confirmed': True, 'victim_pid': pid}

    monkeypatch.setattr(oom_restart, 'confirm_primary_oom', confirm)
    try:
        deadline = time.monotonic() + 10
        while 'oom_victim_evidence' not in record:
            worker_lifecycle._capture_worker_oom(record, baseline)
            assert time.monotonic() < deadline, 'spawned worker failed to reach a terminal state'
            time.sleep(0.01)
        proof = record['oom_victim_evidence']
        assert proof == {'confirmed': True, 'victim_pid': process.pid}
        assert calls == [(baseline, process.pid, record['started_monotonic'])]
        assert process.exitcode == -signal.SIGKILL
        process.join(timeout=5)
        worker_lifecycle._capture_worker_oom(record, {'/scope': 1})
        assert record['oom_victim_evidence'] is proof
        assert len(calls) == 1
    finally:
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        process.close()
