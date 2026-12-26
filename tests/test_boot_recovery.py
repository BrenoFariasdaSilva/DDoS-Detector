"""Exercise durable policy, real process ownership and reboot admission safely."""

import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import threading
import time

import psutil
import pytest

from utils import boot_recovery as recovery
from utils import boot_registry
from utils.boot_context import ContextError, ContextNotReady
from utils.boot_policy import BootPolicy
from utils.boot_registry import Registry, scope_identity
from utils.oom_policy import RestartPolicy
from utils.boot_backend import Backend

pytestmark = pytest.mark.skipif(os.name == 'nt', reason='Linux/POSIX flock and process-group ownership')
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv('PYTHONPATH', str(REPO))
    monkeypatch.setattr(boot_registry, 'require_local_storage', lambda _path: None)
    monkeypatch.setattr(recovery, 'require_local_storage', lambda _path: None)
    monkeypatch.setattr(recovery, 'boot_identity', lambda: 'boot-two')
    monkeypatch.setattr(recovery, 'host_identity', lambda: 'test-host')
    monkeypatch.setattr('utils.boot_context.validate_context', lambda *_args: None)
    scope = scope_identity(REPO, 'test-host')
    return Registry(tmp_path / 'host' / scope, REPO, 'test-host')


def context(tmp_path, *, code=None):
    """A bounded trusted fixture acknowledges start via the production registry."""
    script = tmp_path / 'dummy experiment.py'
    body = (
        'import os, pathlib, sys\n'
        'from utils.boot_registry import Registry\n'
        'r = Registry(pathlib.Path(os.environ["DDOS_DETECTOR_BOOT_STATE"]), '
        f'pathlib.Path({str(REPO)!r}), "test-host", check_storage=False)\n'
        'run = os.environ["DDOS_DETECTOR_BOOT_RUN_ID"]\n'
        'r.transition(run, state="running", started=True)\n'
    )
    script.write_text(body + (code or 'sys.exit(0)\n'), encoding='utf-8')
    return {
        'argv': [sys.executable, str(script)],
        'cwd': str(tmp_path),
        'environment': {'PATH': os.defpath, 'HOME': str(tmp_path), 'PYTHONPATH': str(REPO)},
        'output_claims': [str(tmp_path / 'output')],
        'unsafe_reason': None,
    }


def enroll(registry, tmp_path, *, policy=None, oom=True, code=None):
    return recovery.enroll(
        registry,
        context(tmp_path, code=code),
        RestartPolicy(enabled=oom),
        policy or BootPolicy(),
        boot='boot-one',
        ensure=lambda _choice: {'operational': True, 'backend': 'isolated'},
    )


def acknowledge(registry, record):
    return registry.update(record['run_id'], state='running', started=True)


def test_authenticated_records_reject_tampering_schema_and_foreign_scope(registry, tmp_path):
    record = enroll(registry, tmp_path)
    run_id = record['run_id']
    path = registry.path / f'{run_id}.json'
    original = path.read_bytes()
    envelope = json.loads(original)
    envelope['record']['context']['argv'] = ['/bin/sh', '-c', 'untrusted']
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match='authentication'):
        registry.read(run_id)
    path.write_bytes(original)
    with registry.lock('registry'):
        registry.write(run_id, {**registry.read(run_id), 'state': 'completed'})
    with pytest.raises(ValueError, match='resurrected'):
        registry.update(run_id, state='running')
    foreign = Registry(registry.path, tmp_path / 'different clone', 'test-host', check_storage=False)
    with pytest.raises(ValueError, match='mismatch'):
        foreign.read(run_id)


def test_private_permissions_symlinks_and_path_traversal_fail_closed(registry, tmp_path):
    record = enroll(registry, tmp_path)
    path = registry.path / f'{record["run_id"]}.json'
    assert registry.path.stat().st_mode & 0o777 == 0o700
    assert path.stat().st_mode & 0o777 == 0o600
    for invalid in ('../other', '/absolute', 'x' * 32):
        with pytest.raises(ValueError):
            registry.read(invalid)
    path.chmod(0o644)
    with pytest.raises(ValueError, match='0600'):
        registry.read(record['run_id'])
    path.unlink()
    path.symlink_to(tmp_path / 'elsewhere')
    with pytest.raises(OSError):
        registry.read(record['run_id'])


def test_atomic_publication_failure_preserves_committed_record(registry, monkeypatch):
    with registry.lock('registry'):
        registry.write('control', {'maintenance': None})
    original = registry.control()

    def fail_replace(_source, _target):
        raise OSError('injected crash before publication')

    monkeypatch.setattr(boot_registry.os, 'replace', fail_replace)
    with registry.lock('registry'), pytest.raises(OSError, match='injected'):
        registry.write('control', {'maintenance': 'disable'})
    assert registry.control() == original
    assert not list(registry.path.glob('.control.json.*'))


def test_state_root_binding_prevents_hidden_ownership_and_is_read_only_for_diagnostics(tmp_path):
    home = tmp_path / 'account'
    first = tmp_path / 'first-root' / 'scope'
    second = tmp_path / 'second-root' / 'scope'
    boot_registry.bind_state_root(first, 'host', create=False, home=home)
    assert not home.exists()
    boot_registry.bind_state_root(first, 'host', create=True, home=home)
    boot_registry.bind_state_root(first, 'host', create=True, home=home)
    with pytest.raises(ValueError, match='state root changed'):
        boot_registry.bind_state_root(second, 'host', create=True, home=home)
    with pytest.raises(ValueError, match='state root changed'):
        boot_registry.bind_state_root(second, 'host', create=False, home=home)


def test_no_backend_and_maintenance_are_truthful_without_aborting_science(registry, tmp_path):
    calls = []

    def unavailable(choice):
        calls.append(choice)
        raise RuntimeError('no no-login backend allowed')

    original_context = context(tmp_path)
    record = recovery.enroll(
        registry,
        original_context,
        RestartPolicy(),
        BootPolicy(),
        boot='boot-one',
        ensure=unavailable,
    )
    assert record['boot_requested'] is True and record['protection'] == 'blocked'
    assert recovery.run_record(registry, record['run_id'], replay=False) == 0
    assert registry.read(record['run_id'])['state'] == 'completed'
    with registry.lock('registry'):
        registry.write('control', {'maintenance': 'uninstall'})
    record = recovery.enroll(
        registry,
        original_context,
        RestartPolicy(),
        BootPolicy(),
        boot='boot-one',
        ensure=unavailable,
    )
    assert len(calls) == 1
    assert record['protection'] == 'blocked' and 'maintenance' in record['reason']


@pytest.mark.parametrize('state', ['completed', 'cancelled', 'failed', 'blocked', 'exhausted'])
def test_terminal_excluded_and_exhausted_runs_do_not_replay(registry, tmp_path, state):
    record = acknowledge(registry, enroll(registry, tmp_path))
    registry.update(record['run_id'], state=state)
    assert not recovery.prepare_replay(registry, record['run_id'], 'boot-two', validate=lambda *_: None)


def test_only_acknowledged_prior_boot_work_is_claimed_once(registry, tmp_path):
    record = enroll(registry, tmp_path)
    run_id = record['run_id']
    assert not recovery.prepare_replay(registry, run_id, 'boot-two', validate=lambda *_: None)
    acknowledge(registry, record)
    assert not recovery.prepare_replay(registry, run_id, 'boot-one', validate=lambda *_: None)
    assert recovery.prepare_replay(registry, run_id, 'boot-two', validate=lambda *_: None)
    assert not recovery.prepare_replay(registry, run_id, 'boot-two', validate=lambda *_: None)
    assert registry.read(run_id)['attempts'] == 1
    assert registry.read(run_id)['history'][0]['reason'] == 'boot boundary'
    assert recovery.prepare_replay(registry, run_id, 'boot-three', validate=lambda *_: None)
    assert registry.read(run_id)['attempts'] == 2


def test_readiness_is_bounded_and_does_not_charge_launch_budget(registry, tmp_path):
    record = acknowledge(registry, enroll(registry, tmp_path, policy=BootPolicy(readiness_attempts=2)))
    run_id = record['run_id']

    def delayed(*_args):
        raise ContextNotReady('data mount not ready')

    assert not recovery.prepare_replay(registry, run_id, 'boot-two', validate=delayed, clock=lambda: 100)
    assert registry.read(run_id)['state'] == 'deferred'
    assert registry.read(run_id)['attempts'] == 0
    assert not recovery.prepare_replay(registry, run_id, 'boot-two', validate=delayed, clock=lambda: 101)
    assert registry.read(run_id)['readiness_failures'] == 1
    assert not recovery.prepare_replay(registry, run_id, 'boot-two', validate=delayed, clock=lambda: 131)
    assert registry.read(run_id)['state'] == 'blocked'
    assert registry.read(run_id)['readiness_failures'] == 2


def test_incompatibility_blocks_and_attempt_exhaustion_survives_controller_restart(registry, tmp_path):
    record = acknowledge(registry, enroll(registry, tmp_path, policy=BootPolicy(max_attempts=1)))
    run_id = record['run_id']

    def incompatible(*_args):
        raise ContextError('dataset bytes changed')

    assert not recovery.prepare_replay(registry, run_id, 'boot-two', validate=incompatible)
    assert registry.read(run_id)['state'] == 'blocked'
    registry.update(run_id, state='deferred')
    assert recovery.prepare_replay(registry, run_id, 'boot-two', validate=lambda *_: None)
    reopened = Registry(registry.path, REPO, 'test-host')
    assert not recovery.prepare_replay(reopened, run_id, 'boot-three', validate=lambda *_: None)
    assert reopened.read(run_id)['state'] == 'exhausted'


def test_pause_prevents_replay_but_does_not_cancel_existing_run(registry, tmp_path):
    record = acknowledge(registry, enroll(registry, tmp_path))
    with registry.lock('registry'):
        registry.write('control', {'maintenance': 'disable'})
    assert not recovery.prepare_replay(registry, record['run_id'], 'boot-two', validate=lambda *_: None)
    assert registry.read(record['run_id'])['state'] == 'running'
    with registry.lock('registry'):
        registry.write('control', {'maintenance': None})
    assert recovery.prepare_replay(registry, record['run_id'], 'boot-two', validate=lambda *_: None)


def test_pause_between_claim_and_spawn_defers_without_starting_science(registry, tmp_path):
    output = tmp_path / 'must-not-exist'
    record = acknowledge(registry, enroll(registry, tmp_path, code=f'pathlib.Path({str(output)!r}).touch()\n'))
    assert recovery.prepare_replay(registry, record['run_id'], 'boot-two', validate=lambda *_: None)
    with registry.lock('registry'):
        registry.write('control', {'maintenance': 'disable'})
    assert recovery.run_record(registry, record['run_id'], replay=True) == 0
    assert not output.exists()
    updated = registry.read(record['run_id'])
    assert updated['boot'] == 'boot-one' and updated['attempts'] == 0
    assert updated['state'] == 'deferred'
    with registry.lock('registry'):
        registry.write('control', {'maintenance': None})
    assert recovery.prepare_replay(registry, record['run_id'], 'boot-two', validate=lambda *_: None)


@pytest.mark.parametrize('temporary,expected,status', [(True, 'deferred', 75), (False, 'blocked', 78)])
def test_changed_context_after_claim_is_checked_before_spawning(
    registry, tmp_path, monkeypatch, temporary, expected, status
):
    record = acknowledge(registry, enroll(registry, tmp_path))
    run_id = record['run_id']
    assert recovery.prepare_replay(registry, run_id, 'boot-two', validate=lambda *_: None)

    def changed(*_args):
        raise (ContextNotReady('GPU temporarily unavailable') if temporary else ContextError('config changed'))

    monkeypatch.setattr('utils.boot_context.validate_context', changed)
    assert recovery.run_record(registry, run_id, replay=True) == status
    updated = registry.read(run_id)
    assert updated['state'] == expected and updated['boot'] == 'boot-one'
    assert updated['attempts'] == 0
    assert updated['readiness_failures'] == 1


def test_cancellation_wins_race_with_late_context_failure(registry, tmp_path, monkeypatch):
    record = acknowledge(registry, enroll(registry, tmp_path))
    run_id = record['run_id']
    assert recovery.prepare_replay(registry, run_id, 'boot-two', validate=lambda *_: None)

    def cancelled_while_checking(*_args):
        registry.update(run_id, state='cancelled')
        raise ContextError('configuration changed while checking')

    monkeypatch.setattr('utils.boot_context.validate_context', cancelled_while_checking)
    assert recovery.run_record(registry, run_id, replay=True) == 130
    assert registry.read(run_id)['state'] == 'cancelled'


def test_late_readiness_failures_remain_bounded_across_successful_claims(registry, tmp_path, monkeypatch):
    record = acknowledge(registry, enroll(registry, tmp_path, policy=BootPolicy(readiness_attempts=2)))
    run_id = record['run_id']

    def delayed(*_args):
        raise ContextNotReady('device disappeared before launch')

    monkeypatch.setattr('utils.boot_context.validate_context', delayed)
    for expected in ('deferred', 'blocked'):
        assert recovery.prepare_replay(registry, run_id, 'boot-two', validate=lambda *_: None, clock=lambda: 10**12)
        assert recovery.run_record(registry, run_id, replay=True) == 75
        assert registry.read(run_id)['state'] == expected
    assert registry.read(run_id)['readiness_failures'] == 2
    assert registry.read(run_id)['attempts'] == 0
    assert not recovery.prepare_replay(registry, run_id, 'boot-two', validate=lambda *_: None, clock=lambda: 10**12)


def test_live_boot_exclusion_preserves_native_oom_owner_and_budget(registry, tmp_path, monkeypatch):
    record = acknowledge(registry, enroll(registry, tmp_path))
    run_id = record['run_id']
    registry.update(
        run_id,
        state='cancelled',
        boot='boot-two',
        owned_groups=[
            {
                'pid': os.getpgrp(),
                'pgid': os.getpgrp(),
                'sid': os.getsid(0),
                'start': 'test-parent',
                'boot': 'boot-two',
            }
        ],
    )
    monkeypatch.setattr(recovery, 'process_identity', lambda _pid: 'test-start')
    with registry.lock(f'run-{run_id}') as descriptor:
        monkeypatch.setenv(recovery.RUN_ENV, run_id)
        monkeypatch.setenv(recovery.STATE_ENV, str(registry.path))
        monkeypatch.setenv(recovery.LOCK_ENV, str(descriptor))
        recovery.child_handshake()
        recovery.persist_oom_attempt(1)
        assert registry.read(run_id)['state'] == 'cancelled'
        assert registry.read(run_id)['oom_attempt'] == 1
        registry.update(run_id, terminate_requested=True)
        with pytest.raises(ValueError, match='terminal'):
            recovery.inherited_registry()


def test_live_excluded_native_handoff_preserves_tombstone_during_maintenance(registry, tmp_path):
    output = tmp_path / 'native-oom-finished'
    code = (
        'if os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] == "0":\n'
        '    r.update(run, state="cancelled", handoff={"argv": [sys.executable, *sys.argv], '
        '"cwd": str(pathlib.Path.cwd()), "attempt": 1, "delay": 0})\n'
        '    with r.lock("registry"): r.write("control", {"maintenance": "disable"})\n'
        'else:\n'
        f'    pathlib.Path({str(output)!r}).touch()\n'
    )
    record = enroll(registry, tmp_path, code=code)
    assert recovery.run_record(registry, record['run_id'], replay=True) == 0
    assert output.exists()
    assert registry.read(record['run_id'])['state'] == 'cancelled'
    assert registry.read(record['run_id'])['oom_attempt'] == 1
    assert registry.control()['maintenance'] == 'disable'


def test_reboot_consumes_pending_shared_handoff_before_first_child(registry, tmp_path):
    output = tmp_path / 'replayed.json'
    record = enroll(
        registry,
        tmp_path,
        code=(
            'import json\n'
            f'pathlib.Path({str(output)!r}).write_text(json.dumps([sys.argv, '
            'os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"]]))\n'
        ),
    )
    argv = record['context']['argv'] + ['--skip-combinations', 'full&knn&default&0']
    registry.update(
        record['run_id'],
        handoff={'argv': argv, 'cwd': str(tmp_path), 'attempt': 1, 'delay': 0, 'owner': 'shared'},
    )
    assert recovery.run_record(registry, record['run_id'], replay=True) == 0
    invocation, attempt = json.loads(output.read_text())
    assert invocation[-2:] == ['--skip-combinations', 'full&knn&default&0']
    assert attempt == '1'
    final = registry.read(record['run_id'])
    assert final['oom_attempt'] == 1
    assert final['attempts'] == 0
    assert final['handoff'] is None
    assert final['next_argv'] == argv


@pytest.mark.parametrize('mutation', ['argument', 'cwd', 'budget', 'reset'])
def test_invalid_pending_shared_handoff_blocks_without_launch(registry, tmp_path, mutation):
    output = tmp_path / 'must-not-start'
    record = enroll(registry, tmp_path, code=f'pathlib.Path({str(output)!r}).touch()\n')
    handoff = {
        'argv': record['context']['argv'] + ['--skip-combinations', 'full&knn&default&0'],
        'cwd': str(tmp_path),
        'attempt': 1,
        'delay': 0,
        'owner': 'shared',
    }
    if mutation == 'argument':
        handoff['argv'] = record['context']['argv'] + ['--random-state', '999']
    elif mutation == 'cwd':
        handoff['cwd'] = str(tmp_path.parent)
    elif mutation == 'budget':
        handoff['attempt'] = 4
    else:
        handoff['attempt'] = 0
    registry.update(record['run_id'], handoff=handoff)
    assert recovery.run_record(registry, record['run_id'], replay=True) == 78
    assert not output.exists()
    assert registry.read(record['run_id'])['state'] == 'blocked'


def test_unknown_output_scope_cannot_bypass_existing_writer_claim(registry, tmp_path):
    record = enroll(registry, tmp_path)
    unknown = dict(record['context'], output_claims=[], unsafe_reason='unknown output layout')
    with pytest.raises(ValueError, match='conflicts'):
        recovery.enroll(registry, unknown, RestartPolicy(), BootPolicy(), boot='boot-one', ensure=lambda _: {})


def test_controller_restart_counts_surviving_recovered_children_for_admission(registry, tmp_path):
    record = acknowledge(registry, enroll(registry, tmp_path))
    registry.update(record['run_id'], boot='boot-two', attempts=1)
    with registry.lock(f'run-{record["run_id"]}') as descriptor:
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'], pass_fds=(descriptor,))
    try:
        occupied, capacity = recovery.recovery_admission(registry, registry.records(), 'boot-two', set())
        assert occupied == {record['run_id']} and capacity == 1
        # Deliberate exclusion changes replay intent, not the surviving writer's admission slot.
        registry.update(record['run_id'], state='cancelled')
        assert recovery.recovery_admission(registry, registry.records(), 'boot-two', set())[0] == occupied
    finally:
        child.terminate()
        child.wait(timeout=5)
    assert recovery.recovery_admission(registry, registry.records(), 'boot-two', set())[0] == set()


def test_cleanup_rechecks_pid_start_group_and_session_before_escalating(registry, monkeypatch):
    membership = iter([101, 202])
    activity = iter([False, True, True])
    signals = []
    monkeypatch.setattr(recovery, 'process_identity', lambda _pid: 'start')
    monkeypatch.setattr(recovery.os, 'getpgid', lambda _pid: next(membership))
    monkeypatch.setattr(recovery.os, 'getsid', lambda _pid: 101)
    monkeypatch.setattr(recovery, 'group_active', lambda _group: next(activity))
    monkeypatch.setattr(recovery.os, 'killpg', lambda group, sig: signals.append((group, sig)))
    record = {'owned_groups': [{'pid': 101, 'pgid': 101, 'sid': 101, 'start': 'start', 'boot': 'boot-two'}]}
    assert recovery.cleanup_owned_groups(registry, record) == [101]
    assert signals == [(101, signal.SIGTERM)]


def test_cleanup_barrier_releases_resolved_output_claim_without_resurrecting_run(registry, tmp_path, monkeypatch):
    record = enroll(registry, tmp_path)
    registry.update(
        record['run_id'],
        state='failed',
        boot='boot-two',
        cleanup_blocked=True,
        owned_groups=[{'pid': 101, 'pgid': 101, 'sid': 101, 'start': 'start', 'boot': 'boot-two'}],
    )
    monkeypatch.setattr(recovery, 'group_active', lambda _group: True)
    with pytest.raises(ValueError, match='conflicts'):
        enroll(registry, tmp_path)
    occupied, _ = recovery.recovery_admission(registry, registry.records(), 'boot-two', set())
    assert occupied == {record['run_id']}
    monkeypatch.setattr(recovery, 'group_active', lambda _group: False)
    assert enroll(registry, tmp_path)['run_id'] != record['run_id']
    assert registry.read(record['run_id'])['state'] == 'failed'


def test_registry_close_failure_still_cleans_child_and_restores_signal_handlers(registry, tmp_path, monkeypatch):
    record = enroll(registry, tmp_path)
    original = registry.transition
    cleanup = recovery._stop_group
    cleaned = []
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def unavailable(run_id, **fields):
        if fields.get('accept_children') is False:
            raise OSError('registry unavailable during owner close')
        return original(run_id, **fields)

    def stop(child, sig=signal.SIGTERM):
        cleaned.append(child.pid)
        return cleanup(child, sig)

    monkeypatch.setattr(registry, 'transition', unavailable)
    monkeypatch.setattr(recovery, '_stop_group', stop)
    with pytest.raises(OSError, match='owner close'):
        recovery.run_record(registry, record['run_id'], replay=False)
    assert cleaned
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())


def test_read_only_registry_does_not_create_missing_state_or_lock(registry, tmp_path):
    absent = tmp_path / 'absent'
    with pytest.raises(ValueError, match='not initialized'):
        Registry(absent, REPO, 'test-host', create=False)
    assert not absent.exists()
    (registry.path / 'registry.lock').unlink()
    Registry(registry.path, REPO, 'test-host', create=False)
    assert not (registry.path / 'registry.lock').exists()


def test_notice_deduplication_persists_and_notification_failure_does_not_change_state(registry, tmp_path, monkeypatch):
    record = acknowledge(registry, enroll(registry, tmp_path))
    notices = []
    monkeypatch.setattr(recovery, 'announce', lambda event, **_fields: notices.append(event))
    recovery.boot_notice(registry, record['run_id'], 'started')
    reopened = Registry(registry.path, REPO, 'test-host')
    recovery.boot_notice(reopened, record['run_id'], 'started')
    assert notices == ['started']
    assert registry.read(record['run_id'])['state'] == 'running'
    config = tmp_path / 'config.yaml'
    provider = tmp_path / '.env'
    config.write_text('telegram: {enabled: true}\n')
    provider.write_text('TELEGRAM_API_KEY=dummy\nCHAT_ID=1\n')
    registry.update(
        record['run_id'],
        context={
            'config_file': str(config),
            'provider_manifest': {
                str(config): boot_registry.digest(config),
                str(provider): boot_registry.digest(provider),
            },
            'cwd': str(tmp_path),
            'script_name': 'pca',
        },
    )

    def unavailable(*_args):
        raise RuntimeError('notification provider offline')

    monkeypatch.setattr('utils.oom_notifications.build_oom_notification_callback', unavailable)
    recovery.boot_notice(registry, record['run_id'], 'deferred')
    assert notices == ['started', 'deferred', 'notification_unavailable']
    assert registry.read(record['run_id'])['state'] == 'running'


def test_overlapping_outputs_conflict_across_installations_and_live_cancellation(registry, tmp_path):
    record = enroll(registry, tmp_path)
    with pytest.raises(ValueError, match='conflicts'):
        enroll(registry, tmp_path)
    other_repo = tmp_path / 'other clone'
    other = Registry(registry.path.parent / scope_identity(other_repo, 'test-host'), other_repo, 'test-host')
    with pytest.raises(ValueError, match='conflicts'):
        recovery.enroll(other, record['context'], RestartPolicy(), BootPolicy(), boot='boot-one', ensure=lambda _: {})
    registry.update(record['run_id'], state='cancelled')
    with registry.lock(f'run-{record["run_id"]}'):
        with pytest.raises(ValueError, match='conflicts'):
            enroll(registry, tmp_path)
    assert enroll(registry, tmp_path)['run_id'] != record['run_id']


@pytest.mark.parametrize(
    'exit_code,expected,status', [(0, 'completed', 0), (7, 'failed', 7), (143, 'interrupted', 143)]
)
def test_real_child_completion_failure_and_shutdown_exit_semantics(registry, tmp_path, exit_code, expected, status):
    record = enroll(registry, tmp_path, code=f'sys.exit({exit_code})\n')
    assert recovery.run_record(registry, record['run_id'], replay=False) == status
    assert registry.read(record['run_id'])['state'] == expected
    assert registry.read(record['run_id'])['started'] is True


@pytest.mark.parametrize('replay,attempts', [(False, 0), (True, 2)])
@pytest.mark.parametrize('exit_status', [75, 78])
def test_ga_lock_refusal_blocks_without_spending_boot_attempt(registry, tmp_path, replay, attempts, exit_status):
    selected = context(tmp_path, code=f'sys.exit({exit_status})\n')
    selected['script_name'] = 'genetic_algorithm'
    record = recovery.enroll(
        registry,
        selected,
        RestartPolicy(enabled=False),
        BootPolicy(policy='enabled'),
        boot='boot-one',
        ensure=lambda _choice: {'operational': True, 'backend': 'isolated'},
    )
    if attempts:
        registry.update(record['run_id'], attempts=attempts)
    assert recovery.run_record(registry, record['run_id'], replay=replay) == exit_status
    finished = registry.read(record['run_id'])
    assert finished['state'] == 'blocked'
    assert finished['attempts'] == attempts - int(replay)
    assert finished['exit_status'] == exit_status


def test_ga_configuration_drift_is_not_reported_as_lock_failure(registry, tmp_path):
    selected = context(
        tmp_path,
        code=(
            'from utils.oom_supervisor import supervise\n'
            'from utils.oom_policy import RestartPolicy\n'
            'sys.exit(supervise([sys.executable, "-c", "pass"], os.getcwd(), '
            'RestartPolicy(enabled=True), launch_allowed=lambda: False, script_name="genetic_algorithm"))\n'
        ),
    )
    selected['script_name'] = 'genetic_algorithm'
    record = recovery.enroll(
        registry,
        selected,
        RestartPolicy(enabled=True),
        BootPolicy(policy='enabled'),
        boot='boot-one',
        ensure=lambda _choice: {'operational': True, 'backend': 'isolated'},
    )
    assert recovery.run_record(registry, record['run_id'], replay=True) == 79
    finished = registry.read(record['run_id'])
    assert finished['state'] == 'blocked'
    assert finished['reason'] == 'GA configuration or script changed before launch'
    assert finished['attempts'] == 0


def test_recovered_child_keeps_exact_arguments_and_bounded_persistent_logs(registry, tmp_path):
    output = tmp_path / 'arguments.json'
    record = enroll(
        registry,
        tmp_path,
        code=f'pathlib.Path({str(output)!r}).write_text(__import__("json").dumps(sys.argv[1:]))\nprint("recovered")\n',
    )
    args = ['space here', 'ação', '$(touch should-not-exist)', 'quote"', '%literal']
    record['context']['argv'].extend(args)
    with registry.lock('registry'):
        registry.write(record['run_id'], record)
    assert recovery.run_record(registry, record['run_id'], replay=True) == 0
    assert json.loads(output.read_text()) == args
    assert 'recovered' in (registry.path / f'{record["run_id"]}.log').read_text()
    assert not (tmp_path / 'should-not-exist').exists()


def test_lock_is_retained_by_child_after_parent_descriptor_closes(registry):
    with registry.lock('inherited') as descriptor:
        child = subprocess.Popen(
            [sys.executable, '-c', 'import time; time.sleep(1)'],
            pass_fds=(descriptor,),
        )
    try:
        with pytest.raises(BlockingIOError):
            with registry.lock('inherited', blocking=False):
                pytest.fail('child lost the inherited ownership claim')
    finally:
        child.terminate()
        child.wait(timeout=5)
    with registry.lock('inherited', blocking=False):
        pass


def test_same_boot_daemon_restart_and_dry_run_do_not_launch(registry, tmp_path, monkeypatch):
    record = acknowledge(registry, enroll(registry, tmp_path))
    registry.update(record['run_id'], boot='boot-two')
    assert recovery.recover(registry)['launched'] == []
    registry.update(record['run_id'], boot='boot-one')
    inspection = recovery.recover(registry, dry_run=True)
    assert inspection['runs'][0]['prior_boot'] is True
    assert registry.read(record['run_id'])['attempts'] == 0
    monkeypatch.setattr('utils.boot_context.validate_context', lambda *_args: None)
    assert recovery.recover(registry)['launched'] == [record['run_id']]
    assert recovery.recover(registry)['launched'] == []


def test_cancel_excludes_running_work_without_implicit_termination(registry, tmp_path):
    completed = tmp_path / 'completed'
    record = enroll(registry, tmp_path, code=f'import time\ntime.sleep(.5)\npathlib.Path({str(completed)!r}).touch()\n')
    result = []
    thread = threading.Thread(
        target=lambda: result.append(recovery.run_record(registry, record['run_id'], replay=False))
    )
    thread.start()
    deadline = time.monotonic() + 5
    while not registry.read(record['run_id'])['started'] and time.monotonic() < deadline:
        time.sleep(0.01)
    registry.update(record['run_id'], state='cancelled')
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert result == [0] and completed.exists()
    assert registry.read(record['run_id'])['state'] == 'cancelled'


@pytest.mark.parametrize('all_runs', [False, True])
def test_stop_controller_jobs_by_scope(registry, tmp_path, all_runs):
    first = tmp_path / 'first'
    second = tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    records = [enroll(registry, path, code='import time\ntime.sleep(.5)\n') for path in (first, second)]
    for record, script in zip(records, ('main.py', 'stacking.py')):
        registry.update(record['run_id'], context={**record['context'], 'entry': str(REPO / script)})
    results = {}
    threads = [
        threading.Thread(
            target=lambda record=record: results.update(
                {
                    record['run_id']: recovery.run_record(
                        registry,
                        record['run_id'],
                        replay=False,
                    )
                }
            )
        )
        for record in records
    ]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 5
    while not all(registry.read(record['run_id'])['started'] for record in records) and time.monotonic() < deadline:
        time.sleep(0.01)
    entries = set() if all_runs else {str(REPO / 'main.py')}
    assert recovery._stop_experiments(registry, entries, all_runs=all_runs) == 0
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert results[records[0]['run_id']] == 130
    assert results[records[1]['run_id']] == (130 if all_runs else 0)
    assert registry.read(records[1]['run_id'])['state'] == ('cancelled' if all_runs else 'completed')


def test_all_real_entrypoints_reach_early_shared_hook_and_imports_remain_inert():
    for name in recovery.EXPERIMENTS:
        source = (REPO / f'{name}.py').read_text()
        assert 'if __name__ == "__main__":' in source
        assert 'maybe_stacking_boot_launch(__file__)' in source if name == 'stacking' else 'maybe_supervise(' in source
    child = subprocess.run(
        [sys.executable, '-c', 'import utils.boot_recovery; import utils.boot_registry'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert child.stdout == child.stderr == ''


@pytest.mark.parametrize('action', ['test', 'status', 'install'])
def test_unsupported_windows_cli_never_touches_registry_or_services(monkeypatch, capsys, action):
    monkeypatch.setattr(recovery.sys, 'platform', 'win32')

    def forbidden(*_args, **_kwargs):
        raise AssertionError('unsupported CLI must not inspect or create recovery state')

    monkeypatch.setattr(recovery, 'Registry', forbidden)
    assert recovery.management([action]) == 2
    assert json.loads(capsys.readouterr().out)['status'] == 'BLOCKED'


@pytest.mark.parametrize('entry', ['pca', 'stacking'])
def test_ordinary_oom_launch_provisions_and_enrolls_without_an_install_step(registry, tmp_path, monkeypatch, entry):
    from utils import boot_registry as registry_module
    from utils import oom_supervisor

    config = tmp_path / 'config.yaml'
    config.write_text('execution: {}\n')
    home = tmp_path / 'account'
    home.mkdir(mode=0o700)
    crontab = ['# unrelated job\n15 * * * * /bin/true\n']
    calls = []

    def command(argv, **kwargs):
        calls.append(argv)
        if argv[0] == 'loginctl':
            return subprocess.CompletedProcess(argv, 0, 'yes\n', '')
        if argv[0] == 'systemctl':
            active = '--user' not in argv
            return subprocess.CompletedProcess(argv, 0 if active else 1, 'active\n' if active else '', '')
        if argv == ['crontab', '-l']:
            return subprocess.CompletedProcess(argv, 0, crontab[0], '')
        if argv == ['crontab', '-']:
            crontab[0] = kwargs['input']
            return subprocess.CompletedProcess(argv, 0, '', '')
        raise AssertionError(f'unexpected backend command: {argv}')

    backend = Backend(
        REPO,
        registry.path,
        registry.scope,
        registry.host,
        runner=command,
        home=home,
        config_home=home / '.config',
        platform='linux',
        bootstrap_python=sys.executable,
    )
    captured = context(tmp_path)
    monkeypatch.setattr(recovery.sys, 'platform', 'linux')
    monkeypatch.setattr(recovery, 'state_path', lambda *_args: registry.path)
    monkeypatch.setattr(recovery, '_backend', lambda *_args: backend)
    monkeypatch.setattr('utils.boot_context.capture_context', lambda *_args: captured)
    monkeypatch.setattr(
        recovery,
        'bind_state_root',
        lambda state, host, **kwargs: registry_module.bind_state_root(
            state,
            host,
            home=home,
            **kwargs,
        ),
    )

    def launch(*flags):
        path = REPO / f'{entry}.py'
        arguments = [str(path), '--config', str(config), *flags]
        monkeypatch.setattr(sys, 'argv', arguments)
        monkeypatch.setattr(sys, 'orig_argv', [sys.executable, *arguments])
        if entry == 'stacking':
            recovery.maybe_stacking_boot_launch(str(path))
        else:
            oom_supervisor.maybe_supervise(str(path), entry)

    for _ in range(2):
        with pytest.raises(SystemExit) as completed:
            launch()
        assert completed.value.code == 0
    records = registry.records()
    assert len(records) == 2 and all(record['state'] == 'completed' for record in records)
    assert all(record['boot_requested'] and record['oom_policy']['enabled'] for record in records)
    assert crontab[0].count('@reboot') == 1 and '# unrelated job' in crontab[0]
    config.write_text('execution: {oom_recovery: {enabled: false}}\n')
    expected = 2
    if entry == 'stacking':
        with pytest.raises(SystemExit) as native_default:
            launch()
        assert native_default.value.code == 0
        expected += 1  # The native legacy default overrides the shared disable.
    else:
        launch()
    before = len(calls)
    launch('--no-auto-restart-on-oom')
    assert len(registry.records()) == expected and len(calls) == before
    with pytest.raises(ValueError, match='cannot be disabled'):
        launch('--auto-restart-on-oom', '--boot-recovery', 'disabled')
    assert len(registry.records()) == expected and len(calls) == before
    with pytest.raises(SystemExit) as standalone:
        launch('--no-auto-restart-on-oom', '--boot-recovery', 'enabled')
    assert standalone.value.code == 0
    assert any(record['oom_policy']['enabled'] is False for record in registry.records())
    assert crontab[0].count('@reboot') == 1


def _notice_context(registry, record, tmp_path):
    """Attach only synthetic original notification metadata to a fixture run."""
    from utils.oom_notifications import CONTEXT_ENV

    captured = dict(record['context'])
    captured['environment'] = {
        **captured.get('environment', {}),
        CONTEXT_ENV: json.dumps(
            {
                'execution_id': '1B5',
                'script': 'pca',
                'cwd': str(tmp_path),
                'telegram_enabled': True,
                'boot_attempt': 0,
                'oom_attempt': 0,
            }
        ),
    }
    captured.update(script_name='pca', cwd=str(tmp_path))
    return registry.update(record['run_id'], context=captured)


def _capture_notices(monkeypatch, *, accepted=True):
    """Replace only the durable publication boundary, never recovery decisions."""
    captured = []

    class Callback:
        def __call__(self, event):
            captured.append(event)
            return accepted

        def close(self):
            pass

    monkeypatch.setattr('utils.oom_notifications.build_oom_notification_callback', lambda *_args: Callback())
    return captured


def test_prior_boot_detection_precedes_resource_deferral_and_exhaustion(registry, tmp_path, monkeypatch):
    record = _notice_context(registry, acknowledge(registry, enroll(registry, tmp_path)), tmp_path)
    sent = _capture_notices(monkeypatch)

    def unavailable(*_args):
        raise ContextNotReady('input storage is not mounted')

    assert recovery.prepare_replay(registry, record['run_id'], 'boot-two', validate=unavailable) is False
    assert [event['event'] for event in sent] == ['boot_detected', 'boot_deferred']
    assert all('power outage' not in str(event).lower() for event in sent)
    assert registry.read(record['run_id'])['state'] == 'deferred'
    registry.update(record['run_id'], attempts=3, next_at=0)
    assert recovery.prepare_replay(registry, record['run_id'], 'boot-two', validate=unavailable) is False
    assert sent[-1]['event'] == 'boot_exhausted'
    assert registry.read(record['run_id'])['state'] == 'exhausted'


@pytest.mark.parametrize('kind,expected', [('boot', (1, 3)), ('oom', (2, 5))])
def test_owner_completion_uses_actual_independent_attempt_budget(registry, tmp_path, monkeypatch, kind, expected):
    record = _notice_context(registry, acknowledge(registry, enroll(registry, tmp_path)), tmp_path)
    registry.update(
        record['run_id'],
        attempts=1,
        oom_attempt=2,
        notification_start_reason=kind,
        notification_cleanup_verified=True,
        oom_policy={
            'enabled': True,
            'max_restart_attempts': 5,
            'restart_delay_seconds': 0,
            'backoff_factor': 2,
            'max_restart_delay_seconds': 0,
        },
    )
    sent = _capture_notices(monkeypatch)
    recovery.boot_notice(registry, record['run_id'], 'completed')
    assert (sent[0]['attempt'], sent[0]['max_attempts']) == expected
    assert sent[0]['execution_id'] == '1B5'


def test_boot_notice_failure_remains_retryable_until_durable_ack(registry, tmp_path, monkeypatch):
    record = _notice_context(registry, acknowledge(registry, enroll(registry, tmp_path)), tmp_path)
    failed = _capture_notices(monkeypatch, accepted=False)
    recovery.boot_notice(registry, record['run_id'], 'started')
    assert failed and 'last_notice' not in registry.read(record['run_id'])
    accepted = _capture_notices(monkeypatch)
    recovery.boot_notice(registry, record['run_id'], 'started')
    reopened = Registry(registry.path, REPO, 'test-host')
    recovery.boot_notice(reopened, record['run_id'], 'started')
    assert len(accepted) == 1
    assert registry.read(record['run_id'])['state'] == 'running'


def test_reconciliation_recovers_missing_native_and_completion_notices(registry, tmp_path, monkeypatch):
    record = _notice_context(registry, acknowledge(registry, enroll(registry, tmp_path)), tmp_path)
    registry.update(
        record['run_id'],
        state='completed',
        attempts=1,
        boot='boot-two',
        notification_start_reason='boot',
        notification_cleanup_verified=True,
        notification_progress={
            'execution_id': '1B5',
            'boot_attempt': 1,
            'oom_attempt': 0,
            'recovery_kind': 'boot',
            'checkpoint': 'native.json',
            'progress': 'validated model',
            'observed_at': 1000,
        },
    )
    sent = _capture_notices(monkeypatch)
    wakes = []
    monkeypatch.setattr('utils.oom_notifications._kick_drainer', lambda directory: wakes.append(directory))
    recovery.reconcile_notifications(registry)
    recovery.reconcile_notifications(registry)
    assert [event['event'] for event in sent] == ['boot_resumed', 'boot_completed']
    assert sent[0]['timestamp_epoch'] == 1000
    assert sent[0]['checkpoint'] == 'native.json'
    assert wakes
    assert registry.read(record['run_id'])['state'] == 'completed'


def test_invalid_or_oom_only_progress_never_reports_boot_resume(registry, tmp_path, monkeypatch):
    record = _notice_context(registry, acknowledge(registry, enroll(registry, tmp_path)), tmp_path)
    sent = _capture_notices(monkeypatch)
    for proof in (
        None,
        {'execution_id': 'different'},
        {
            'execution_id': '1B5',
            'boot_attempt': 0,
            'oom_attempt': 0,
            'recovery_kind': 'oom',
            'checkpoint': 'model',
            'progress': 'verified fold',
        },
    ):
        registry.update(record['run_id'], notification_progress=proof)
        recovery.boot_notice(registry, record['run_id'], 'resumed')
    assert sent == []


def test_initial_blocked_protection_is_notified_without_changing_launch_policy(registry, tmp_path, monkeypatch):
    from utils.oom_notifications import CONTEXT_ENV

    captured = context(tmp_path)
    captured.update(script_name='pca')
    captured['environment'][CONTEXT_ENV] = json.dumps({'execution_id': '1B5', 'telegram_enabled': True})
    sent = _capture_notices(monkeypatch)
    record = recovery.enroll(
        registry,
        captured,
        RestartPolicy(),
        BootPolicy(),
        boot='boot-one',
        ensure=lambda _choice: {'operational': False, 'reason': 'no permitted backend'},
    )
    assert record['protection'] == 'blocked' and record['state'] == 'registered'
    assert len(sent) == 1 and sent[0]['event'] == 'boot_blocked'
    assert 'no permitted backend' in sent[0]['reason']


def test_dry_run_never_wakes_notification_workers(registry, tmp_path, monkeypatch):
    enroll(registry, tmp_path)
    monkeypatch.setattr(recovery, 'reconcile_notifications', lambda *_args: pytest.fail('dry run woke sender'))
    assert recovery.recover(registry, dry_run=True)['dry_run'] is True


def test_historical_notifications_keep_original_boot_and_timestamp(registry, tmp_path, monkeypatch):
    record = _notice_context(registry, acknowledge(registry, enroll(registry, tmp_path)), tmp_path)
    registry.update(
        record['run_id'],
        state='completed',
        attempts=1,
        boot='original-boot',
        completed_at=2000,
        notification_cleanup_verified=True,
        notification_progress={
            'execution_id': '1B5',
            'boot_attempt': 1,
            'oom_attempt': 0,
            'recovery_kind': 'boot',
            'checkpoint': 'native.json',
            'progress': 'validated model',
            'observed_at': 1000,
        },
    )
    sent = _capture_notices(monkeypatch)
    monkeypatch.setattr('utils.oom_notifications._kick_drainer', lambda *_args: None)
    recovery.reconcile_notifications(registry)
    assert [event['timestamp_epoch'] for event in sent] == [1000, 2000]
    assert all(event['boot_id'] == 'original-boot' for event in sent)
    monkeypatch.setattr(recovery, 'boot_identity', lambda: 'a-later-boot')
    recovery.reconcile_notifications(registry)
    assert len(sent) == 2
    registry.update(record['run_id'], last_notice=None, notice_receipts=[])
    recovery.reconcile_notifications(registry)
    assert [event['timestamp_epoch'] for event in sent[2:]] == [1000, 2000]
    assert all(event['boot_id'] == 'original-boot' for event in sent[2:])


def test_admission_wait_notice_does_not_charge_retry_or_change_state(registry, tmp_path, monkeypatch):
    record = _notice_context(registry, acknowledge(registry, enroll(registry, tmp_path)), tmp_path)
    sent = _capture_notices(monkeypatch)
    before = registry.read(record['run_id'])
    recovery.boot_notice(
        registry,
        record['run_id'],
        'deferred',
        current_boot='boot-two',
        reason_override='Awaiting an available recovery admission slot',
    )
    after = registry.read(record['run_id'])
    assert len(sent) == 1 and 'admission slot' in sent[0]['reason']
    assert after['attempts'] == before['attempts']
    assert after['oom_attempt'] == before['oom_attempt']
    assert after['state'] == before['state']
    assert after['reason'] == before['reason']


def test_completion_notice_waits_for_successful_owned_cleanup(registry, tmp_path, monkeypatch):
    record = _notice_context(registry, acknowledge(registry, enroll(registry, tmp_path)), tmp_path)
    registry.update(record['run_id'], attempts=1)
    sent = _capture_notices(monkeypatch)
    monkeypatch.setattr(recovery, 'cleanup_owned_groups', lambda *_args: [999999])
    assert recovery.run_record(registry, record['run_id'], replay=True) == 0
    assert 'boot_completed' not in [event['event'] for event in sent]
    assert sent[-1]['event'] == 'boot_blocked'
    assert registry.read(record['run_id'])['cleanup_blocked'] is True
    monkeypatch.setattr('utils.oom_notifications._kick_drainer', lambda *_args: None)
    recovery.reconcile_notifications(registry)
    assert 'boot_completed' not in [event['event'] for event in sent]


def test_optional_cleanup_notification_metadata_failure_keeps_scientific_exit(registry, tmp_path, monkeypatch):
    record = _notice_context(registry, acknowledge(registry, enroll(registry, tmp_path)), tmp_path)
    registry.update(record['run_id'], attempts=1)
    sent = _capture_notices(monkeypatch)
    transition = registry.transition

    def unavailable(identity, **fields):
        if fields.get('notification_cleanup_verified') is True:
            raise OSError('notification metadata unavailable')
        return transition(identity, **fields)

    monkeypatch.setattr(registry, 'transition', unavailable)
    assert recovery.run_record(registry, record['run_id'], replay=True) == 0
    assert registry.read(record['run_id'])['state'] == 'completed'
    assert 'boot_completed' not in [event['event'] for event in sent]


def test_outbound_worker_cannot_hold_recovered_scientific_output_open(registry, tmp_path):
    marker = tmp_path / 'notification-worker.json'
    code = (
        'import json, subprocess, time, psutil\n'
        'from utils import oom_notifications, telegram_queue\n'
        'original_popen = subprocess.Popen\n'
        'def isolated_delivery_worker(_argv, **kwargs):\n'
        '    process = original_popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)\n'
        f'    pathlib.Path({str(marker)!r}).write_text(json.dumps({{"pid": process.pid, '
        '"start": psutil.Process(process.pid).create_time()}))\n'
        '    return process\n'
        'subprocess.Popen = isolated_delivery_worker\n'
        'telegram_queue.enqueue("isolated-token", "isolated-chat", ["synthetic queued notice"])\n'
        'oom_notifications._kick_drainer(str(pathlib.Path.cwd()), ("isolated-token", "isolated-chat"))\n'
    )
    captured = context(tmp_path, code=code)
    captured['environment']['XDG_STATE_HOME'] = str(tmp_path / 'notification-state')
    record = recovery.enroll(
        registry, captured, RestartPolicy(), BootPolicy(), boot='boot-one', ensure=lambda _choice: {'operational': True}
    )
    acknowledge(registry, record)
    started = time.monotonic()
    try:
        assert recovery.run_record(registry, record['run_id'], replay=True) == 0
        assert time.monotonic() - started < 8
        identity = json.loads(marker.read_text())
        worker = psutil.Process(identity['pid'])
        assert worker.create_time() == identity['start']
        assert worker.is_running()
        assert registry.read(record['run_id'])['state'] == 'completed'
    finally:
        if marker.exists():
            identity = json.loads(marker.read_text())
            try:
                worker = psutil.Process(identity['pid'])
                if worker.create_time() == identity['start']:
                    worker.terminate()
                    worker.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass


def _provider_record(registry, directory, label, *, code=None):
    from utils.service_setup import provider_snapshot
    from utils.oom_notifications import CONTEXT_ENV

    directory.mkdir()
    secret = directory / 'producer.secret'
    secret.write_text('isolated-provider-secret-' + label + 'x' * 40, encoding='utf-8')
    secret.chmod(0o600)
    provider = directory / 'producer.env'
    provider.write_text(
        'TELEGRAM_API_KEY=123456:isolated-shared-bot\nCHAT_ID=isolated-shared-chat\n'
        f'XDG_STATE_HOME={directory / "delivery-state"}\n'
        'DDOS_TELEGRAM_RELAY_URL=https://relay.example.invalid\n'
        f'DDOS_TELEGRAM_RELAY_PRODUCER={label}\nDDOS_TELEGRAM_RELAY_BOT=research\n'
        f'DDOS_TELEGRAM_RELAY_SECRET_FILE={secret}\nOMP_NUM_THREADS=99\n',
        encoding='utf-8',
    )
    provider.chmod(0o600)
    values, manifest = provider_snapshot(provider)
    captured = context(directory, code=code)
    captured.update(script_name='pca', provider_manifest=manifest)
    captured['environment'].update(
        DDOS_TELEGRAM_ENV_FILE=str(provider), XDG_STATE_HOME=values['XDG_STATE_HOME'], OMP_NUM_THREADS='3'
    )
    captured['environment'][CONTEXT_ENV] = json.dumps(
        {'telegram_enabled': True, 'execution_id': label, 'script': 'pca'}
    )
    record = recovery.enroll(
        registry,
        captured,
        RestartPolicy(enabled=False),
        BootPolicy(policy='enabled'),
        boot='boot-one',
        ensure=lambda _choice: {'operational': True, 'backend': 'isolated'},
    )
    return record, values


def test_concurrent_private_boot_notices_keep_provider_outboxes_isolated(registry, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from utils import oom_notifications, telegram_queue, telegram_relay

    monkeypatch.setattr(oom_notifications, '_local_ip', lambda: '192.0.2.1')
    monkeypatch.setattr(oom_notifications.socket, 'gethostname', lambda: 'fixture-host')
    records = [_provider_record(registry, tmp_path / label, label) for label in ('producer-one', 'producer-two')]
    original = dict(os.environ)
    barrier = threading.Barrier(2)
    wakes = []

    def capture_wake(directory, credentials=None):
        url, producer, _, _ = telegram_relay._client_settings()
        barrier.wait(timeout=5)
        wakes.append((directory, producer, url, telegram_queue.environment()['XDG_STATE_HOME']))

    monkeypatch.setattr(oom_notifications, '_kick_drainer', capture_wake)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(recovery.boot_notice, registry, record['run_id'], 'started') for record, _ in records]
        for future in futures:
            future.result(timeout=10)
    assert dict(os.environ) == original
    assert {entry[1] for entry in wakes} == {'producer-one', 'producer-two'}
    for record, values in records:
        with telegram_queue.delivery_environment(values):
            path, _ = telegram_queue.queue_paths(values['TELEGRAM_API_KEY'], values['CHAT_ID'])
        queued = telegram_queue.read_queue(path)
        assert len(queued) == 1
        assert queued[0]['context']['execution_id'] == values['DDOS_TELEGRAM_RELAY_PRODUCER']
        assert registry.read(record['run_id'])['last_notice'][0] == 'started'
        serialized = json.dumps(registry.read(record['run_id']))
        assert 'isolated-shared-bot' not in serialized
        assert 'isolated-provider-secret' not in serialized


def test_replay_child_restores_provider_without_changing_scientific_invocation(registry, tmp_path, monkeypatch):
    from utils import oom_notifications

    code = (
        'import json\n'
        'names=["TELEGRAM_API_KEY","CHAT_ID","XDG_STATE_HOME","DDOS_TELEGRAM_RELAY_PRODUCER","OMP_NUM_THREADS"]\n'
        'pathlib.Path("replayed-environment.json").write_text(json.dumps({key:os.environ.get(key) for key in names}))\n'
    )
    record, values = _provider_record(registry, tmp_path / 'replay-provider', 'replayed-host', code=code)
    original_argv = record['context']['argv'][:]
    monkeypatch.setattr(oom_notifications, '_kick_drainer', lambda *_args: None)
    assert recovery.prepare_replay(
        registry, acknowledge(registry, record)['run_id'], 'boot-two', validate=lambda *_args: None
    )
    original = dict(os.environ)
    assert recovery.run_record(registry, record['run_id'], replay=True) == 0
    restored = json.loads((Path(record['context']['cwd']) / 'replayed-environment.json').read_text())
    assert restored['TELEGRAM_API_KEY'] == values['TELEGRAM_API_KEY']
    assert restored['DDOS_TELEGRAM_RELAY_PRODUCER'] == 'replayed-host'
    assert restored['XDG_STATE_HOME'] == values['XDG_STATE_HOME']
    assert restored['OMP_NUM_THREADS'] == '3'
    assert registry.read(record['run_id'])['context']['argv'] == original_argv
    assert dict(os.environ) == original


def managed_run(registry, root, script):
    directory = root / script
    directory.mkdir()
    record = enroll(registry, directory)
    return registry.update(record['run_id'], context={**record['context'], 'entry': str(REPO / script)})['run_id']


@pytest.fixture
def stop_make(registry, tmp_path):
    """Exercise Make and management with only the temporary registry reachable."""
    runner = tmp_path / 'runner'
    runner.write_text(
        '#!/bin/sh\nexec "$TEST_PYTHON" -c \'\n'
        'import os, sys, psutil\n'
        'from pathlib import Path\n'
        'from utils import boot_recovery as r, boot_registry as b\n'
        'assert sys.argv[1:3] == ["-m", "utils.boot_recovery"]\n'
        'r.host_identity = lambda: "test-host"\n'
        'r.boot_identity = lambda: "boot-two"\n'
        'r.state_path = lambda *_: Path(os.environ["TEST_STATE"])\n'
        'r.bind_state_root = lambda *a, **kw: None\n'
        'r.require_local_storage = b.require_local_storage = lambda _: None\n'
        'sys.platform = "linux"\n'
        'sys.exit(r.management(sys.argv[3:]))\n'
        '\' "$@"\n'
    )
    runner.chmod(0o700)

    def invoke(target, *args):
        return subprocess.run(
            ['make', target, f'PYTHON={runner}', *args],
            cwd=REPO,
            env={**os.environ, 'TEST_STATE': str(registry.path), 'TEST_PYTHON': sys.executable},
            capture_output=True,
            text=True,
            timeout=10,
        )

    return invoke


def test_selective_stop_rejects_every_invalid_list_before_writes(registry, tmp_path, stop_make):
    managed_run(registry, tmp_path, 'stacking.py')
    before = registry.records()
    for args in (
        [],
        [''],
        ['   '],
        ['missing.py'],
        ['stacking.py ../main.py'],
        ['stacking.py *.py'],
        ['stacking.py/'],
        ['stacking.py missing.py'],
        ['README.md'],
        ['/tmp/main.py'],
    ):
        with pytest.raises(ValueError):
            recovery.management(['stop-experiments', *args])
        result = stop_make('stop-experiments', *(f'ARGS={arg}' for arg in args))
        assert result.returncode != 0
        assert registry.records() == before
    with pytest.raises(ValueError):
        recovery._stop_experiments(registry, set())


def test_selective_stop_releases_only_exact_claims(registry, tmp_path, stop_make):
    first, second, third = [managed_run(registry, tmp_path, name) for name in ('stacking.py', 'main.py', 'pca.py')]
    result = stop_make('stop-experiments', 'ARGS=Dashboards/research/stacking.py')
    assert result.returncode == 0
    assert registry.read(first)['state'] == 'registered'
    artifact = tmp_path / 'stacking.py' / 'checkpoint'
    artifact.write_text('keep')
    untouched = registry.read(second)
    registry.update(first, state='deferred', started=True)
    for _ in range(2):
        result = stop_make('stop-experiments', 'ARGS=./stacking.py stacking.py')
        assert result.returncode == 0, result.stderr
        assert registry.read(first)['state'] == 'cancelled'
        assert registry.read(second) == untouched
        assert not recovery.prepare_replay(registry, first, 'boot-two')
    assert artifact.read_text() == 'keep'
    result = stop_make('stop-experiments', 'ARGS=main.py pca.py')
    assert result.returncode == 0, result.stderr
    assert all(registry.read(key)['state'] == 'cancelled' for key in (second, third))
    assert enroll(registry, tmp_path / 'stacking.py')['run_id'] != first


def test_stop_reports_unreleased_claim(registry, tmp_path, monkeypatch):
    key = managed_run(registry, tmp_path, 'main.py')
    with registry.lock(f'run-{key}'):
        monkeypatch.setattr(recovery.time, 'monotonic', iter([0, 31]).__next__)
        assert recovery._stop_experiments(registry, {str(REPO / 'main.py')}) == 2


@pytest.mark.skipif(sys.platform != 'linux', reason='kernel start ticks require Linux')
def test_stop_cleans_verified_orphan_session(registry, tmp_path):
    key = managed_run(registry, tmp_path, 'main.py')
    with subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'], start_new_session=True) as child:
        try:
            group = dict(
                pid=child.pid,
                pgid=child.pid,
                sid=child.pid,
                start=recovery.process_identity(child.pid),
                boot='boot-two',
            )
            registry.update(key, state='cancelled', boot='boot-two', owned_groups=[group])
            assert recovery._stop_experiments(registry, {str(REPO / 'main.py')}) == 0
            assert child.wait(timeout=2) == -signal.SIGTERM
            assert not registry.read(key)['cleanup_blocked']
        finally:
            if child.poll() is None:
                child.kill()


def test_stop_reports_preserved_overlapping_owner(registry, tmp_path, capsys):
    first = managed_run(registry, tmp_path, 'main.py')
    second = managed_run(registry, tmp_path, 'pca.py')
    other = registry.read(second)
    context = registry.read(first)['context']
    registry.update(first, context={**context, 'output_claims': other['context']['output_claims']})
    assert recovery._stop_experiments(registry, {str(REPO / 'main.py')}) == 2
    assert second in capsys.readouterr().err
    assert registry.read(second) == other


@pytest.mark.parametrize('args', [(), ('ARGS=',)])
def test_stop_all_is_explicit_and_scoped(registry, tmp_path, stop_make, args):
    keys = [managed_run(registry, tmp_path, name) for name in ('main.py', 'stacking.py')]
    other_repo = tmp_path / 'other'
    other = Registry(registry.path.parent / scope_identity(other_repo, 'test-host'), other_repo, 'test-host')
    other_repo.mkdir()
    foreign = enroll(other, other_repo)
    before = registry.records()
    assert stop_make('stop-all-experiments', 'ARGS=main.py', 'ARGS=').returncode != 0
    assert stop_make('stop-experiments', 'ARGS=missing.py', 'ARGS=main.py').returncode != 0
    assert stop_make('stop-experiments', 'stop-all-experiments').returncode != 0
    for invalid in ('main.py', 'main.py stacking.py', '--', '--retry', '   ', '$(EMPTY)'):
        with pytest.raises(ValueError):
            recovery.management(['stop-all-experiments', invalid])
        assert stop_make('stop-all-experiments', f'ARGS={invalid}').returncode != 0
        assert registry.records() == before
    with pytest.raises(ValueError):
        recovery._stop_experiments(registry, {str(REPO / 'main.py')}, all_runs=True)
    for _ in range(2):
        result = stop_make('stop-all-experiments', *args)
        assert result.returncode == 0, result.stderr
        assert all(registry.read(key)['state'] == 'cancelled' for key in keys)
        assert other.read(foreign['run_id'])['state'] == 'registered'


def test_stop_all_refuses_foreign_account(registry, tmp_path, monkeypatch):
    key = managed_run(registry, tmp_path, 'stacking.py')
    original = registry.read(key)
    uid = os.getuid()
    with monkeypatch.context() as patch:
        patch.setattr(os, 'getuid', lambda: uid + 1)
        with pytest.raises(ValueError, match='owned by this account'):
            recovery._stop_experiments(registry, set(), all_runs=True)
    assert registry.read(key) == original


def test_reconcile_checkout_wakes_only_the_producer_outbox(tmp_path, monkeypatch):
    """Boot reconciliation must use the same provider as direct recovery notices."""
    from unittest.mock import Mock

    from utils import oom_notifications, telegram_queue

    for name in list(os.environ):
        if name.startswith(('TELEGRAM_', 'DDOS_TELEGRAM_')) or name == 'CHAT_ID':
            monkeypatch.delenv(name)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    (tmp_path / '.env').write_text(
        'TELEGRAM_API_KEY=100:fixture\nCHAT_ID=123\nDDOS_TELEGRAM_CONTROL_MODE=shared\n'
        'DDOS_TELEGRAM_RELAY_URL=https://relay.invalid\nDDOS_TELEGRAM_RELAY_PRODUCER=one\n'
    )
    notice = {oom_notifications.CONTEXT_ENV: json.dumps({'telegram_enabled': True})}
    registry = Mock(spec=Registry)
    registry.records.return_value = [{'context': {'cwd': str(tmp_path), 'environment': notice}, 'attempts': 0}]
    start = Mock()
    monkeypatch.setattr(oom_notifications.subprocess, 'Popen', start)
    monkeypatch.setattr(oom_notifications, '_DRAINER', None)
    telegram_queue.enqueue('100:fixture', '123', ['old local record'])
    recovery.reconcile_notifications(registry)
    start.assert_not_called()
    with telegram_queue.delivery_environment(oom_notifications._checkout_environment(str(tmp_path))):
        telegram_queue.enqueue('100:fixture', '123', ['producer record'])
    recovery.reconcile_notifications(registry)
    start.assert_called_once()
    env = start.call_args.kwargs['env']
    assert env['DDOS_TELEGRAM_RELAY_PRODUCER'] == 'one'
    assert env['DDOS_TELEGRAM_CONTROL_MODE'] == 'shared'
