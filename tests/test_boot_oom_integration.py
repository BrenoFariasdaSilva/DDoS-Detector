"""Run nested boot/OOM ownership through real bounded Linux child processes."""

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='actual Linux boot identity and inherited FD lifecycle')
REPO = Path(__file__).resolve().parents[1]


def run_fixture(tmp_path, mode, entry='pca'):
    """Inject only isolated storage/boot capabilities; execute production owners."""
    harness = tmp_path / 'harness with spaces ü'
    harness.mkdir()
    boot_file = tmp_path / 'boot-id'
    boot_file.write_text('11111111-1111-1111-1111-111111111111', encoding='ascii')
    (harness / 'sitecustomize.py').write_text(
        textwrap.dedent(f'''\
            import pathlib
            import utils.boot_registry as registry
            import utils.boot_recovery as recovery
            import utils.boot_context as context
            root = pathlib.Path({str(tmp_path)!r})
            def isolated_storage(path):
                if not pathlib.Path(path).resolve().is_relative_to(root):
                    raise RuntimeError('unexpected non-isolated storage access')
            def fixture_boot():
                return pathlib.Path({str(boot_file)!r}).read_text(encoding='ascii')
            registry.require_local_storage = isolated_storage
            recovery.require_local_storage = isolated_storage
            registry.host_identity = recovery.host_identity = lambda: 'integration-fixture-host'
            registry.boot_identity = recovery.boot_identity = fixture_boot
            context.validate_context = lambda *_: None
            '''),
        encoding='utf-8',
    )
    experiment = harness / 'experiment.py'
    experiment.write_text(
        textwrap.dedent(f'''\
            import os, pathlib, time
            mode = {mode!r}
            def publish_pid(name):
                target = pathlib.Path({str(tmp_path)!r}) / name
                staged = target.with_suffix('.tmp')
                staged.write_text(str(os.getpid()))
                staged.replace(target)
            if mode in {{'kill_supervisor', 'late_handshake'}}:
                if os.environ.get('DDOS_DETECTOR_OOM_SUPERVISED') != '1':
                    publish_pid('supervisor.pid')
                elif mode == 'late_handshake':
                    publish_pid('scientific.pid')
                    deadline = time.monotonic() + 10
                    while not pathlib.Path({str(tmp_path / 'handshake-gate')!r}).exists():
                        assert time.monotonic() < deadline
                        time.sleep(.01)
            if {entry!r} == 'stacking':
                from utils.boot_recovery import maybe_stacking_boot_launch
                maybe_stacking_boot_launch(__file__)
            else:
                from utils.oom_supervisor import maybe_supervise
                maybe_supervise(__file__, 'pca')
            import json, os, pathlib, sys
            from utils.boot_recovery import RUN_ENV, STATE_ENV, LOCK_ENV, REPLAY_ENV, child_descriptors
            from utils.oom_supervisor import EXECUTION_ID_ENV, run_with_oom_status
            mode = {mode!r}
            descriptor, = child_descriptors()
            actual = os.fstat(descriptor)
            lock = pathlib.Path(os.environ[STATE_ENV]) / ('run-' + os.environ[RUN_ENV] + '.lock')
            expected = lock.stat()
            assert (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino)
            assert descriptor == int(os.environ[LOCK_ENV])
            assert os.environ[EXECUTION_ID_ENV] == 'INTEGRATION-A7'
            assert os.environ[EXECUTION_ID_ENV] != os.environ[RUN_ENV]
            rows = pathlib.Path({str(tmp_path / 'attempts.jsonl')!r})
            count = len(rows.read_text().splitlines()) if rows.exists() else 0
            attempt = int(os.environ['DDOS_DETECTOR_AUTO_RESTART_ATTEMPT'])
            replay = os.environ.get(REPLAY_ENV) == '1'
            with rows.open('a') as stream:
                stream.write(json.dumps({{'native_attempt': attempt, 'replay': replay,
                                         'run_id': os.environ[RUN_ENV],
                                         'execution_id': os.environ[EXECUTION_ID_ENV], 'argv': sys.argv}}) + '\\n')
            if mode == 'kill_supervisor':
                for index in range(300):
                    with pathlib.Path({str(tmp_path / 'heartbeat')!r}).open('a') as stream:
                        stream.write('x')
                    if index == 0:
                        publish_pid('scientific.pid')
                    time.sleep(.05)
            if mode == 'oom_then_boot' and count == 0:
                run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError('bounded fixture OOM')))
            if mode == 'oom_then_boot' and count == 1:
                sys.exit(143)
            if mode == 'boot_then_oom' and count == 0:
                sys.exit(143)
            if mode == 'boot_then_oom' and count == 1:
                run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError('bounded fixture OOM')))
            if mode == 'worker_then_boot' and count == 0:
                from utils.oom_restart import capture_execution_context, schedule_detached_restart
                command = capture_execution_context(__file__)
                schedule_detached_restart(command['argv'] + ['--skip-combinations', 'full&knn&default&0'],
                                          command['cwd'], 1, 0)
                raise RuntimeError('native worker OOM handoff')
            if mode == 'worker_then_boot' and count == 1:
                sys.exit(143)
            if mode == 'standalone':
                raise MemoryError('standalone recovery must not enable OOM retries')
            '''),
        encoding='utf-8',
    )
    config = tmp_path / 'config.yaml'
    config.write_text(
        f'execution:\n  oom_recovery:\n    enabled: {str(mode != "standalone").lower()}\n'
        '    restart_delay_seconds: 0\n    max_restart_attempts: 1\n'
        f'stacking:\n  auto_restart_on_oom: {str(mode != "standalone").lower()}\n',
        encoding='utf-8',
    )
    controller = harness / 'controller.py'
    controller.write_text(
        textwrap.dedent(f'''\
            import json, os, pathlib
            from utils.boot_registry import Registry, scope_identity
            from utils.boot_policy import BootPolicy
            from utils.oom_policy import RestartPolicy
            from utils.boot_recovery import enroll, prepare_replay, run_record
            root = pathlib.Path({str(tmp_path)!r})
            repo = pathlib.Path({str(REPO)!r})
            host = 'integration-fixture-host'
            registry = Registry(root / 'state' / scope_identity(repo, host), repo, host)
            environment = {{key: os.environ[key] for key in
                           ('HOME', 'PATH', 'PYTHONPATH', 'PYTHONDONTWRITEBYTECODE') if key in os.environ}}
            environment['DDOS_DETECTOR_RECOVERY_NOTICE_CONTEXT'] = json.dumps(
                {{'execution_id': 'INTEGRATION-A7', 'telegram_enabled': False}})
            context = {{'argv': [{sys.executable!r}, {str(experiment)!r}, '--config', {str(config)!r}],
                       'cwd': str(root), 'environment': environment,
                       'output_claims': [str(root / 'output')], 'unsafe_reason': None}}
            mode = {mode!r}
            record = enroll(registry, context, RestartPolicy(enabled=mode != 'standalone',
                            max_restart_attempts=1, restart_delay_seconds=0),
                            BootPolicy(policy='enabled'), boot={boot_file.read_text()!r},
                            ensure=lambda _: {{'operational': True, 'backend': 'isolated-fixture'}})
            run_id = record['run_id']
            extra_proof = {{}}
            if mode in {{'sigint_spawn', 'sigterm_spawn'}}:
                import signal
                from utils import boot_recovery as recovery
                original_popen = recovery.subprocess.Popen
                def interrupting_popen(*args, **kwargs):
                    recovery.subprocess.Popen = original_popen
                    os.kill(os.getpid(), signal.SIGINT if mode == 'sigint_spawn' else signal.SIGTERM)
                    return original_popen(*args, **kwargs)
                recovery.subprocess.Popen = interrupting_popen
            if mode in {{'kill_supervisor', 'late_handshake'}}:
                import signal, threading, time
                from utils.boot_recovery import process_identity
                statuses = []
                thread = threading.Thread(target=lambda: statuses.append(run_record(registry, run_id, replay=False)))
                thread.start()
                scientific = None
                start = None
                try:
                    deadline = time.monotonic() + 10
                    while not (root / 'scientific.pid').exists():
                        assert time.monotonic() < deadline
                        time.sleep(.01)
                    scientific = int((root / 'scientific.pid').read_text())
                    supervisor = int((root / 'supervisor.pid').read_text())
                    start = process_identity(scientific)
                    assert start is not None and os.getpgid(scientific) == scientific
                    assert process_identity(supervisor) is not None and os.getpgid(supervisor) == supervisor
                    os.kill(supervisor, signal.SIGKILL)
                    thread.join(timeout=10)
                    assert not thread.is_alive()
                    assert registry.read(run_id)['accept_children'] is False
                    if mode == 'late_handshake':
                        (root / 'handshake-gate').touch()
                        deadline = time.monotonic() + 5
                        while registry.claim_held(run_id) and time.monotonic() < deadline:
                            time.sleep(.01)
                        assert not registry.claim_held(run_id)
                        assert not (root / 'attempts.jsonl').exists()
                        extra_proof['late_handshake_refused'] = True
                    else:
                        before = (root / 'heartbeat').stat().st_size
                        time.sleep(.3)
                        after = (root / 'heartbeat').stat().st_size
                        extra_proof['heartbeat_growth_after_owner_exit'] = after - before
                        assert after == before
                        assert not registry.claim_held(run_id)
                    status = statuses[0]
                finally:
                    if scientific is not None and process_identity(scientific) == start:
                        try:
                            if os.getpgid(scientific) == scientific:
                                os.killpg(scientific, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    thread.join(timeout=5)
                    assert not thread.is_alive()
            else:
                status = run_record(registry, run_id, replay=False)
            if mode in {{'oom_then_boot', 'boot_then_oom', 'worker_then_boot'}}:
                assert status == 143
                assert registry.read(run_id)['state'] == 'interrupted'
                boot = '22222222-2222-2222-2222-222222222222'
                pathlib.Path({str(boot_file)!r}).write_text(boot, encoding='ascii')
                assert prepare_replay(registry, run_id, boot, validate=lambda *_: None)
                assert run_record(registry, run_id, replay=True) == 0
            final = registry.read(run_id)
            attempts_path = root / 'attempts.jsonl'
            rows = []
            if attempts_path.exists():
                rows = [json.loads(line) for line in attempts_path.read_text().splitlines()]
            assert len(registry.records()) == 1
            assert not rows or {{row['run_id'] for row in rows}} == {{run_id}}
            assert not rows or {{row['execution_id'] for row in rows}} == {{'INTEGRATION-A7'}}
            if mode not in {{'sigint_spawn', 'sigterm_spawn'}}:
                assert final['started'] is True
            (root / 'proof.json').write_text(json.dumps({{'state': final['state'],
                'oom_attempts': final['oom_attempt'], 'boot_attempts': final['attempts'],
                'status': status, 'rows': rows, 'oom_enabled': final['oom_policy']['enabled'],
                **extra_proof}}))
            '''),
        encoding='utf-8',
    )
    env = os.environ.copy()
    for key in tuple(env):
        if key.startswith('DDOS_DETECTOR_BOOT_') or key.startswith('DDOS_DETECTOR_OOM_'):
            env.pop(key)
    env.pop('DDOS_DETECTOR_AUTO_RESTART_ATTEMPT', None)
    env['PYTHONPATH'] = os.pathsep.join([str(harness), str(REPO)])
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    result = subprocess.run(
        [sys.executable, '-W', 'error', str(controller)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    persistent_logs = ''.join(path.read_text() for path in (tmp_path / 'state').rglob('*.log'))
    return json.loads((tmp_path / 'proof.json').read_text()), result.stderr + persistent_logs


@pytest.mark.parametrize('mode', ['oom_then_boot', 'boot_then_oom'])
def test_nested_oom_and_boot_keep_one_owner_and_independent_budgets(tmp_path, mode):
    proof, stderr = run_fixture(tmp_path, mode)
    assert proof['state'] == 'completed'
    assert proof['oom_attempts'] == 1 and proof['boot_attempts'] == 1
    assert proof['oom_enabled'] is True
    assert [row['native_attempt'] for row in proof['rows']] == [0, 1, 1]
    expected = [False, False, True] if mode == 'oom_then_boot' else [False, True, True]
    assert [row['replay'] for row in proof['rows']] == expected
    assert stderr.count('"event": "confirmed_oom"') == 1


def test_standalone_boot_does_not_enable_oom_restart(tmp_path):
    proof, stderr = run_fixture(tmp_path, 'standalone')
    assert proof['state'] == 'failed' and proof['status'] == 1
    assert proof['oom_enabled'] is False
    assert proof['oom_attempts'] == proof['boot_attempts'] == 0
    assert len(proof['rows']) == 1
    assert 'MemoryError: standalone recovery must not enable OOM retries' in stderr
    assert '"event": "restart_scheduled"' not in stderr


@pytest.mark.parametrize('mode', ['oom_then_boot', 'boot_then_oom', 'worker_then_boot'])
def test_stacking_nested_owners_preserve_skip_and_separate_boot_budget(tmp_path, mode):
    proof, stderr = run_fixture(tmp_path, mode, entry='stacking')
    assert proof['state'] == 'completed'
    assert proof['oom_attempts'] == proof['boot_attempts'] == 1
    assert [row['native_attempt'] for row in proof['rows']] == ([0, 0, 1] if mode == 'boot_then_oom' else [0, 1, 1])
    assert len({row['run_id'] for row in proof['rows']}) == 1
    if mode == 'worker_then_boot':
        assert all(row['argv'][-2:] == ['--skip-combinations', 'full&knn&default&0'] for row in proof['rows'][1:])
        assert '"event": "confirmed_oom"' not in stderr
    else:
        assert stderr.count('"event": "confirmed_oom"') == 1


@pytest.mark.parametrize(
    'mode,state,status', [('sigint_spawn', 'cancelled', 130), ('sigterm_spawn', 'interrupted', 143)]
)
def test_signals_during_spawn_do_not_deadlock_owned_registry(tmp_path, mode, state, status):
    proof, _stderr = run_fixture(tmp_path, mode)
    assert proof['state'] == state and proof['status'] == status
    assert proof['oom_attempts'] == proof['boot_attempts'] == 0


def test_killed_oom_supervisor_cannot_leave_scientific_writer_alive(tmp_path):
    proof, _stderr = run_fixture(tmp_path, 'kill_supervisor')
    assert proof['state'] == 'failed' and proof['status'] == 137
    assert proof['heartbeat_growth_after_owner_exit'] == 0
    assert len(proof['rows']) == 1


def test_child_cannot_begin_work_after_owner_closes_handshake(tmp_path):
    proof, stderr = run_fixture(tmp_path, 'late_handshake')
    assert proof['state'] == 'failed' and proof['status'] == 137
    assert proof['late_handshake_refused'] is True and proof['rows'] == []
    assert 'inherited recovery is terminal' in stderr
