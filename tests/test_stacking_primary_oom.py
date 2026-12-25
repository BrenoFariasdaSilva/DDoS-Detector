"""Exercise Stacking's early primary-process owner with bounded child failures."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.name == 'nt', reason='POSIX primary-process supervision')


def _fixture(tmp_path, mode, maximum=2, config_suffix='.yaml', enabled=None):
    """Keep only immutable-context discovery and boot provisioning outside the fixture."""
    launch = tmp_path / 'entry with spaces ü'
    launch.mkdir()
    script = launch / 'stacking_fixture.py'
    config_text = (
        'telegram:\n  enabled: false\nstacking:\n  oom_recovery:\n'
        f'    max_restart_attempts: {maximum}\n    restart_delay_seconds: 0\n'
    )
    if enabled is not None:
        config_text += f'  auto_restart_on_oom: {str(enabled).lower()}\n'
    if config_suffix == '.json':
        import yaml

        config_text = json.dumps(yaml.safe_load(config_text))
    (launch / ('config' + config_suffix)).write_text(config_text)
    script.write_text(textwrap.dedent(f'''\
            import json
            import os
            from pathlib import Path
            import sys
            import time
            from types import ModuleType
            from utils import boot_context, boot_recovery, oom_supervisor
            from utils.oom_restart import capture_execution_context, schedule_detached_restart
            root = Path({str(tmp_path)!r})
            mode = {mode!r}
            def boot_policy(*args):
                policy = args[5]
                (root / 'boot-policy.json').write_text(json.dumps(
                    {{'enabled': policy.enabled, 'maximum': policy.max_restart_attempts}}))
            boot_recovery.maybe_boot_launch = boot_policy
            boot_context.capture_context = lambda *_args: {{'fixture_context': True}}
            def validate(context, repo):
                assert context == {{'fixture_context': True}}
                with (root / 'validated').open('a') as stream:
                    stream.write('validated\\n')
                if mode == 'unsafe':
                    raise ValueError('immutable scientific context changed')
            boot_context.validate_context = validate
            real_sleep = time.sleep
            def observed_sleep(delay):
                if delay == 30:
                    (root / 'backoff').write_text('ready')
                real_sleep(delay)
            oom_supervisor.time.sleep = observed_sleep
            boot_recovery.maybe_stacking_boot_launch(__file__)
            assert not any(name in sys.modules for name in ('numpy', 'pandas', 'torch'))
            attempt = int(os.environ.get('DDOS_DETECTOR_AUTO_RESTART_ATTEMPT', '0'))
            if mode == 'typed':
                import subprocess
                title = subprocess.check_output(
                    ['ps', '-ww', '-o', 'command=', '-p', str(os.getppid())], text=True
                ).strip()
                (root / f'supervisor-{{attempt}}').write_text(title)
            with (root / 'attempts.jsonl').open('a') as stream:
                stream.write(json.dumps({{'attempt': attempt, 'argv': sys.argv,
                    'pid': os.getpid(), 'owner': os.getppid(),
                    'execution_id': os.environ.get('DDOS_DETECTOR_OOM_EXECUTION_ID')}}) + '\\n')
            if mode in {{'typed', 'unsafe', 'ordinary-marker'}} and attempt == 0:
                raise MemoryError('controlled startup allocation failure')
            if mode == 'ordinary-marker':
                raise RuntimeError('ordinary second-attempt failure')
            if mode == 'partial':
                from utils.stacking.run_outcome import PartialExit
                raise PartialExit()
            if mode == 'bare-status':
                raise SystemExit(86)
            if mode == 'foreign-worker-marker':
                import subprocess
                result = subprocess.run([sys.executable, '-c',
                    'from utils.oom_supervisor import exit_if_memory_exhaustion; '
                    'exit_if_memory_exhaustion(MemoryError("worker allocation"))'])
                assert result.returncode == 86
                raise RuntimeError('worker marker cannot authorize a coordinator retry')
            if mode in {{'torch', 'torch-cpu'}} and attempt == 0:
                torch = ModuleType('torch')
                class OutOfMemoryError(RuntimeError):
                    pass
                torch.cuda = ModuleType('torch.cuda')
                if mode == 'torch':
                    torch.cuda.OutOfMemoryError = OutOfMemoryError
                else:
                    torch.OutOfMemoryError = OutOfMemoryError
                sys.modules['torch'] = torch
                raise OutOfMemoryError('controlled typed CUDA allocation failure')
            if mode in {{'mixed', 'cancel', 'clean-handoff', 'cancel-exit'}} and attempt == 0:
                def forbidden_detached_launch(*args, **kwargs):
                    raise AssertionError('native recovery spawned a detached process')
                import utils.oom_restart as restart
                restart.subprocess.Popen = forbidden_detached_launch
                argv = capture_execution_context(__file__)['argv']
                argv += ['--skip-combinations', 'full&knn&default&0']
                result = schedule_detached_restart(argv, os.getcwd(), attempt + 1, 30 if mode == 'cancel' else 0)
                assert result == {{'scheduled': True, 'pid': os.getppid(), 'attempt': 1}}
                if mode in {{'clean-handoff', 'cancel-exit'}}:
                    raise SystemExit(0 if mode == 'clean-handoff' else 130)
                raise RuntimeError('native worker handoff exits through coordinator failure')
            if mode == 'mixed' and attempt == 1:
                raise MemoryError('controlled coordinator failure after worker handoff')
            if mode in {{'wrong-pid', 'stale-attempt', 'malformed', 'non-mapping'}}:
                target = Path(os.environ[oom_supervisor.HANDOFF_ENV])
                payload = {{'argv': capture_execution_context(__file__)['argv'] +
                    ['--skip-combinations', 'full&knn&default&0'], 'cwd': os.getcwd(),
                    'attempt': 1, 'delay': 0, 'pid': os.getpid()}}
                if mode == 'wrong-pid':
                    payload['pid'] = os.getppid()
                if mode == 'stale-attempt':
                    payload['attempt'] = 0
                target.write_text('{{' if mode == 'malformed' else json.dumps([] if mode == 'non-mapping' else payload))
                raise RuntimeError('invalid native handoff')
            '''))
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith('DDOS_DETECTOR_') and not any(word in key.upper() for word in ('TELEGRAM', 'CHAT_ID'))
    }
    environment['PYTHONPATH'] = str(ROOT)
    environment['PYTHONWARNINGS'] = 'error'
    return script, environment


def _run(tmp_path, mode, maximum=2, module=False, config_suffix='.yaml', enabled=None, extra_args=()):
    script, environment = _fixture(tmp_path, mode, maximum, config_suffix, enabled)
    invocation = ['-m', script.stem] if module else [str(script)]
    if config_suffix != '.yaml':
        invocation += ['--config', str(script.parent / ('config' + config_suffix))]
    if module:
        environment['PYTHONPATH'] = str(script.parent) + os.pathsep + environment['PYTHONPATH']
    completed = subprocess.run(
        [sys.executable, *invocation, *extra_args, '--process-name', 'literal $(value); ü'],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        timeout=20,
    )
    rows = [json.loads(line) for line in (tmp_path / 'attempts.jsonl').read_text().splitlines()]
    events = [
        json.loads(line.removeprefix('[OOM RECOVERY] '))
        for line in completed.stderr.splitlines()
        if line.startswith('[OOM RECOVERY] {')
    ]
    return completed, rows, events


@pytest.mark.parametrize('module', [False, True])
@pytest.mark.parametrize('mode', ['typed', 'torch', 'torch-cpu'])
def test_early_hook_retries_typed_allocation_before_scientific_imports(tmp_path, mode, module):
    completed, rows, events = _run(tmp_path, mode, module=module)
    assert completed.returncode == 0, completed.stderr
    assert [row['attempt'] for row in rows] == [0, 1]
    assert len({row['owner'] for row in rows}) == 1
    assert len({row['execution_id'] for row in rows}) == 1
    assert rows[0]['execution_id']
    assert rows[0]['argv'] == rows[1]['argv']
    if mode == 'typed':
        for attempt in (0, 1):
            assert (tmp_path / f'supervisor-{attempt}').read_text() == 'literal $(value); ü [OOM Supervisor]'
    confirmed = [event for event in events if event['event'] == 'confirmed_oom']
    assert len(confirmed) == 1
    assert confirmed[0]['evidence'] == 'typed_allocation_failure'
    assert events[-1]['event'] == 'recovered'
    assert (tmp_path / 'validated').read_text() == 'validated\n'


@pytest.mark.parametrize('maximum, expected_status, expected_attempts', [(2, 0, [0, 1, 2]), (1, 1, [0, 1])])
def test_worker_handoff_and_coordinator_failure_share_one_budget(tmp_path, maximum, expected_status, expected_attempts):
    completed, rows, events = _run(tmp_path, 'mixed', maximum)
    assert completed.returncode == expected_status, completed.stderr
    assert [row['attempt'] for row in rows] == expected_attempts
    assert len({row['owner'] for row in rows}) == 1
    assert len({row['execution_id'] for row in rows}) == 1
    for row in rows[1:]:
        assert row['argv'] == rows[0]['argv'] + ['--skip-combinations', 'full&knn&default&0']
    assert len([event for event in events if event['event'] == 'confirmed_oom']) == 1
    assert events[-1]['event'] == ('recovered' if expected_status == 0 else 'retry_exhausted')


@pytest.mark.parametrize('mode', ['wrong-pid', 'stale-attempt', 'malformed', 'non-mapping'])
def test_invalid_native_handoff_blocks_without_launching_again(tmp_path, mode):
    completed, rows, events = _run(tmp_path, mode)
    assert completed.returncode == 78, completed.stderr
    assert len(rows) == 1
    assert events[-1]['event'] == 'launch_refused'
    assert not any(event['event'] in {'completed', 'recovered'} for event in events)


def test_unsafe_replay_preserves_initial_launch_then_blocks(tmp_path):
    completed, rows, events = _run(tmp_path, 'unsafe')
    assert completed.returncode == 78, completed.stderr
    assert [row['attempt'] for row in rows] == [0]
    assert 'immutable scientific context changed' in completed.stderr
    assert events[-1]['event'] == 'launch_refused'


def test_previous_typed_marker_cannot_qualify_ordinary_failure(tmp_path):
    completed, rows, events = _run(tmp_path, 'ordinary-marker')
    assert completed.returncode == 1, completed.stderr
    assert [row['attempt'] for row in rows] == [0, 1]
    assert events[-1]['event'] == 'unrecoverable_failure'
    assert len([event for event in events if event['event'] == 'confirmed_oom']) == 1


def test_cancellation_during_native_handoff_backoff_never_relaunches(tmp_path):
    script, environment = _fixture(tmp_path, 'cancel')
    child = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / 'backoff').exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (tmp_path / 'backoff').exists()
        child.send_signal(signal.SIGINT)
        stdout, stderr = child.communicate(timeout=5)
        assert child.returncode == 130, stdout + stderr
        assert len((tmp_path / 'attempts.jsonl').read_text().splitlines()) == 1
        assert '"event": "cancelled"' in stderr
        assert '"event": "recovered"' not in stderr
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=5)


@pytest.mark.parametrize('mode, status, count', [('clean-handoff', 0, 2), ('cancel-exit', 130, 1)])
def test_handoff_exit_is_neither_early_completion_nor_permission_to_ignore_cancellation(tmp_path, mode, status, count):
    completed, rows, events = _run(tmp_path, mode)
    assert completed.returncode == status, completed.stderr
    assert len(rows) == count
    assert not any(event['event'] == 'completed' for event in events)
    if status == 0:
        assert rows[1]['argv'] == rows[0]['argv'] + ['--skip-combinations', 'full&knn&default&0']
        assert events[-1]['event'] == 'recovered'
    else:
        assert not any(event['event'] == 'recovered' for event in events)


@pytest.mark.parametrize('mode, status', [('bare-status', 86), ('foreign-worker-marker', 1)])
def test_only_the_coordinator_can_publish_its_typed_allocation_marker(tmp_path, mode, status):
    completed, rows, events = _run(tmp_path, mode)
    assert completed.returncode == status, completed.stderr
    assert len(rows) == 1
    assert not any(event['event'] in {'confirmed_oom', 'restart_scheduled', 'recovered'} for event in events)


@pytest.mark.parametrize('suffix', ['.settings', '.json'])
def test_custom_config_suffix_preserves_enabled_retry_policy(tmp_path, suffix):
    completed, rows, _events = _run(tmp_path, 'typed', maximum=1, config_suffix=suffix)
    assert completed.returncode == 0, completed.stderr
    assert [row['attempt'] for row in rows] == [0, 1]
    assert json.loads((tmp_path / 'boot-policy.json').read_text()) == {'enabled': True, 'maximum': 1}


@pytest.mark.parametrize('suffix', ['.settings', '.json'])
def test_custom_config_suffix_preserves_disabled_oom_and_boot_policy(tmp_path, suffix):
    completed, rows, events = _run(tmp_path, 'typed', maximum=1, config_suffix=suffix, enabled=False)
    assert completed.returncode == 1, completed.stderr
    assert [row['attempt'] for row in rows] == [0]
    assert events == []
    assert json.loads((tmp_path / 'boot-policy.json').read_text()) == {'enabled': False, 'maximum': 1}


@pytest.mark.parametrize('suffix', ['.settings', '.json'])
def test_custom_config_suffix_retains_cli_precedence_and_configured_budget(tmp_path, suffix):
    completed, rows, events = _run(
        tmp_path, 'typed', maximum=1, config_suffix=suffix, enabled=True, extra_args=('--no-auto-restart-on-oom',)
    )
    assert completed.returncode == 1, completed.stderr
    assert [row['attempt'] for row in rows] == [0]
    assert events == []
    assert json.loads((tmp_path / 'boot-policy.json').read_text()) == {'enabled': False, 'maximum': 1}


def _run_symlink_config(tmp_path, enabled, explicit=False):
    """Give native symlink defaults and the resolved target conflicting policies."""
    script, environment = _fixture(tmp_path, 'typed', maximum=1, enabled=False if explicit else not enabled)
    directory = tmp_path / 'symlink entry'
    directory.mkdir()
    entry = directory / script.name
    entry.symlink_to(script)

    def write_config(path, value):
        path.write_text(
            json.dumps(
                {
                    'telegram': {'enabled': False},
                    'stacking': {
                        'auto_restart_on_oom': value,
                        'oom_recovery': {'max_restart_attempts': 1, 'restart_delay_seconds': 0},
                    },
                }
            )
        )

    write_config(directory / 'config.yaml', enabled)
    argv = [sys.executable, str(entry)]
    if explicit:
        config = tmp_path / 'explicit.settings'
        write_config(config, True)
        argv += ['--config', str(config)]
    completed = subprocess.run(argv, cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=20)
    rows = [json.loads(line) for line in (tmp_path / 'attempts.jsonl').read_text().splitlines()]
    policy = json.loads((tmp_path / 'boot-policy.json').read_text())
    return completed, rows, policy


@pytest.mark.parametrize('enabled', [False, True])
def test_symlink_entry_preserves_native_adjacent_default_config(tmp_path, enabled):
    completed, rows, policy = _run_symlink_config(tmp_path, enabled)
    assert policy == {'enabled': enabled, 'maximum': 1}
    assert completed.returncode == (0 if enabled else 1), completed.stderr
    assert [row['attempt'] for row in rows] == ([0, 1] if enabled else [0])


def test_explicit_config_overrides_symlink_and_target_defaults(tmp_path):
    completed, rows, policy = _run_symlink_config(tmp_path, False, explicit=True)
    assert policy == {'enabled': True, 'maximum': 1}
    assert completed.returncode == 0, completed.stderr
    assert [row['attempt'] for row in rows] == [0, 1]


def test_run_selection_replayed_verbatim_after_coordinator_oom(tmp_path):
    arguments = ("--experiment-runs", "5", "--experiment-run-workers", "2=1,6=1")
    completed, rows, events = _run(tmp_path, "typed", extra_args=arguments)
    assert completed.returncode == 0, completed.stderr
    assert [row["attempt"] for row in rows] == [0, 1]
    assert rows[0]["argv"] == rows[1]["argv"]
    assert rows[1]["argv"][1:5] == list(arguments)
    assert "--skip-combinations" not in rows[1]["argv"]
    assert events[-1]["event"] == "recovered"


def test_partial_admission_does_not_relaunch_or_report_a_recovery(tmp_path):
    completed, rows, events = _run(tmp_path, 'partial')
    assert completed.returncode == 3
    assert len(rows) == 1
    assert events[-1]["event"] == "partial" and events[-1]["exit_status"] == 3
    assert not any(
        event["event"] in {"completed", "recovered", "confirmed_oom", "restart_scheduled"} for event in events
    )
