"""Exercise the lightweight supervisor with isolated child processes."""

import json
import ast
import hashlib
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import time

import pytest

from utils.oom_policy import RestartPolicy
from utils import oom_supervisor
from utils.oom_supervisor import (
    exit_if_memory_exhaustion,
    is_memory_exhaustion,
    maybe_supervise,
    run_with_oom_status,
    supervise,
)

pytestmark = pytest.mark.skipif(os.name == 'nt', reason='POSIX process-group supervision only')


@pytest.fixture(autouse=True)
def isolate_notification_environment(monkeypatch):
    for key in (
        'DDOS_DETECTOR_RECOVERY_NOTICE_CONTEXT',
        'DDOS_DETECTOR_RECOVERY_START_REASON',
        'DDOS_DETECTOR_OOM_EXECUTION_ID',
        'TELEGRAM_API_KEY',
        'CHAT_ID',
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize('key', ['DDOS_DETECTOR_OOM_EXECUTION_ID', 'DDOS_DETECTOR_BOOT_RUN_ID'])
def test_execution_identity_preserves_original_inherited_value(monkeypatch, key):
    from utils.execution_identity import assign_execution_id, ensure_execution_id

    monkeypatch.delenv('DDOS_DETECTOR_BOOT_RUN_ID', raising=False)
    monkeypatch.setenv(key, 'original-a7')
    config = {'runtime': {'execution_id': 'new-copy'}}
    assert ensure_execution_id(config) == 'original-a7'
    assert assign_execution_id(config) == 'original-a7'
    assert config['runtime']['execution_id'] == 'original-a7'
    assert assign_execution_id(config, 'explicit') == 'EXPLICIT'
    assert ensure_execution_id(config) == 'EXPLICIT'


def test_scientific_child_acknowledges_after_boot_ownership_check(monkeypatch):
    from utils import boot_recovery, oom_notifications

    calls = []
    monkeypatch.setenv(oom_supervisor.SUPERVISED_ENV, '1')
    monkeypatch.setattr(sys, 'argv', ['pca.py'])
    monkeypatch.setattr(boot_recovery, 'child_handshake', lambda: calls.append('ownership'))
    monkeypatch.setattr(oom_notifications, 'notify_entry_started', lambda: calls.append('entry'))
    maybe_supervise('pca.py', 'pca')
    assert calls == ['ownership', 'entry']


def test_disabled_oom_launch_notifies_after_boot_policy(tmp_path, monkeypatch):
    from utils import boot_recovery, oom_notifications

    script = tmp_path / 'pca.py'
    script.touch()
    config = tmp_path / 'config.yaml'
    config.write_text('execution:\n  oom_recovery:\n    enabled: false\n')
    calls = []
    monkeypatch.setattr(sys, 'argv', [str(script), '--config', str(config)])
    monkeypatch.setattr(boot_recovery, 'child_handshake', lambda: None)
    monkeypatch.setattr(boot_recovery, 'maybe_boot_launch', lambda *_: calls.append('boot-policy'))
    monkeypatch.setattr(
        oom_notifications, 'prepare_launch_notifications', lambda *_args, **_kwargs: calls.append('context')
    )
    monkeypatch.setattr(oom_notifications, 'notify_entry_started', lambda: calls.append('entry'))
    maybe_supervise(str(script), 'pca')
    assert calls == ['context', 'boot-policy', 'entry']


def test_supervisor_does_not_notify_process_launch_from_popen(tmp_path, monkeypatch):
    from utils import oom_notifications

    original = {'execution_id': 'original-A7', 'attempt': 4, 'boot_attempt': 4, 'max_attempts': 7}
    monkeypatch.setenv(oom_supervisor.EXECUTION_ID_ENV, 'original-A7')
    monkeypatch.setenv(oom_notifications.CONTEXT_ENV, json.dumps(original))
    monkeypatch.setenv(oom_notifications.START_REASON_ENV, 'boot')
    callbacks: list[dict[str, object]] = []
    assert (
        supervise(
            [sys.executable, '-c', 'pass'], str(tmp_path), RestartPolicy(), notification_callback=callbacks.append
        )
        == 0
    )
    assert [event['event'] for event in callbacks] == ['completed']
    assert callbacks[0]['execution_id'] == 'original-A7'
    assert json.loads(os.environ[oom_notifications.CONTEXT_ENV]) == original
    assert os.environ[oom_notifications.START_REASON_ENV] == 'boot'


@pytest.mark.parametrize('fail_reused_attempt', [False, True])
def test_progress_notification_proof_matches_the_successful_attempt(tmp_path, monkeypatch, fail_reused_attempt):
    from utils import oom_notifications

    monkeypatch.setenv(oom_supervisor.EXECUTION_ID_ENV, 'ORIGINAL-A7')
    monkeypatch.setenv(
        oom_notifications.CONTEXT_ENV,
        json.dumps({'execution_id': 'ORIGINAL-A7', 'telegram_enabled': True, 'script': 'pca'}),
    )
    paths = tmp_path / 'paths.jsonl'
    validated = tmp_path / 'validated.txt'
    script = tmp_path / 'progress_worker.py'
    script.write_text(
        'import json, os, sys\n'
        f'sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n'
        'from pathlib import Path\n'
        'from utils.oom_notifications import PROGRESS_ENV, notify_native_progress\n'
        'from utils.oom_supervisor import run_with_oom_status\n'
        'attempt = int(os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"])\n'
        f'with Path({str(paths)!r}).open("a") as stream: stream.write(json.dumps(os.environ[PROGRESS_ENV])+"\\n")\n'
        'if attempt == 1:\n'
        '    notify_native_progress("verified-checkpoint.json", "validated fixture unit")\n'
        f'    Path({str(validated)!r}).write_text(str(Path(os.environ[PROGRESS_ENV]).is_file()))\n'
        f'if attempt < {2 if fail_reused_attempt else 1}: '
        'run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError()))\n'
    )
    callbacks: list[dict[str, object]] = []
    policy = RestartPolicy(max_restart_attempts=2, restart_delay_seconds=0)
    assert supervise([sys.executable, str(script)], str(tmp_path), policy, notification_callback=callbacks.append) == 0
    assert validated.read_text() == 'True'
    destinations = [json.loads(line) for line in paths.read_text().splitlines()]
    assert len(destinations) == len(set(destinations)) == (3 if fail_reused_attempt else 2)
    assert callbacks[-1]['event'] == 'recovered'
    if fail_reused_attempt:
        assert 'checkpoint' not in callbacks[-1] and 'progress' not in callbacks[-1]
    else:
        assert callbacks[-1]['checkpoint'] == 'verified-checkpoint.json'
        assert callbacks[-1]['progress'] == 'validated fixture unit'


@pytest.mark.parametrize('module', [False, True])
@pytest.mark.parametrize('flag', ['-h', '--help'])
def test_descriptor_help_exits_before_work_and_keeps_source_identity(tmp_path, module, flag):
    root = Path(__file__).resolve().parents[1]
    source = root / 'dataset_descriptor.py'
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    config = tmp_path / 'config.yaml'
    config.write_text('invalid: [ yaml\n')
    command = [sys.executable, '-W', 'error', *(['-m', 'dataset_descriptor'] if module else [str(source)]), flag]
    result = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        env={
            **os.environ,
            'PYTHONPATH': str(root),
            'PYTHONDONTWRITEBYTECODE': '1',
            'XDG_STATE_HOME': str(tmp_path / 'state'),
        },
    )
    assert result.returncode == 0, result.stderr
    assert '--boot-recovery' in result.stdout and '--auto-restart-on-oom' in result.stdout
    tree = ast.parse((root / 'utils/descriptor_cli.py').read_bytes())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'parser')
    options = [
        ast.literal_eval(value)
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'
        for value in node.args
    ]
    assert options and all(option in result.stdout for option in options)
    assert 'Welcome' not in result.stdout and 'BOOT RECOVERY' not in result.stderr
    assert list(tmp_path.iterdir()) == [config]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


@pytest.mark.parametrize('module', [False, True])
@pytest.mark.parametrize('flag', ['--version', '-V', '--dry-run', '--dry_run'])
def test_descriptor_unsupported_inspection_never_falls_through_to_work(tmp_path, module, flag):
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        '-W',
        'error',
        *(['-m', 'dataset_descriptor'] if module else [str(root / 'dataset_descriptor.py')]),
        flag,
    ]
    result = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        env={
            **os.environ,
            'PYTHONPATH': str(root),
            'PYTHONDONTWRITEBYTECODE': '1',
            'XDG_STATE_HOME': str(tmp_path / 'state'),
        },
    )
    assert result.returncode == 2
    assert 'no workload was started' in result.stderr
    assert 'Welcome' not in result.stdout
    assert not list(tmp_path.iterdir())


def test_supervisor_retries_only_the_failed_child(tmp_path, capsys):
    script = tmp_path / 'worker script.py'
    script.write_text(
        'import os, pathlib, sys\n'
        f'sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n'
        'from utils.oom_supervisor import run_with_oom_status\n'
        'path = pathlib.Path(sys.argv[1])\n'
        'attempt = os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"]\n'
        'with path.open("a") as output: output.write(attempt + "\\n")\n'
        'if attempt == "0": run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError()))\n'
    )
    output = tmp_path / 'attempts.txt'
    policy = RestartPolicy(max_restart_attempts=2, restart_delay_seconds=0)
    assert supervise([sys.executable, str(script), str(output)], str(tmp_path), policy) == 0
    assert output.read_text() == '0\n1\n'
    events = [
        json.loads(line.removeprefix('[OOM RECOVERY] '))
        for line in capsys.readouterr().err.splitlines()
        if line.startswith('[OOM RECOVERY] {')
    ]
    assert [event['event'] for event in events] == [
        'started',
        'confirmed_oom',
        'restart_scheduled',
        'restart_started',
        'recovered',
    ]
    assert events[1]['evidence'] == 'typed_allocation_failure'
    assert events[1]['exit_status'] == 86
    assert events[2]['next_attempt'] == 1
    assert len({event['execution_id'] for event in events}) == 1


def test_notification_failure_does_not_block_recovery(tmp_path):
    script = tmp_path / 'worker.py'
    script.write_text(
        'import os, sys\n'
        f'sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n'
        'from utils.oom_supervisor import run_with_oom_status\n'
        'if os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] == "0": '
        'run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError()))\n'
    )

    def fail_notification(_event):
        raise RuntimeError('notification unavailable')

    assert (
        supervise(
            [sys.executable, str(script)],
            str(tmp_path),
            RestartPolicy(max_restart_attempts=1, restart_delay_seconds=0),
            notification_callback=fail_notification,
        )
        == 0
    )


def test_supervisor_stops_at_limit_without_repeating_unrelated_failures(tmp_path):
    script = tmp_path / 'worker.py'
    script.write_text(
        'import os, pathlib, sys\n'
        f'sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n'
        'from utils.oom_supervisor import run_with_oom_status\n'
        'path = pathlib.Path(sys.argv[1])\n'
        'with path.open("a") as output: output.write("run\\n")\n'
        'if sys.argv[2] == "oom": run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError()))\n'
        'sys.exit(int(sys.argv[2]))\n'
    )
    policy = RestartPolicy(max_restart_attempts=1, restart_delay_seconds=0)
    output = tmp_path / 'runs.txt'
    assert supervise([sys.executable, str(script), str(output), 'oom'], str(tmp_path), policy) == 86
    assert output.read_text() == 'run\nrun\n'
    output.unlink()
    assert supervise([sys.executable, str(script), str(output), '7'], str(tmp_path), policy) == 7
    assert output.read_text() == 'run\n'


@pytest.mark.parametrize('exit_status', [75, 78])
def test_ga_lock_refusal_does_not_retry_or_report_oom(tmp_path, exit_status):
    attempts = tmp_path / 'attempts.txt'
    script = tmp_path / 'ga_fixture.py'
    script.write_text(
        'from pathlib import Path\n'
        'import sys\n'
        'with Path(sys.argv[1]).open("a") as stream: stream.write("started\\n")\n'
        f'sys.exit({exit_status})\n'
    )
    events: list[dict[str, object]] = []
    status = supervise(
        [sys.executable, str(script), str(attempts)],
        str(tmp_path),
        RestartPolicy(max_restart_attempts=3, restart_delay_seconds=0),
        script_name='genetic_algorithm',
        notification_callback=events.append,
    )
    assert status == exit_status
    assert attempts.read_text() == 'started\n'
    assert [(event['event'], event['attempt']) for event in events] == [('launch_refused', 0)]


def test_supervisor_refuses_retry_after_config_drift(tmp_path):
    script = tmp_path / 'worker.py'
    script.write_text(
        'import os, pathlib, sys\n'
        f'sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n'
        'from utils.oom_supervisor import run_with_oom_status\n'
        'path = pathlib.Path(sys.argv[1])\n'
        'with path.open("a") as output: output.write("run\\n")\n'
        'run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError()))\n'
    )
    runs = tmp_path / 'runs.txt'
    checks = iter([True, False])
    assert (
        supervise(
            [sys.executable, str(script), str(runs)],
            str(tmp_path),
            RestartPolicy(max_restart_attempts=1, restart_delay_seconds=0),
            launch_allowed=lambda: next(checks),
        )
        == 78
    )
    assert runs.read_text() == 'run\n'


def test_sigkill_needs_fresh_cgroup_evidence(tmp_path):
    """Fresh counters alone are insufficient without a matching kernel victim."""
    script = tmp_path / 'worker.py'
    script.write_text(
        'import os, pathlib, signal, sys\n'
        'path = pathlib.Path(sys.argv[1])\n'
        'attempt = os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"]\n'
        'with path.open("a") as output: output.write(attempt + "\\n")\n'
        'if attempt == "0": os.kill(os.getpid(), signal.SIGKILL)\n'
    )
    output = tmp_path / 'runs.txt'
    policy = RestartPolicy(max_restart_attempts=1, restart_delay_seconds=0)
    with patch.object(oom_supervisor, 'confirm_primary_oom', return_value={'confirmed': False}):
        assert supervise([sys.executable, str(script), str(output)], str(tmp_path), policy) == 137
    assert output.read_text() == '0\n'


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux waitid reserves the victim PID during evidence capture')
def test_attributable_kernel_kill_is_classified_before_reaping(tmp_path, monkeypatch):
    script = tmp_path / 'victim.py'
    script.write_text(
        'import os, signal\n'
        'if os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] == "0":\n'
        '    os.kill(os.getpid(), signal.SIGKILL)\n'
    )
    victims = []

    def evidence(_baseline, pid, started):
        assert started <= time.monotonic()
        assert Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z'
        victims.append(pid)
        return {'confirmed': True, 'victim_pid': pid}

    monkeypatch.setattr(oom_supervisor, 'confirm_primary_oom', evidence)
    events: list[dict[str, object]] = []
    assert (
        supervise(
            [sys.executable, str(script)],
            str(tmp_path),
            RestartPolicy(restart_delay_seconds=0),
            notification_callback=events.append,
        )
        == 0
    )
    assert len(victims) == 1
    assert next(event for event in events if event['event'] == 'confirmed_oom')['evidence'] == 'kernel_oom_victim'


def test_cancellation_during_backoff_does_not_restart(tmp_path):
    script = tmp_path / 'worker.py'
    script.write_text('import sys; sys.exit(86)\n')
    # A bare status 86 has no typed-error marker, so no retry is scheduled.
    assert supervise([sys.executable, str(script)], str(tmp_path), RestartPolicy()) == 86

    script.write_text(
        'import sys\n'
        f'sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n'
        'from utils.oom_supervisor import run_with_oom_status\n'
        'run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError()))\n'
    )
    with (
        patch.object(oom_supervisor.time, 'sleep', side_effect=KeyboardInterrupt),
        patch.object(oom_supervisor, '_terminate_child_group', wraps=oom_supervisor._terminate_child_group) as cleanup,
    ):
        assert supervise([sys.executable, str(script)], str(tmp_path), RestartPolicy()) == 130
    cleanup.assert_called_once()


def test_memory_exhaustion_requires_typed_exception(tmp_path):
    torch_oom = type('OutOfMemoryError', (RuntimeError,), {'__module__': 'torch.cuda'})
    torch = ModuleType('torch')
    setattr(torch, 'cuda', SimpleNamespace(OutOfMemoryError=torch_oom))
    assert is_memory_exhaustion(MemoryError())
    with patch.dict(sys.modules, {'torch': torch}):
        assert is_memory_exhaustion(torch_oom())
    assert not is_memory_exhaustion(RuntimeError('out of memory'))
    marker = tmp_path / 'oom'
    with patch.dict('os.environ', {'DDOS_DETECTOR_OOM_SUPERVISED': '1', 'DDOS_DETECTOR_OOM_MARKER': str(marker)}):
        with pytest.raises(SystemExit) as exit_info:
            run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError()))
    assert exit_info.value.code == 86
    assert marker.read_bytes() == b'oom'
    with patch.dict(os.environ, {oom_supervisor.SUPERVISED_ENV: '1', oom_supervisor.OOM_MARKER_ENV: str(marker)}):
        with pytest.raises(SystemExit) as exit_info:
            exit_if_memory_exhaustion(MemoryError())
    assert exit_info.value.code == 86
    with pytest.raises(RuntimeError):
        run_with_oom_status(lambda: (_ for _ in ()).throw(RuntimeError('out of memory')))


def test_disabled_and_nested_supervision_are_rejected(tmp_path):
    with pytest.raises(ValueError, match='disabled'):
        supervise([sys.executable], str(tmp_path), RestartPolicy(enabled=False))
    with patch.dict(os.environ, {oom_supervisor.SUPERVISED_ENV: '1'}):
        with pytest.raises(ValueError, match='already active'):
            supervise([sys.executable], str(tmp_path), RestartPolicy())


def test_bootstrap_preserves_direct_invocation_and_policy(tmp_path):
    script = tmp_path / 'worker script.py'
    script.touch()
    config = tmp_path / 'config.yaml'
    config.write_text('execution:\n  oom_recovery:\n    max_restart_attempts: 2\n')
    arguments = [str(script), '--config', str(config), '--oom-restart-delay', '0', '--task', 'x']
    with (
        patch.object(sys, 'argv', arguments),
        patch.object(sys, 'orig_argv', [sys.executable, *arguments]),
        patch.object(oom_supervisor, 'supervise', return_value=0) as runner,
    ):
        with pytest.raises(SystemExit) as exit_info:
            maybe_supervise(str(script), 'genetic_algorithm')
    assert exit_info.value.code == 0
    argv, cwd, policy = runner.call_args.args
    assert argv == [sys.executable, *arguments]
    assert cwd == os.getcwd()
    assert policy.max_restart_attempts == 2
    assert policy.restart_delay_seconds == 0
    assert runner.call_args.kwargs['launch_allowed']()
    config.write_text('execution:\n  oom_recovery:\n    max_restart_attempts: 3\n')
    assert not runner.call_args.kwargs['launch_allowed']()
    config.write_text('execution:\n  oom_recovery:\n    max_restart_attempts: 2\n')
    assert runner.call_args.kwargs['launch_allowed']()
    script.write_text('print("changed")\n')
    assert not runner.call_args.kwargs['launch_allowed']()


def test_bootstrap_respects_disabled_and_child_modes(tmp_path):
    script = tmp_path / 'worker.py'
    script.touch()
    config = tmp_path / 'config.yaml'
    config.write_text('execution:\n  oom_recovery:\n    enabled: false\n')
    with (
        patch.object(sys, 'argv', [str(script), '--config', str(config)]),
        patch.object(oom_supervisor, 'supervise') as runner,
    ):
        maybe_supervise(str(script), 'genetic_algorithm')
        runner.assert_not_called()
        with patch.dict(os.environ, {oom_supervisor.SUPERVISED_ENV: '1'}):
            maybe_supervise(str(script), 'genetic_algorithm')
        runner.assert_not_called()


def test_bootstrap_honors_script_config_fallback(tmp_path, monkeypatch):
    script = tmp_path / 'worker.py'
    script.touch()
    (tmp_path / 'config.yaml.example').write_text('execution:\n  oom_recovery:\n    enabled: false\n')
    monkeypatch.chdir(tmp_path)
    with (
        patch.object(sys, 'argv', [str(script)]),
        patch.object(oom_supervisor, 'supervise') as runner,
    ):
        maybe_supervise(str(script), 'extratrees', default_config_paths=('config.yaml', 'config.yaml.example'))
    runner.assert_not_called()


def test_sigterm_cancels_live_child(tmp_path):
    child = tmp_path / 'long_worker.py'
    child.write_text(
        'import os, pathlib, sys, time\npathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\ntime.sleep(30)\n'
    )
    pid_file = tmp_path / 'child.pid'
    controller_code = (
        'import sys\n'
        f'sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n'
        'from utils.oom_policy import RestartPolicy\n'
        'from utils.oom_supervisor import supervise\n'
        f'sys.exit(supervise({[sys.executable, str(child), str(pid_file)]!r}, {str(tmp_path)!r}, RestartPolicy()))\n'
    )
    controller = subprocess.Popen([sys.executable, '-c', controller_code], cwd=tmp_path)
    try:
        deadline = time.monotonic() + 5
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_file.exists()
        child_pid = int(pid_file.read_text())
        controller.send_signal(signal.SIGTERM)
        assert controller.wait(timeout=5) == 143
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail('cancelled child remained alive')
    finally:
        if controller.poll() is None:
            controller.kill()
            controller.wait()


def test_sigterm_interrupts_backoff_without_restarting(tmp_path):
    child = tmp_path / 'oom_worker.py'
    child.write_text(
        'import os, pathlib, sys\n'
        f'sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n'
        'from utils.oom_supervisor import run_with_oom_status\n'
        'with pathlib.Path(sys.argv[1]).open("a") as output: output.write("run\\n")\n'
        'run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError()))\n'
    )
    runs = tmp_path / 'runs.txt'
    backoff_marker = tmp_path / 'backoff.txt'
    controller_code = (
        'import pathlib, sys\n'
        f'sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n'
        'from utils.oom_policy import RestartPolicy\n'
        'from utils import oom_supervisor\n'
        'original_sleep = oom_supervisor.time.sleep\n'
        'def tracked_sleep(seconds):\n'
        f'    if seconds == 30: pathlib.Path({str(backoff_marker)!r}).write_text("waiting")\n'
        '    return original_sleep(seconds)\n'
        'oom_supervisor.time.sleep = tracked_sleep\n'
        f'sys.exit(oom_supervisor.supervise({[sys.executable, str(child), str(runs)]!r}, '
        f'{str(tmp_path)!r}, RestartPolicy(restart_delay_seconds=30)))\n'
    )
    controller = subprocess.Popen([sys.executable, '-c', controller_code], cwd=tmp_path)
    try:
        deadline = time.monotonic() + 5
        while not backoff_marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert backoff_marker.exists()
        controller.send_signal(signal.SIGTERM)
        assert controller.wait(timeout=3) == 143
        assert runs.read_text() == 'run\n'
    finally:
        if controller.poll() is None:
            controller.kill()
            controller.wait()


def test_signal_during_cleanup_preserves_cleanup_and_cancel_status(tmp_path, capsys):
    terminate = oom_supervisor._terminate_child_group

    def cancel_during_cleanup(child):
        os.kill(os.getpid(), signal.SIGTERM)
        terminate(child)

    with patch.object(oom_supervisor, '_terminate_child_group', side_effect=cancel_during_cleanup) as cleanup:
        status = supervise([sys.executable, '-c', 'pass'], str(tmp_path), RestartPolicy())
    assert status == 143
    cleanup.assert_called_once()
    events = [
        json.loads(line.removeprefix('[OOM RECOVERY] '))['event']
        for line in capsys.readouterr().err.splitlines()
        if line.startswith('[OOM RECOVERY] {')
    ]
    assert events[-1] == 'cancelled'
    assert 'completed' not in events
    assert 'recovered' not in events


@pytest.mark.parametrize('status', [0, 7])
def test_ordinary_exit_cleans_surviving_worker(tmp_path, status):
    script = tmp_path / 'coordinator.py'
    script.write_text(
        'import pathlib, subprocess, sys\n'
        'worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])\n'
        'pathlib.Path(sys.argv[1]).write_text(str(worker.pid))\n'
        'sys.exit(int(sys.argv[2]))\n'
    )
    pid_file = tmp_path / 'worker.pid'
    assert (
        supervise([sys.executable, str(script), str(pid_file), str(status)], str(tmp_path), RestartPolicy()) == status
    )
    worker_pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(worker_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail('surviving worker was not released')
