"""Characterize the existing stacking OOM restart decisions."""

from pathlib import Path
import json
import subprocess
import sys
import time
from unittest.mock import Mock, patch

import pytest

from utils import oom_restart
from utils.stacking import oom_recovery


def test_cgroup_baseline_and_fresh_delta():
    cgroup = Path('/sys/fs/cgroup/example')
    with (
        patch.object(oom_restart, 'read_cgroup_paths', return_value=[cgroup]),
        patch.object(oom_restart, 'read_oom_kill_count', return_value=4),
    ):
        baseline = oom_restart.capture_oom_baseline()
    assert baseline == {str(cgroup): 4}
    assert not oom_restart.oom_kill_delta(baseline, {str(cgroup): 4})['confirmed']
    assert oom_restart.oom_kill_delta(baseline, {str(cgroup): 5})['increases'] == {str(cgroup): 1}
    assert not oom_restart.oom_kill_delta({}, {str(cgroup): 5})['confirmed']


def test_cgroup_collection_excludes_hierarchical_root_for_child_membership():
    with patch.object(Path, 'read_text', return_value='0::/slice/child\n'):
        assert oom_restart.read_cgroup_paths() == [Path('/sys/fs/cgroup/slice/child')]


def test_cgroup_collection_fails_closed_without_membership():
    with patch.object(Path, 'read_text', side_effect=OSError('proc unavailable')):
        assert oom_restart.read_cgroup_paths() == []
    with patch.object(Path, 'read_text', return_value='1:cpu:/slice\n'):
        assert oom_restart.read_cgroup_paths() == []


def test_root_cgroup_is_used_only_when_it_is_the_process_membership():
    with patch.object(Path, 'read_text', return_value='0::/\n'):
        assert oom_restart.read_cgroup_paths() == [Path('/sys/fs/cgroup')]


def test_cgroup_counter_requires_local_events(tmp_path):
    (tmp_path / 'memory.events').write_text('oom_kill 9\n')
    (tmp_path / 'memory.events.local').write_text('oom_kill 2\n')
    assert oom_restart.read_oom_kill_count(tmp_path) == 2
    (tmp_path / 'memory.events.local').unlink()
    assert oom_restart.read_oom_kill_count(tmp_path) is None


def test_restart_attempt_limit_survives_process_replacement():
    assert oom_restart.next_restart_attempt(None, 3) == 1
    assert oom_restart.next_restart_attempt('2', 3) == 3
    assert oom_restart.next_restart_attempt('3', 3) is None
    assert oom_restart.next_restart_attempt(None, 0) is None
    for previous, maximum in (('corrupt', 3), ('-1', 3), ('0', -1), ('0', True)):
        try:
            oom_restart.next_restart_attempt(previous, maximum)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid retry state was accepted')


def test_capture_uses_exact_python_arguments_and_cwd(tmp_path):
    script = tmp_path / 'stacking script.py'
    script.touch()
    arguments = [sys.executable, str(script), '--dataset-path', 'a path; touch never-executed']
    with (
        patch.object(sys, 'argv', arguments[1:]),
        patch.object(sys, 'orig_argv', arguments),
    ):
        result = oom_restart.capture_execution_context(str(script))
    assert result == {'source': 'process', 'argv': arguments, 'cwd': str(Path.cwd()), 'ok': True}
    assert result['argv'][-1] == 'a path; touch never-executed'


def test_capture_rejects_unrelated_process(tmp_path):
    with patch.object(sys, 'argv', ['other.py']):
        assert not oom_restart.capture_execution_context(str(tmp_path / 'stacking.py'))['ok']


def test_restart_launcher_carries_argv_without_shell(tmp_path):
    process = Mock(pid=123)
    argv = [sys.executable, 'stacking.py', '--dataset-path', 'a; touch never-executed']
    with (
        patch.object(oom_restart.subprocess, 'Popen', return_value=process) as popen,
        patch.object(oom_restart.Thread, 'start'),
    ):
        result = oom_restart.schedule_detached_restart(argv, str(tmp_path), 2, 1.5)
    assert result == {'scheduled': True, 'pid': 123, 'attempt': 2}
    args, kwargs = popen.call_args
    assert args[0] == [sys.executable, str(Path(oom_restart.__file__).resolve())]
    assert json.loads(kwargs['env'][oom_restart.RESTART_PAYLOAD_ENV])['argv'] == argv
    assert json.loads(kwargs['env'][oom_restart.RESTART_PAYLOAD_ENV])['delay_seconds'] == 1.5
    assert kwargs['env'][oom_restart.AUTO_RESTART_ATTEMPT_ENV] == '2'
    assert kwargs['cwd'] == str(tmp_path)
    assert 'stdout' not in kwargs and 'stderr' not in kwargs


def test_detached_waiter_replays_literal_arguments_after_parent_exit(tmp_path):
    marker = tmp_path / 'result; touch wrong-file'
    target = [
        sys.executable,
        '-c',
        'from pathlib import Path; import sys; Path(sys.argv[1]).write_text("resumed")',
        str(marker),
    ]
    launcher = (
        'from utils.oom_restart import schedule_detached_restart; '
        f'schedule_detached_restart({target!r}, {str(tmp_path)!r}, 1)'
    )
    subprocess.run([sys.executable, '-c', launcher], check=True, cwd=Path(__file__).resolve().parents[1])
    deadline = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert marker.read_text() == 'resumed'
    assert not (tmp_path / 'wrong-file').exists()


def test_detached_restart_preserves_logical_id_and_describes_actual_attempt(tmp_path, monkeypatch):
    from utils import boot_recovery, oom_notifications

    monkeypatch.setenv('DDOS_DETECTOR_OOM_EXECUTION_ID', 'original-A7')
    monkeypatch.setenv(
        oom_notifications.CONTEXT_ENV, json.dumps({'execution_id': 'original-A7', 'future': 'preserved'})
    )
    monkeypatch.setattr(boot_recovery, 'schedule_owned_restart', lambda *_: None)
    with (
        patch.object(oom_restart.subprocess, 'Popen', return_value=Mock(pid=123)) as launch,
        patch.object(oom_restart.Thread, 'start'),
    ):
        oom_restart.schedule_detached_restart([sys.executable, 'stacking.py'], str(tmp_path), 2)
    env = launch.call_args.kwargs['env']
    context = json.loads(env[oom_notifications.CONTEXT_ENV])
    assert env['DDOS_DETECTOR_OOM_EXECUTION_ID'] == context['execution_id'] == 'original-A7'
    assert env[oom_notifications.START_REASON_ENV] == 'oom'
    assert context['attempt'] == context['oom_attempt'] == 2
    assert context['previous_pid'] == oom_restart.os.getpid()
    assert context['future'] == 'preserved'
    assert json.loads(oom_restart.os.environ[oom_notifications.CONTEXT_ENV])['future'] == 'preserved'
    assert 'oom_attempt' not in json.loads(oom_restart.os.environ[oom_notifications.CONTEXT_ENV])


def test_detached_exec_failure_is_reported_without_claiming_restart(tmp_path, monkeypatch):
    from utils import oom_notifications

    payload = {'argv': ['/missing/python', 'stacking.py'], 'parent_pid': 1, 'delay_seconds': 0}
    monkeypatch.setenv(oom_restart.RESTART_PAYLOAD_ENV, json.dumps(payload))
    monkeypatch.setattr(oom_restart.os, 'getppid', lambda: 2)
    monkeypatch.setattr(oom_restart.os, 'execvpe', Mock(side_effect=OSError('executable missing')))
    notice = Mock()
    monkeypatch.setattr(oom_notifications, 'emit_recovery_event', notice)
    with pytest.raises(OSError, match='executable missing'):
        oom_restart._run_waiter()
    assert notice.call_args.args == ('restart_failed',)


def test_argv_transform_preserves_non_skip_arguments():
    original = ['/path with spaces/python', 'stacking.py', '--dataset-path', 'data set.csv']
    result = oom_recovery.transform_argv_with_skip_rule(
        original,
        'full&knn&default&0',
        ['pca&svm&default&0'],
        'full&knn&default&0',
        {'pca&svm&default&0'},
        str,
    )
    assert result['ok']
    assert result['only_skip_args_changed']
    assert result['updated_argv'][: len(original)] == original
    assert result['previous_skip_count'] == 1
    assert result['updated_skip_count'] == 2
    assert result['updated_argv'][-4:] == [
        '--skip-combinations',
        'pca&svm&default&0',
        '--skip-combinations',
        'full&knn&default&0',
    ]


def test_argv_transform_rejects_duplicate_exact_skip():
    result = oom_recovery.transform_argv_with_skip_rule(
        ['python', 'stacking.py'],
        'full&knn&default&0',
        [],
        'full&knn&default&0',
        {'full&knn&default&0'},
        str,
    )
    assert not result['ok']
    assert result['reason'] == 'generated exact skip rule already effective'
