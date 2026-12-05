"""Characterize the existing stacking OOM restart decisions."""

from pathlib import Path
import json
import sys
from unittest.mock import Mock, patch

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
        result = oom_restart.schedule_detached_restart(argv, str(tmp_path), 2)
    assert result == {'scheduled': True, 'pid': 123, 'attempt': 2}
    args, kwargs = popen.call_args
    assert args[0] == [sys.executable, str(Path(oom_restart.__file__).resolve())]
    assert json.loads(kwargs['env'][oom_restart.RESTART_PAYLOAD_ENV])['argv'] == argv
    assert kwargs['env'][oom_restart.AUTO_RESTART_ATTEMPT_ENV] == '2'
    assert kwargs['cwd'] == str(tmp_path)
    assert 'stdout' not in kwargs and 'stderr' not in kwargs


def test_skip_transform_preserves_make_args_and_detects_duplicates():
    command = 'make stacking-full ARGS="--config local.yaml --run 2" DETACH=1'
    canonicalize = str
    transformed = oom_recovery.transform_command_with_skip_rule(
        command,
        'full&knn&default&0',
        ['pca&svm&default&0'],
        'full&knn&default&0',
        {'pca&svm&default&0'},
        canonicalize,
    )
    assert transformed['ok']
    assert transformed['only_skip_args_changed']
    assert transformed['previous_skip_count'] == 1
    assert transformed['updated_skip_count'] == 2
    assert transformed['updated_command'].startswith('make stacking-full ARGS="--config local.yaml --run 2 ')
    assert transformed['updated_command'].endswith('" DETACH=1')

    duplicate = oom_recovery.transform_command_with_skip_rule(
        command,
        'full&knn&default&0',
        [],
        'full&knn&default&0',
        {'full&knn&default&0'},
        canonicalize,
    )
    assert not duplicate['ok']
    assert duplicate['reason'] == 'generated exact skip rule already effective'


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
    assert result['updated_argv'][-4:] == [
        '--skip-combination',
        'pca&svm&default&0',
        '--skip-combination',
        'full&knn&default&0',
    ]
