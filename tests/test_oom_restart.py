"""Characterize the existing stacking OOM restart decisions."""

from pathlib import Path
from unittest.mock import patch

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


def test_launch_command_prefers_valid_private_environment(tmp_path):
    command = f'cd {tmp_path} && python stacking.py --test-mode'
    with (
        patch.dict(oom_restart.os.environ, {oom_restart.AUTO_RESTART_COMMAND_ENV: command}),
        patch.object(oom_restart, 'recover_command_from_proc') as proc,
        patch.object(oom_restart, 'recover_command_from_history') as history,
    ):
        result = oom_restart.recover_launch_command(str(tmp_path), 'stacking.py', 'stacking-full')
    assert result == {'source': 'environment', 'command': command, 'ok': True, 'reason': None}
    proc.assert_not_called()
    history.assert_not_called()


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
