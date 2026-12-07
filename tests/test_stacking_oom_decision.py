"""Exercise the stacking coordinator's OOM restart decision without training."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

from utils.oom_restart import next_restart_attempt
from utils.oom_policy import resolve_restart_policy
from utils.stacking import runtime_recovery


def _runtime(confirmed=True):
    return SimpleNamespace(
        OOM_RESTART_SCHEDULED=False,
        oom_kill_delta=Mock(
            return_value={'confirmed': confirmed, 'increases': {'memory.events': 1} if confirmed else {}}
        ),
        build_exact_oom_skip_rule=Mock(return_value={'ok': True, 'rule': 'full&knn&default&0'}),
        SKIP_RULE_FEATURE_ALIASES={},
        SKIP_RULE_CLASSIFIER_ALIASES={},
        SKIP_RULE_HYPERPARAMETER_ALIASES={},
        canonicalize_skip_rule_text=str,
        transform_argv_with_skip_rule=Mock(
            return_value={
                'ok': True,
                'updated_argv': ['python', 'stacking.py', '--skip-combination', 'full&knn&default&0'],
                'previous_skip_count': 0,
                'updated_skip_count': 1,
                'only_skip_args_changed': True,
            }
        ),
        schedule_detached_restart=Mock(return_value={'pid': 123, 'attempt': 1}),
        next_restart_attempt=next_restart_attempt,
        resolve_restart_policy=resolve_restart_policy,
        AUTO_RESTART_ATTEMPT_ENV='DDOS_DETECTOR_AUTO_RESTART_ATTEMPT',
        os=__import__('os'),
    )


def _payload():
    return {
        'config': {
            'stacking': {'auto_restart_on_oom': True, 'compiled_skip_combinations': (), 'skip_combinations': []}
        },
        'oom_kill_baseline': {'memory.events': 0},
        'launch_command': {'ok': True, 'source': 'process', 'argv': ['python', 'stacking.py'], 'cwd': '/repo'},
    }


def test_sigkill_requires_fresh_cgroup_oom_evidence():
    runtime = _runtime(confirmed=False)
    context: dict[str, Any] = {}
    decision = runtime_recovery.schedule_oom_restart_if_needed(
        {'exitcode': -9},
        {},
        _payload(),
        context,
        _runtime=runtime,
    )
    assert decision['confirmed_oom'] == 'No'
    assert decision['restart_reason'] == 'no fresh cgroup oom_kill delta'
    assert context['oom_restart'] is decision
    runtime.schedule_detached_restart.assert_not_called()


def test_confirmed_worker_oom_schedules_once(monkeypatch, capsys):
    monkeypatch.delenv('DDOS_DETECTOR_AUTO_RESTART_ATTEMPT', raising=False)
    runtime = _runtime()
    context: dict[str, Any] = {}
    decision = runtime_recovery.schedule_oom_restart_if_needed(
        {'exitcode': -9},
        {'feature_set': 'Full Features'},
        _payload(),
        context,
        _runtime=runtime,
    )
    assert decision['confirmed_oom'] == 'Yes'
    assert decision['restart_scheduled'] == 'Yes'
    assert runtime.OOM_RESTART_SCHEDULED
    runtime.schedule_detached_restart.assert_called_once_with(
        ['python', 'stacking.py', '--skip-combination', 'full&knn&default&0'],
        '/repo',
        1,
        10.0,
    )
    assert '[OOM RESTART] Restart scheduled: Yes' in capsys.readouterr().out

    second = runtime_recovery.schedule_oom_restart_if_needed(
        {'exitcode': -9},
        {},
        _payload(),
        {},
        _runtime=runtime,
    )
    assert second['restart_reason'] == 'restart already scheduled by this coordinator'
    runtime.schedule_detached_restart.assert_called_once()


def test_intentional_or_non_sigkill_exit_never_restarts():
    for failure in ({'exitcode': -9, 'intentional_shutdown': True}, {'exitcode': 1}):
        runtime = _runtime()
        decision = runtime_recovery.schedule_oom_restart_if_needed(
            failure,
            {},
            _payload(),
            {},
            _runtime=runtime,
        )
        assert decision['restart_scheduled'] == 'No'
        runtime.oom_kill_delta.assert_not_called()
        runtime.schedule_detached_restart.assert_not_called()


def test_restart_limit_exhaustion_preserves_failure(monkeypatch):
    monkeypatch.setenv('DDOS_DETECTOR_AUTO_RESTART_ATTEMPT', '3')
    runtime = _runtime()
    decision = runtime_recovery.schedule_oom_restart_if_needed(
        {'exitcode': -9},
        {},
        _payload(),
        {},
        _runtime=runtime,
    )
    assert decision['confirmed_oom'] == 'Yes'
    assert decision['restart_scheduled'] == 'No'
    assert decision['restart_reason'] == 'maximum OOM restart attempts exhausted'
    runtime.schedule_detached_restart.assert_not_called()
