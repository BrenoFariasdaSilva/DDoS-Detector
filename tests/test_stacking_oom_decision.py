"""Exercise the stacking coordinator's OOM restart decision without training."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
import hashlib

import pytest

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
                'updated_argv': ['python', 'stacking.py', '--skip-combinations', 'full&knn&default&0'],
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


def _confirmed_failure(**fields):
    pid = fields.get('child_pid', 77)
    return {'exitcode': -9, 'child_pid': pid, 'oom_victim_evidence': {'confirmed': True, 'victim_pid': pid}, **fields}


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
        _confirmed_failure(),
        {},
        _payload(),
        context,
        _runtime=runtime,
    )
    assert decision['confirmed_oom'] == 'No'
    assert decision['restart_reason'] == 'no fresh cgroup oom_kill delta'
    assert context['oom_restart'] is decision
    runtime.schedule_detached_restart.assert_not_called()


@pytest.mark.parametrize('victim', [None, {}, {'confirmed': False}, {'confirmed': True, 'victim_pid': 99}])
def test_unrelated_cgroup_oom_never_authorizes_an_exact_skip(victim):
    runtime = _runtime()
    failure = _confirmed_failure()
    failure['oom_victim_evidence'] = victim
    decision = runtime_recovery.schedule_oom_restart_if_needed(failure, {}, _payload(), {}, _runtime=runtime)
    assert decision['confirmed_oom'] == 'No'
    assert decision['restart_reason'] == 'no attributable worker OOM victim evidence'
    runtime.build_exact_oom_skip_rule.assert_not_called()
    runtime.schedule_detached_restart.assert_not_called()


def test_confirmed_worker_oom_schedules_once(monkeypatch, capsys):
    monkeypatch.delenv('DDOS_DETECTOR_AUTO_RESTART_ATTEMPT', raising=False)
    runtime = _runtime()
    context: dict[str, Any] = {}
    decision = runtime_recovery.schedule_oom_restart_if_needed(
        _confirmed_failure(),
        {'feature_set': 'Full Features'},
        _payload(),
        context,
        _runtime=runtime,
    )
    assert decision['confirmed_oom'] == 'Yes'
    assert decision['restart_scheduled'] == 'Yes'
    assert runtime.OOM_RESTART_SCHEDULED
    runtime.schedule_detached_restart.assert_called_once_with(
        ['python', 'stacking.py', '--skip-combinations', 'full&knn&default&0'],
        '/repo',
        1,
        10.0,
    )
    assert '[OOM RESTART] Restart scheduled: Yes' in capsys.readouterr().out

    second = runtime_recovery.schedule_oom_restart_if_needed(
        _confirmed_failure(),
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
        _confirmed_failure(),
        {},
        _payload(),
        {},
        _runtime=runtime,
    )
    assert decision['confirmed_oom'] == 'Yes'
    assert decision['restart_scheduled'] == 'No'
    assert decision['restart_reason'] == 'maximum OOM restart attempts exhausted'
    runtime.schedule_detached_restart.assert_not_called()


@pytest.mark.parametrize('outcome', ['scheduled', 'blocked', 'exhausted', 'launcher-failed'])
def test_confirmed_oom_notifications_follow_actual_scheduling_decision(monkeypatch, outcome):
    runtime = _runtime()
    events = []
    monkeypatch.delenv('DDOS_DETECTOR_AUTO_RESTART_ATTEMPT', raising=False)
    monkeypatch.setattr(runtime_recovery, '_recovery_notice', lambda kind, **fields: events.append((kind, fields)))
    if outcome == 'blocked':
        runtime.build_exact_oom_skip_rule.return_value = {'ok': False, 'missing': ['classifier']}
    elif outcome == 'exhausted':
        monkeypatch.setenv('DDOS_DETECTOR_AUTO_RESTART_ATTEMPT', '3')
    elif outcome == 'launcher-failed':
        runtime.schedule_detached_restart.side_effect = OSError('launcher unavailable')
    if outcome == 'launcher-failed':
        with pytest.raises(OSError, match='launcher unavailable'):
            runtime_recovery.schedule_oom_restart_if_needed(
                _confirmed_failure(child_pid=77), {}, _payload(), {}, _runtime=runtime
            )
    else:
        runtime_recovery.schedule_oom_restart_if_needed(
            _confirmed_failure(child_pid=77), {}, _payload(), {}, _runtime=runtime
        )
    expected = {
        'scheduled': 'restart_scheduled',
        'blocked': 'launch_refused',
        'exhausted': 'retry_exhausted',
        'launcher-failed': 'restart_failed',
    }
    assert [kind for kind, _ in events] == ['confirmed_oom', expected[outcome]]
    assert events[0][1]['previous_pid'] == 77
    assert events[0][1]['max_attempts'] == 3
    if outcome == 'scheduled':
        assert events[1][1]['next_attempt'] == 1
        assert events[1][1]['delay_seconds'] == 10.0
        assert events[1][1]['exact_skip_rule'] == 'full&knn&default&0'
        assert events[1][1]['process_role'] == 'Persistent feature-set worker'


def test_unconfirmed_worker_kill_never_generates_oom_notice(monkeypatch):
    notice = Mock()
    monkeypatch.setattr(runtime_recovery, '_recovery_notice', notice)
    runtime_recovery.schedule_oom_restart_if_needed(_confirmed_failure(), {}, _payload(), {}, _runtime=_runtime(False))
    notice.assert_not_called()


def test_recovery_notification_failure_does_not_change_restart_decision(monkeypatch):
    from utils import oom_notifications

    monkeypatch.delenv('DDOS_DETECTOR_AUTO_RESTART_ATTEMPT', raising=False)
    monkeypatch.setattr(oom_notifications, 'emit_recovery_event', Mock(side_effect=OSError('queue unavailable')))
    decision = runtime_recovery.schedule_oom_restart_if_needed(
        _confirmed_failure(), {}, _payload(), {}, _runtime=_runtime()
    )
    assert decision['restart_scheduled'] == 'Yes'


def test_prepared_logical_identity_still_targets_telegram_skip_commands(monkeypatch):
    from utils.execution_identity import assign_execution_id
    from utils.oom_notifications import CONTEXT_ENV, EXECUTION_ENV, prepare_launch_notifications
    from utils.telegram_control import parse_skip_command

    monkeypatch.delenv(EXECUTION_ENV, raising=False)
    monkeypatch.delenv(CONTEXT_ENV, raising=False)
    monkeypatch.delenv('DDOS_DETECTOR_BOOT_RUN_ID', raising=False)
    config = {'telegram': {'enabled': False}}
    prepare_launch_notifications(config, 'stacking')
    execution_id = assign_execution_id(config)
    target = {'global_id': 1}
    registry = SimpleNamespace(get=lambda *_: target, find_by_metadata=lambda *_: [])
    command = parse_skip_command(f'skip execution={execution_id} combination=1')
    resolved, outcome = runtime_recovery.resolve_runtime_skip_command_target(command, execution_id, registry=registry)
    assert resolved is target
    assert outcome == 'matched'


@pytest.mark.parametrize(
    ('start_reason', 'decision', 'expected'),
    [
        ('normal', None, False),
        ('oom', None, True),
        ('oom', 'scheduled', False),
        ('oom', 'blocked', False),
        ('oom', 'exhausted', False),
    ],
)
def test_generic_failure_notice_does_not_override_specific_oom_outcome(monkeypatch, start_reason, decision, expected):
    from utils.oom_notifications import START_REASON_ENV

    monkeypatch.setenv(START_REASON_ENV, start_reason)
    notice = Mock()
    monkeypatch.setattr(runtime_recovery, '_recovery_notice', notice)
    runtime = SimpleNamespace(
        hashlib=hashlib,
        STACKING_FAILURE_TELEGRAM_IDENTITIES=set(),
        OOM_RESTART_SCHEDULED=decision == 'scheduled',
        TELEGRAM_BOT=None,
        send_telegram_message=Mock(),
        build_stacking_failure_notification=Mock(return_value='legacy failure detail'),
    )
    context = {} if decision is None else {'oom_restart': {'confirmed_oom': 'Yes', 'restart_reason': decision}}
    assert runtime_recovery.report_stacking_execution_failure(
        'fixture', ValueError('failure'), context, _runtime=runtime
    )
    assert notice.called is expected
    runtime.send_telegram_message.assert_called_once()


def test_feature_oom_cannot_add_a_global_exclusion_for_selected_siblings():
    runtime = _runtime()
    payload = _payload()
    payload["config"]["evaluation"] = {"experiment_run_workers": {2: 1, 6: 1}}
    result = runtime_recovery.schedule_oom_restart_if_needed(
        _confirmed_failure(), {"experiment_run": 2}, payload, {}, _runtime=runtime
    )
    assert result["confirmed_oom"] == "Yes"
    assert result["restart_scheduled"] == "No"
    assert "cannot scope" in result["restart_reason"]
    runtime.transform_argv_with_skip_rule.assert_not_called()
    runtime.schedule_detached_restart.assert_not_called()


def test_admission_diagnosis_at_fatal_boundary(capsys):
    """Preserve the original failure, stack frames and unrelated error output."""
    from utils.stacking.run_budget import AdmissionError
    from utils.stacking.runtime_recovery import log_pipeline_failure

    failure = AdmissionError('insufficient snapshot storage')
    with pytest.raises(AdmissionError) as outcome:
        try:
            raise failure
        except AdmissionError as error:
            for _ in range(5):
                log_pipeline_failure(error)
            log_pipeline_failure(error, fatal=True)
            raise
    assert outcome.value is failure
    log_pipeline_failure(ValueError('independent error'))
    output = capsys.readouterr().out
    assert output.count('insufficient snapshot storage') == 1
    assert 'Traceback (most recent call last)' in output and 'raise failure' in output
    assert 'Fatal error: insufficient snapshot storage' in output
    assert 'independent error' in output
