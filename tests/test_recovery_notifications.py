"""Factual event labels, native acknowledgements and isolated delivery lifecycle."""

import os
import re
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from utils import oom_notifications as notices
from utils import telegram_queue


@pytest.fixture
def configured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    for key in (
        notices.CONTEXT_ENV,
        notices.START_REASON_ENV,
        notices.EXECUTION_ENV,
        notices.PROGRESS_ENV,
        'DDOS_DETECTOR_BOOT_RUN_ID',
        'DDOS_DETECTOR_OOM_MARKER',
        'DDOS_DETECTOR_TELEGRAM_DRAIN_FD',
        'TELEGRAM_API_KEY',
        'CHAT_ID',
    ):
        monkeypatch.setenv(key, os.environ.get(key, ''))
        monkeypatch.delenv(key, raising=False)
    (tmp_path / '.env').write_text('TELEGRAM_API_KEY=not-a-real-token\nCHAT_ID=synthetic-chat\n')
    monkeypatch.setattr(notices, '_local_ip', lambda: '192.0.2.31')
    monkeypatch.setattr(notices, '_kick_drainer', lambda *_args: None)
    notices.prepare_launch_notifications(
        {'telegram': {'enabled': True}, 'pca': {'execution': {'dataset_path': '/fixture/CICDDoS2019.csv', 'seed': 7}}},
        'pca',
    )
    return tmp_path


def messages():
    path, _ = telegram_queue.queue_paths('not-a-real-token', 'synthetic-chat')
    return [
        re.sub(r'\\(.)', r'\1', record['messages'][0])
        for record in telegram_queue.read_queue(path)
        if record.get('messages')
    ]


@pytest.mark.parametrize('event,header', sorted(notices.HEADERS.items()))
def test_each_lifecycle_event_has_explicit_first_line_and_safe_metadata(event, header):
    result = notices.format_recovery_event(
        {
            'event': event,
            'execution_id': '1B5',
            'script': 'stacking',
            'hostname': 'ai-core-04',
            'ip': '192.0.2.31',
            'os': 'Linux',
            'attempt': 1,
            'max_attempts': 3,
            'previous_pid': 11,
            'child_pid': 22,
            'dataset': 'CICDDoS2019',
            'timestamp_epoch': 1700000000,
            'reason': 'Host boot ID changed',
            'configuration': 'seed=7',
            'checkpoint': 'validated.json',
            'progress': 'fold 2',
        }
    )
    assert result is not None
    assert result.splitlines()[0] == f'[{header}]'
    for text in (
        'ai-core-04 (192.0.2.31)',
        'OS: Linux',
        'stacking.py',
        'Execution ID: 1B5',
        'Previous PID: 11',
        'Current PID: 22',
        'Dataset: CICDDoS2019',
        'seed=7',
        'validated.json',
    ):
        assert text in result
    assert 'Timestamp:' in result and ('+' in result or '-03:' in result)
    assert 'power outage' not in result.lower()
    assert 'Estimated downtime' not in result


def test_downtime_requires_explicit_reliable_interruption_timestamp():
    base = {'event': 'boot_started', 'timestamp_epoch': 1000, 'interrupted_at': 900}
    ordinary = notices.format_recovery_event(base)
    verified = notices.format_recovery_event({**base, 'downtime_verified': True})
    reversed_clock = notices.format_recovery_event({**base, 'downtime_verified': True, 'interrupted_at': 1001})
    assert ordinary is not None and verified is not None and reversed_clock is not None
    assert 'Estimated downtime' not in ordinary
    assert '100.0s' in verified
    assert 'Estimated downtime' not in reversed_clock


@pytest.mark.parametrize(
    'script',
    [
        'main',
        'dataset_converter',
        'dataset_descriptor',
        'extra_trees',
        'genetic_algorithm',
        'hyperparameters_optimization',
        'wgangp',
        'stacking',
        'pca',
        'rfe',
    ],
)
def test_manual_and_actual_recovery_entries_share_original_id(configured, monkeypatch, script):
    notices.prepare_launch_notifications({'telegram': {'enabled': True}}, script)
    identity = os.environ[notices.EXECUTION_ENV]
    notices.notify_entry_started()
    notices.prepare_attempt('oom', 1, 3, previous_pid=99)
    notices.notify_entry_started()
    assert os.environ[notices.EXECUTION_ENV] == identity
    output = messages()
    assert len(output) == 2
    assert 'NORMAL START' in output[0] and 'OOM RESTARTED' in output[1]
    assert all(identity in message for message in output)
    assert 'Previous PID: 99' in output[1]


def test_popen_is_not_a_relaunch_and_scheduling_is_not_resume(configured):
    callback = notices.OomNotificationCallback('pca')
    identity = os.environ[notices.EXECUTION_ENV]
    for event in ('started', 'restart_started'):
        assert not callback({'event': event, 'execution_id': identity})
    assert messages() == []
    callback({'event': 'restart_scheduled', 'execution_id': identity, 'next_attempt': 1, 'max_attempts': 3})
    assert 'OOM RESTART SCHEDULED' in messages()[0]
    assert 'BOOT RECOVERY RESUMED' not in messages()[0]


def test_native_boot_resume_requires_actual_hook_and_retries_failed_queue(configured, monkeypatch):
    notices.prepare_attempt('boot', 1, 3)
    notices.notify_entry_started()
    real = telegram_queue.enqueue
    attempts = []

    def unavailable_once(*args, **kwargs):
        attempts.append(kwargs['event_id'])
        if len(attempts) == 1:
            raise OSError('local queue temporarily unavailable')
        return real(*args, **kwargs)

    monkeypatch.setattr(telegram_queue, 'enqueue', unavailable_once)
    notices.notify_native_progress('/fixture/model.json', 'validated model')
    assert len(messages()) == 1
    notices.notify_native_progress('/fixture/another.json', 'another validated model')
    notices.notify_native_progress('/fixture/third.json', 'another validated model')
    assert attempts[0] == attempts[1]
    assert len(messages()) == 2
    assert 'BOOT RECOVERY RESUMED' in messages()[1]
    assert 'model.json' in messages()[1]


def test_optional_progress_file_failure_does_not_gate_boot_resume(configured, monkeypatch, tmp_path):
    import tempfile
    from utils import boot_recovery

    notices.prepare_attempt('boot', 1, 3)
    recorded = []
    monkeypatch.setattr(
        boot_recovery,
        'inherited_registry',
        lambda: (SimpleNamespace(transition=lambda *_args, **kw: recorded.append(kw)), 'run'),
    )
    with tempfile.TemporaryDirectory(prefix='ddos-oom-') as directory:
        parent = Path(directory)
        monkeypatch.setenv('DDOS_DETECTOR_OOM_MARKER', str(parent / 'confirmed'))
        monkeypatch.setenv(notices.PROGRESS_ENV, str(parent / 'native-progress-0.json'))
        monkeypatch.setattr(
            notices.os, 'replace', lambda *_args: (_ for _ in ()).throw(OSError('temporary proof offline'))
        )
        # A queue spy leaves the independent registry/notification channels observable.
        queued = []

        def queue_notice(*_args, **kw):
            queued.append(kw)
            return True

        monkeypatch.setattr(telegram_queue, 'enqueue', queue_notice)
        notices.notify_native_progress('checkpoint.json', 'restored RNG and model')
        assert recorded and queued
        assert not list(parent.glob('.notice-*'))


def test_oom_progress_is_metadata_not_a_boot_resume(configured):
    notices.prepare_attempt('oom', 1, 3)
    notices.notify_native_progress('model.pkl', 'verified fold')
    assert messages() == []
    notices.notify_recovery_completed()
    result = messages()[0]
    assert 'RECOVERY COMPLETED' in result and 'verified fold' in result
    assert 'BOOT RECOVERY RESUMED' not in result


def test_supervised_native_completion_waits_for_owner_cleanup(configured, monkeypatch):
    monkeypatch.setenv('DDOS_DETECTOR_OOM_SUPERVISED', '1')
    notices.prepare_attempt('oom', 1, 3)
    notices.notify_recovery_completed()
    assert messages() == []


def test_diagnostics_and_transport_failure_never_escape_entry(configured, monkeypatch):
    class BrokenStream:
        def write(self, _text):
            raise OSError('closed diagnostic stream')

        def flush(self):
            raise OSError('closed diagnostic stream')

    monkeypatch.setattr(sys, 'stderr', BrokenStream())
    monkeypatch.setattr(notices, '_credentials', lambda *_args: None)
    assert notices.emit_recovery_event('normal_start') is False
    notices.notify_entry_started()
    notices.prepare_launch_notifications({'telegram': None}, 'pca')


def test_durable_queue_acceptance_survives_drainer_failure(configured, monkeypatch):
    monkeypatch.setattr(notices, '_kick_drainer', lambda *_args: (_ for _ in ()).throw(OSError('spawn refused')))
    assert notices.emit_recovery_event('normal_start') is True
    assert len(messages()) == 1
    assert notices.emit_recovery_event('normal_start') is True
    assert len(messages()) == 1


def test_worker_empty_queue_exit_releases_fd_once(configured, monkeypatch):
    import telegram_bot

    delivered = []
    monkeypatch.setattr(
        telegram_bot,
        'TelegramBot',
        lambda: SimpleNamespace(TELEGRAM_BOT_TOKEN='not-a-real-token', CHAT_ID='synthetic-chat', bot=object()),
    )
    monkeypatch.setattr(telegram_bot, 'send_telegram_payload', lambda _bot, texts, _chat=None: delivered.extend(texts))
    notices.emit_recovery_event('normal_start')
    notices._drain_worker()
    assert len(delivered) == 1
    assert telegram_queue.next_due('not-a-real-token', 'synthetic-chat') is None
    telegram_queue.enqueue('not-a-real-token', 'synthetic-chat', ['next'])
    with telegram_queue.worker_launch('not-a-real-token', 'synthetic-chat') as lease:
        assert lease is not None


def test_sensitive_metadata_is_redacted_and_configuration_is_allowlisted(configured):
    notices.prepare_launch_notifications(
        {
            'telegram': {'enabled': True},
            'api_token': 'not-a-real-token',
            'pca': {'execution': {'seed': 7, 'password': 'hidden'}},
        },
        'pca',
    )
    assert 'hidden' not in os.environ[notices.CONTEXT_ENV]
    notices.emit_recovery_event('boot_blocked', reason='token=not-a-real-token password=hidden')
    output = messages()[0]
    assert 'not-a-real-token' not in output and 'hidden' not in output
    assert 'redacted' in output


def test_disabled_configuration_does_not_queue_or_start_sender(configured, monkeypatch):
    notices.prepare_launch_notifications({'telegram': {'enabled': False}}, 'pca')
    monkeypatch.setattr(notices, '_kick_drainer', lambda *_args: pytest.fail('disabled sender started'))
    assert notices.emit_recovery_event('normal_start') is False
    notices.notify_native_progress('file', 'proof')
    assert messages() == []


def test_reserved_context_never_copies_unknown_secret_fields(configured, monkeypatch):
    import json

    monkeypatch.setenv(notices.CONTEXT_ENV, json.dumps({'api_token': 'hidden-token', 'execution_id': '1B5'}))
    notices.prepare_launch_notifications({'telegram': {'enabled': True}}, 'pca')
    assert 'api_token' not in os.environ[notices.CONTEXT_ENV]
    assert 'hidden-token' not in os.environ[notices.CONTEXT_ENV]


def test_long_unicode_metadata_remains_one_valid_escaped_message(configured):
    value = '😀[\\]_' * 1000
    result = notices.format_recovery_event(
        {
            'event': 'boot_blocked',
            'execution_id': '1B5',
            'reason': value,
            'dataset': value,
            'progress': value,
            'checkpoint': value,
            'configuration': value,
        }
    )
    assert result is not None
    escaped = notices.escape_markdown_v2(result)
    assert len(escaped.encode('utf-16-le')) // 2 < 4096
    assert result.startswith('[RECOVERY BLOCKED]') and result.endswith('Status: BLOCKED')
    assert notices.escape_markdown_v2('literal\\[text]') == r'literal\\\[text\]'


def test_cli_overrides_are_reported_instead_of_configuration_defaults(configured, monkeypatch):
    import json

    monkeypatch.setattr(sys, 'argv', ['pca.py', '--dataset_path', 'actual.csv', '--random_state=99'])
    notices.prepare_launch_notifications(
        {'telegram': {'enabled': True}, 'pca': {'execution': {'dataset_path': 'configured.csv', 'random_state': 7}}},
        'pca',
    )
    context = json.loads(os.environ[notices.CONTEXT_ENV])
    assert context['dataset'] == 'actual.csv'
    assert 'random_state=99' in context['configuration']
    assert 'configured.csv' not in context['dataset']
    assert 'random_state=7' not in context['configuration']


def test_optional_metadata_failure_does_not_disable_lifecycle_notices(configured, monkeypatch):
    monkeypatch.setattr(notices, '_summary', lambda *_args: (_ for _ in ()).throw(OSError('source unavailable')))
    notices.prepare_launch_notifications({'telegram': {'enabled': True}}, 'main')
    notices.notify_entry_started()
    assert 'NORMAL START' in messages()[0]


def test_detached_restart_keeps_actual_cli_budget_and_failure_classification(configured, monkeypatch):
    import json

    notices.prepare_attempt('oom', 2, 3)
    notices.prepare_launch_notifications(
        {'telegram': {'enabled': True}}, 'stacking', cli=SimpleNamespace(oom_max_restart_attempts=9)
    )
    context = json.loads(os.environ[notices.CONTEXT_ENV])
    assert context['max_attempts'] == 9 and context['recovery_kind'] == 'oom'
    notices.notify_entry_started()
    assert notices.emit_recovery_event('unrecoverable_failure', reason='scientific execution failed') is True
    assert 'OOM RESTARTED' in messages()[0]
    assert 'RECOVERY FAILED' in messages()[1]
    assert 'Recovery attempt: 2/9' in messages()[1]
