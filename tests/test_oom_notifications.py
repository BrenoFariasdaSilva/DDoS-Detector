"""Supervisor notices reuse the durable outbound queue without network waits."""

import io
import json
import re
import sys

import pytest

from utils import oom_notifications as notices
from utils import telegram_queue


@pytest.fixture
def provider(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    for key in (notices.CONTEXT_ENV, notices.START_REASON_ENV, notices.EXECUTION_ENV, 'TELEGRAM_API_KEY', 'CHAT_ID'):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / '.env').write_text('TELEGRAM_API_KEY=dummy\nCHAT_ID=1\n')
    launches = []
    monkeypatch.setattr(notices, '_kick_drainer', lambda *args: launches.append(args))
    monkeypatch.setattr(notices, '_local_ip', lambda: '192.0.2.1')
    return tmp_path, launches


def queued_messages():
    path, _ = telegram_queue.queue_paths('dummy', '1')
    return [
        re.sub(r'\\(.)', r'\1', record['messages'][0])
        for record in telegram_queue.read_queue(path)
        if record.get('messages')
    ]


def test_notifications_follow_oom_lifecycle_without_blocking_on_network(provider):
    _, launches = provider
    callback = notices.build_oom_notification_callback({'telegram': {'enabled': True}}, 'wgangp')
    assert callback is not None
    event = {
        'execution_id': 'run1',
        'attempt': 0,
        'max_attempts': 2,
        'child_pid': 123,
        'exit_status': 86,
        'evidence': 'typed_allocation_failure',
    }
    callback({**event, 'event': 'started'})
    assert launches == []
    callback({**event, 'event': 'confirmed_oom'})
    callback({**event, 'event': 'confirmed_oom'})
    callback({**event, 'event': 'restart_scheduled', 'next_attempt': 1, 'delay_seconds': 1})
    callback({**event, 'event': 'oom_restarted', 'attempt': 1, 'oom_attempt': 1, 'entry_ack': True})
    callback({**event, 'event': 'recovered', 'attempt': 1, 'oom_attempt': 1})
    callback.close()
    messages = queued_messages()
    assert len(messages) == 4
    for actual, expected in zip(
        messages, ['OOM DETECTED', 'OOM RESTART SCHEDULED', 'OOM RESTARTED', 'RECOVERY COMPLETED']
    ):
        assert expected in actual
        assert 'wgangp.py' in actual and 'run1' in actual
        assert 'TELEGRAM_API_KEY' not in actual
    assert 'Previous PID: 123' in messages[0]


def test_notifications_respect_disabled_setting_and_missing_credentials(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('TELEGRAM_API_KEY', raising=False)
    monkeypatch.delenv('CHAT_ID', raising=False)
    assert notices.build_oom_notification_callback({'telegram': {'enabled': False}}, 'rfe') is None
    assert notices.build_oom_notification_callback({}, 'rfe') is None
    (tmp_path / '.env').write_text('OTHER=1\n')
    assert notices.build_oom_notification_callback({}, 'rfe') is None
    monkeypatch.setenv('TELEGRAM_API_KEY', 'environment-only-test-token')
    monkeypatch.setenv('CHAT_ID', 'test-chat')
    (tmp_path / '.env').unlink()
    assert notices.build_oom_notification_callback({}, 'rfe') is not None


def test_boot_notices_share_sender_and_explicit_provider_without_oom_or_network(provider, monkeypatch):
    directory, launches = provider
    monkeypatch.setattr(notices.socket, 'gethostname', lambda: 'fixture-server')
    callback = notices.build_oom_notification_callback({'telegram': {'enabled': True}}, 'pca', str(directory))
    assert callback is not None
    event = {'event': 'boot_started', 'execution_id': 'run1', 'attempt': 1, 'max_attempts': 3}
    callback(event)
    callback(event)
    callback.close()
    messages = queued_messages()
    assert len(messages) == 1
    assert 'BOOT RECOVERY STARTED' in messages[0] and 'fixture' in messages[0]
    assert 'dummy' not in messages[0]
    assert all(args[0] == str(directory) for args in launches)


def test_outbound_worker_uses_existing_sender_without_polling(provider, monkeypatch):
    _, launches = provider
    monkeypatch.setattr(
        sys,
        'stdin',
        io.StringIO(
            json.dumps({'script': 'rfe', 'execution_id': 'run2', 'message': 'Recovered'})
            + '\n'
            + json.dumps({'script': 'rfe', 'execution_id': 'run2', 'message': 'Final'})
            + '\n'
        ),
    )
    notices._run_worker()
    messages = queued_messages()
    assert len(messages) == 2
    assert 'Recovered' in messages[0] and 'Final' in messages[1]
    assert all('run2' in message for message in messages)
    assert len(launches) == 2


def test_legacy_equal_text_without_event_ids_is_not_proven_duplicate(provider, monkeypatch):
    event = {'script': 'rfe', 'execution_id': 'run2', 'message': 'Restart scheduled'}
    monkeypatch.setattr(sys, 'stdin', io.StringIO((json.dumps(event) + '\n') * 2))
    notices._run_worker()
    assert len(queued_messages()) == 2


def test_checkout_routing_selected_before_worker_launch(provider, monkeypatch):
    """A recovery event from a direct launch must use the same producer namespace as its worker."""
    directory, _ = provider
    with (directory / '.env').open('a') as stream:
        stream.write('DDOS_TELEGRAM_RELAY_URL=https://relay.invalid\nDDOS_TELEGRAM_RELAY_PRODUCER=file\n')
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_PRODUCER', 'shell')
    seen = []

    def launch(cwd, credentials):
        env = telegram_queue.environment()
        seen.append((env['DDOS_TELEGRAM_RELAY_URL'], env['DDOS_TELEGRAM_RELAY_PRODUCER']))
        assert queued_messages()

    monkeypatch.setattr(notices, '_kick_drainer', launch)
    callback = notices.build_oom_notification_callback({}, 'stacking', str(directory))
    assert callback and callback({'event': 'confirmed_oom', 'execution_id': 'ABC'})
    assert seen == [('https://relay.invalid', 'shell')]
    assert not queued_messages()
