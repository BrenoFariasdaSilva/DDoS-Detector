"""Supervisor Telegram notices are isolated from retry timing and polling."""

import io
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from utils.oom_notifications import _run_worker, build_oom_notification_callback


def test_notifications_follow_oom_lifecycle_without_blocking_on_network(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / '.env').write_text('TELEGRAM_API_KEY=dummy\nCHAT_ID=1\n', encoding='utf-8')
    writes = []
    launches = []
    fake_stdin = SimpleNamespace(fileno=lambda: 42, close=lambda: None)
    fake_process = SimpleNamespace(stdin=fake_stdin, poll=lambda: None, wait=lambda: 0)

    def launch(*args, **kwargs):
        launches.append((args, kwargs))
        return fake_process

    def write(_fd, data):
        writes.append(json.loads(data))
        return len(data)

    with (
        patch('utils.oom_notifications.subprocess.Popen', side_effect=launch),
        patch('utils.oom_notifications.os.set_blocking'),
        patch('utils.oom_notifications.os.write', side_effect=write),
    ):
        callback = build_oom_notification_callback({'telegram': {'enabled': True}}, 'wgangp')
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
        callback({**event, 'event': 'restart_started', 'attempt': 1})
        callback({**event, 'event': 'recovered', 'attempt': 1})
        callback.close()
    assert len(launches) == 1
    assert len(writes) == 4
    assert all(item['script'] == 'wgangp' and item['execution_id'] == 'run1' for item in writes)
    assert all('TELEGRAM_API_KEY' not in item['message'] for item in writes)


def test_notifications_respect_disabled_setting_and_missing_credentials(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert build_oom_notification_callback({'telegram': {'enabled': False}}, 'rfe') is None
    assert build_oom_notification_callback({}, 'rfe') is None
    (tmp_path / '.env').write_text('OTHER=1\n', encoding='utf-8')
    with patch.dict('os.environ', {'TELEGRAM_API_KEY': '', 'CHAT_ID': ''}):
        assert build_oom_notification_callback({}, 'rfe') is None


def test_boot_notices_share_sender_and_explicit_provider_without_oom_or_network(tmp_path, monkeypatch):
    (tmp_path / '.env').write_text('TELEGRAM_API_KEY=dummy\nCHAT_ID=1\n', encoding='utf-8')
    writes = []
    fake_stdin = SimpleNamespace(fileno=lambda: 42, close=lambda: None)
    fake_process = SimpleNamespace(stdin=fake_stdin, poll=lambda: None, wait=lambda: 0)

    def write(_fd, data):
        writes.append(json.loads(data))
        return len(data)

    with (
        patch('utils.oom_notifications.subprocess.Popen', return_value=fake_process) as launch,
        patch('utils.oom_notifications.os.set_blocking'),
        patch('utils.oom_notifications.os.write', side_effect=write),
    ):
        callback = build_oom_notification_callback({'telegram': {'enabled': True}}, 'pca', str(tmp_path))
        assert callback is not None
        event = {'event': 'boot_started', 'execution_id': 'run1', 'attempt': 1, 'max_attempts': 3, 'host': 'host-id'}
        callback(event)
        callback(event)
        callback.close()
    assert len(writes) == 1
    assert writes[0]['recovery_kind'] == 'Boot'
    assert 'host-id' in writes[0]['message']
    assert 'dummy' not in json.dumps(writes)
    assert launch.call_args.kwargs['cwd'] == str(tmp_path)


def test_outbound_worker_uses_existing_sender_without_polling(monkeypatch):
    queued = []
    instances = []
    telegram = ModuleType('telegram_bot')

    def make_bot():
        instances.append(object())
        return instances[-1]

    setattr(telegram, 'TelegramBot', make_bot)
    setattr(telegram, 'enqueue_telegram_messages', lambda bot, messages: queued.append((bot, messages)))
    setattr(telegram, 'escape_markdown_v2', lambda message: message)
    setattr(telegram, 'strip_ansi', lambda message: message)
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
    fake_drainer = SimpleNamespace(poll=lambda: None, wait=lambda: 0)
    with (
        patch.dict(sys.modules, {'telegram_bot': telegram}),
        patch('utils.oom_notifications.subprocess.Popen', return_value=fake_drainer) as launch,
    ):
        _run_worker()
    assert len(instances) == 1
    assert len(queued) == 2
    assert all(bot is instances[0] for bot, _ in queued)
    assert 'Recovered' in queued[0][1][0]
    assert 'Final' in queued[1][1][0]
    launch.assert_called_once()
