"""Keep optional Telegram failures out of experiment control and recovery paths."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import telegram_bot as transport
from utils import boot_context
from utils import oom_notifications as notices
from utils import telegram_queue as queue
from utils.stacking import notification_coordinator as coordinator

DISABLED = 'DDOS_NOTIFICATIONS_DISABLED'
TOKEN = '123:synthetic'
CHAT = '123'


@pytest.fixture(autouse=True)
def private_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith('DDOS_TELEGRAM_') or name in {DISABLED, notices.CONTEXT_ENV, notices.EXECUTION_ENV}:
            monkeypatch.delenv(name)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    monkeypatch.setenv('TELEGRAM_API_KEY', TOKEN)
    monkeypatch.setenv('CHAT_ID', CHAT)
    monkeypatch.setattr(transport, 'Bot', Mock())


def test_disabled_run_cannot_fall_back_to_local_credentials(monkeypatch, tmp_path, capsys):
    (tmp_path / '.env').write_text('TELEGRAM_API_KEY=456:other\nCHAT_ID=123\n')
    monkeypatch.setenv(DISABLED, '1')
    load, notify, client = Mock(), Mock(), Mock()
    monkeypatch.setattr(transport, 'load_dotenv', load)
    monkeypatch.setattr(queue, 'notify_worker', notify)
    monkeypatch.setattr(transport, 'Bot', client)
    bot = transport.TelegramBot()
    load.assert_not_called()
    client.assert_not_called()
    assert not bot.start_inbound_listener()
    assert not bot._local_control()
    assert not bot.drain_inbound_messages()
    assert not transport.accept_telegram_message(bot, 'test')
    config = {'telegram': {'enabled': True}}
    notices.prepare_launch_notifications(config, 'stacking')
    assert notices._context()['telegram_enabled'] is False
    assert notices.build_oom_notification_callback(config, 'stacking') is None
    notices._kick_drainer(str(tmp_path), (TOKEN, CHAT))
    notify.assert_not_called()
    with queue.delivery_environment({'TELEGRAM_API_KEY': TOKEN, 'CHAT_ID': CHAT}):
        with pytest.raises(RuntimeError, match='disabled'):
            queue.accept(TOKEN, CHAT, ['test'])
    assert not list(tmp_path.rglob('*.jsonl'))
    assert 'Disabled for this run' in capsys.readouterr().err
    assert DISABLED in boot_context.ENVIRONMENT_KEYS
    assert boot_context.replay_environment({'environment': {DISABLED: '1'}}) == {DISABLED: '1'}


@pytest.mark.parametrize('stage', ['verify_filepath_exists', 'load_dotenv', 'Bot', '_resolve_control_mode'])
def test_bad_provider_or_client_is_inert_and_redacted(stage, monkeypatch, tmp_path, capsys):
    provider = tmp_path / '.env'
    provider.touch()
    target = transport.TelegramBot if stage == '_resolve_control_mode' else transport
    with monkeypatch.context() as patch:
        patch.setattr(target, stage, Mock(side_effect=ValueError('private credential')))
        bot = transport.TelegramBot(str(provider))
        assert bot.bot is bot.TELEGRAM_BOT_TOKEN is bot.CHAT_ID is None
        assert not bot.start_inbound_listener()
        assert not bot._local_control()
        assert not transport.accept_telegram_message(bot, 'test')
    output = capsys.readouterr()
    assert 'Continuing without messages or commands' in output.err
    assert 'private credential' not in output.out + output.err
    assert transport.TelegramBot().TELEGRAM_BOT_TOKEN == TOKEN


@pytest.mark.skipif(os.name != 'posix', reason='Requires POSIX queue locking')
def test_busy_writer_bounds_acceptance_and_dispatch_separately(monkeypatch, tmp_path, capsys):
    bot = transport.TelegramBot()
    path, lock = queue.queue_paths(TOKEN, CHAT)
    monkeypatch.setattr(queue, 'PRODUCER_LOCK_SECONDS', 0.02)
    spawn = Mock()
    monkeypatch.setattr(notices.subprocess, 'Popen', spawn)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with queue.locked(lock):
            assert not executor.submit(transport.accept_telegram_message, bot, 'test').result(timeout=2)
            assert queue.read_queue(path) == []
        assert 'TimeoutError' in capsys.readouterr().out
        with monkeypatch.context() as patch:
            patch.setattr(notices, '_kick_drainer', Mock())
            assert transport.accept_telegram_message(bot, 'test')
        with queue.locked(lock):
            executor.submit(notices._kick_drainer, str(tmp_path), (TOKEN, CHAT)).result(timeout=2)
    spawn.assert_not_called()
    assert 'Queued notices remain durable' in capsys.readouterr().err
    assert len(queue.read_queue(path)) == 1


@pytest.mark.parametrize('stage', ['build_feature_process_training_start_message', 'accept_telegram_message'])
def test_training_start_releases_worker_without_claiming_acceptance(stage, capsys):
    runtime = SimpleNamespace(
        TELEGRAM_BOT=object(),
        build_feature_process_training_start_message=Mock(return_value='test'),
        accept_telegram_message=Mock(),
    )
    getattr(runtime, stage).side_effect = RuntimeError('private credential')
    acknowledgement = SimpleNamespace(value=0, get_lock=nullcontext)
    accepted: set[int] = set()
    assert coordinator.send_feature_process_training_start_notification(
        {'global_id': 1, 'feature_set': 'full', 'progress': {'eta': 'unavailable'}},
        {1: {'feature_set': 'full'}},
        1,
        accepted,
        set(),
        {'full': acknowledgement},
        _runtime=runtime,
    )
    assert acknowledgement.value == 1 and not accepted
    warning = capsys.readouterr().err
    assert 'Training continues' in warning and 'private credential' not in warning
