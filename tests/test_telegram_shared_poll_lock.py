"""Exercise account-wide polling ownership with private synthetic credentials."""

import os
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import Mock

import pytest

import telegram_bot
from utils import telegram_authority, telegram_poll_lock, telegram_queue

TOKEN = '100001:synthetic-private'
pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX polling locks')


@pytest.fixture(autouse=True)
def account(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith('DDOS_TELEGRAM_') or key == 'DDOS_NOTIFICATIONS_DISABLED':
            monkeypatch.delenv(key)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    monkeypatch.setenv('TELEGRAM_API_KEY', TOKEN)
    monkeypatch.setenv('CHAT_ID', '101')
    monkeypatch.setattr(telegram_poll_lock, '_account_home', lambda: tmp_path)
    monkeypatch.setattr(telegram_bot.tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.setattr(telegram_bot, 'Bot', Mock())


def test_process_exclusion_across_paths(tmp_path, monkeypatch):
    code = """
import sys
from pathlib import Path
from utils import telegram_poll_lock
telegram_poll_lock._account_home = lambda: Path(sys.argv[1])
with telegram_poll_lock.poll_lock('100001:synthetic-private') as owner:
    print('busy' if owner is None else 'acquired')
"""
    monkeypatch.setenv('HOME', str(tmp_path / 'other'))
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'alternate-state'))
    monkeypatch.setenv('TMPDIR', str(tmp_path / 'other-temp'))

    def attempt():
        return subprocess.check_output(
            [sys.executable, '-c', code, str(tmp_path)], cwd=Path(__file__).resolve().parents[1], text=True, timeout=15
        ).strip()

    with telegram_poll_lock.poll_lock(TOKEN) as owner:
        assert owner is not None
        assert attempt() == 'busy'
        with telegram_poll_lock.poll_lock('100002:independent') as other:
            assert other is not None
    assert attempt() == 'acquired'
    assert all(TOKEN not in str(p) for p in tmp_path.rglob('*'))


def test_relay_and_local_serialize_by_token_across_chats(tmp_path, monkeypatch):
    config = {
        'bots': {
            'shared': {'token_env': 'TELEGRAM_API_KEY', 'default_chat_id': '202', 'control_users': {'202': ['45']}}
        }
    }
    relay = telegram_authority.ControlAuthority(tmp_path / 'relay.sqlite', config)
    monkeypatch.setattr(relay, '_serve', lambda _bot, _token, _entry, stop: stop.wait(5))
    local = telegram_bot.TelegramBot()
    assert local._acquire_inbound_polling_lock()
    try:
        with pytest.raises(RuntimeError, match='already active'), relay.running():
            pytest.fail('relay started while local listener held token lock')
    finally:
        local._release_inbound_polling_lock()
    with relay.running():
        assert not local.start_inbound_listener()
    assert local._acquire_inbound_polling_lock()
    local._release_inbound_polling_lock()


def test_timed_stop_waits_for_actual_retirement_then_follower_retries(monkeypatch):
    owner = telegram_bot.TelegramBot()
    monkeypatch.setenv('CHAT_ID', '202')
    follower = telegram_bot.TelegramBot()
    started, release, acquired = threading.Event(), threading.Event(), threading.Event()

    async def poll(*_):
        started.set()
        release.wait(5)

    async def successor(*_):
        acquired.set()
        follower._inbound_listener_stop_event.wait(5)

    monkeypatch.setattr(owner, '_poll_inbound_messages', poll)
    monkeypatch.setattr(follower, '_poll_inbound_messages', successor)
    try:
        assert owner.start_inbound_listener()
        assert started.wait(3)
        worker = owner._inbound_listener_thread
        assert worker is not None
        owner.stop_inbound_listener(timeout_seconds=0)
        assert worker.is_alive()
        assert not follower.start_inbound_listener()
        assert not acquired.is_set()
        release.set()
        worker.join(3)
        assert not worker.is_alive()
        assert owner._inbound_locks is None
        follower._last_inbound_lock_attempt_time = -60
        follower.drain_inbound_messages()
        assert acquired.wait(3)
    finally:
        release.set()
        owner.stop_inbound_listener()
        follower.stop_inbound_listener()


@pytest.mark.parametrize('fault', ['start', 'listener', 'legacy'])
def test_errors_release_both_locks(monkeypatch, fault, capsys):
    local = telegram_bot.TelegramBot()
    local._initialize_inbound_bus_paths()

    def fail(*_):
        raise RuntimeError(TOKEN)

    async def failed_poll(*_):
        fail()

    if fault == 'legacy':
        assert local._inbound_lock_path is not None
        with telegram_queue.locked(local._inbound_lock_path):
            assert not local.start_inbound_listener()
    elif fault == 'start':
        monkeypatch.setattr(threading.Thread, 'start', fail)
        assert not local.start_inbound_listener()
    else:
        monkeypatch.setattr(local, '_poll_inbound_messages', failed_poll)
        assert local.start_inbound_listener()
        worker = local._inbound_listener_thread
        if worker is not None:
            worker.join(3)
    assert local._inbound_listener_thread is None
    assert local._inbound_locks is None
    assert local._acquire_inbound_polling_lock()
    local._release_inbound_polling_lock()
    captured = capsys.readouterr()
    assert TOKEN not in captured.out + captured.err


def test_unsafe_account_lock_fails_closed(tmp_path, capsys):
    target = tmp_path / 'external'
    target.mkdir()
    (tmp_path / '.ddos-detector-poll').symlink_to(target)
    assert not telegram_bot.TelegramBot().start_inbound_listener()
    assert not list(target.iterdir())
    assert 'Poll lock unavailable' in capsys.readouterr().err
