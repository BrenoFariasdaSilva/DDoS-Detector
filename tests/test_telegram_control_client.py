"""Exercise coordinator command handoff with isolated storage and no live credentials."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import threading

import pytest

import telegram_bot
from utils import oom_notifications, telegram_queue, telegram_relay
from utils.telegram_control_client import SharedControl


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Remove inherited routing and forbid all external calls, including detached workers."""
    monkeypatch.chdir(tmp_path)
    for key in tuple(os.environ):
        if key.startswith('DDOS_TELEGRAM_'):
            monkeypatch.delenv(key)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    monkeypatch.setenv('TELEGRAM_API_KEY', '100:local-fixture')
    monkeypatch.setenv('CHAT_ID', '101')
    monkeypatch.setattr(telegram_bot, 'EXECUTION_ID', 'ABC')
    monkeypatch.setattr(oom_notifications, '_kick_drainer', lambda *_: None)
    monkeypatch.setattr(telegram_relay, '_open_request', lambda *_: pytest.fail('network attempted'))
    monkeypatch.setattr(
        telegram_bot.TelegramBot, '_acquire_inbound_polling_lock', lambda *_: pytest.fail('local poll attempted')
    )
    return telegram_bot.TelegramBot


@pytest.mark.parametrize('key', ['CONTROL_MODE', 'RELAY_URL', 'RELAY_BOT', 'RELAY_PRODUCER', 'RELAY_SECRET_FILE'])
def test_incomplete_routing_never_takes_over(client, monkeypatch, key):
    """Both implicit drain takeover and explicit startup fail closed."""
    name = 'DDOS_TELEGRAM_' + key
    monkeypatch.setenv(name, '')
    bot = client()
    assert not bot._local_control()
    assert bot.drain_inbound_messages() == []
    assert bot.start_inbound_listener() is (key != 'CONTROL_MODE')
    bot.stop_inbound_listener()
    monkeypatch.delenv(name)
    assert not bot.start_inbound_listener()
    assert bot.drain_inbound_messages() == []
    assert bot._inbound_listener_thread is None


def test_disabled_and_dedicated_control(client, monkeypatch):
    """Only explicit distinct dedicated credentials can select local control on a producer."""
    assert client()._local_control()
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_URL', 'https://localhost')
    monkeypatch.setenv('DDOS_TELEGRAM_CONTROL_API_KEY', '100:local-fixture')
    assert not client()._local_control()
    monkeypatch.setenv('DDOS_TELEGRAM_CONTROL_API_KEY', '200:dedicated-fixture')
    assert client()._local_control()
    monkeypatch.setenv('DDOS_TELEGRAM_CONTROL_MODE', 'shared')
    assert not client().start_inbound_listener()
    monkeypatch.delenv('TELEGRAM_API_KEY')
    assert not client().start_inbound_listener()


def test_callback_ambiguity_and_new_incarnation(client, monkeypatch):
    """A failed callback is neither acknowledged nor replayed on a fresh controller."""
    monkeypatch.setenv('DDOS_TELEGRAM_CONTROL_MODE', 'shared')
    attempted = threading.Event()
    second_pull = threading.Event()
    acknowledged = threading.Event()
    sessions: list[str] = []
    actions: list[str] = []

    def exchange(token, chat, request):
        action, session = request['action'], request['session']
        actions.append(action)
        if session not in sessions:
            sessions.append(session)
        message = None
        if action == 'pull':
            if attempted.is_set():
                second_pull.set()
            if not acknowledged.is_set():
                message = {'chat_id': 101, 'text': 'hello', 'update_id': len(sessions)}
        if action == 'ack':
            acknowledged.set()
        return {
            'status': 'finished' if action == 'finish' else 'active',
            'target': 'ABC@' + session,
            'message': message,
        }

    effects: list[int] = []

    def interrupted(message):
        effects.append(message['update_id'])
        attempted.set()
        raise RuntimeError('callback interrupted')

    monkeypatch.setattr(telegram_relay, 'control_exchange', exchange)
    bot = client()
    try:
        assert bot.start_inbound_listener(interrupted)
        assert bot.start_inbound_listener(interrupted)
        assert second_pull.wait(6)
    finally:
        bot.stop_inbound_listener()
    assert effects == [1] and 'ack' not in actions and actions[-1] == 'finish'
    try:
        assert bot.start_inbound_listener(lambda msg: effects.append(msg['update_id']))
        assert acknowledged.wait(6)
    finally:
        bot.stop_inbound_listener()
    assert len(sessions) == 2 and effects == [1, 2] and actions.count('ack') == 1
    path = Path(telegram_bot.resolve_telegram_queue_paths(bot)[0])
    assert len(telegram_queue.read_queue(str(path))) == 2
    with closing(sqlite3.connect(path.with_suffix('.control.sqlite3'))) as db:
        assert db.execute('SELECT session,state FROM deliveries ORDER BY update_id').fetchall() == [
            (sessions[0], 'dispatched'),
            (sessions[1], 'acknowledged'),
        ]


def test_reply_backpressure_and_lost_ack(client, monkeypatch):
    """Retry failed enqueue and ambiguous acknowledgement without reapplying the effect."""
    effects: list[dict] = []
    replies: list[str] = []
    acks: list[int] = []

    def reply(text, event):
        replies.append(event)
        return len(replies) > 1

    def exchange(token, chat, request):
        acks.append(request['update_id'])
        if len(acks) == 1:
            raise TimeoutError('lost response after commit')
        return {'target': 'ABC@' + request['session'], 'status': 'active'}

    monkeypatch.setattr(telegram_relay, 'control_exchange', exchange)
    control = SharedControl('100:local-fixture', '101', 'ABC', effects.append, reply)
    message = {'chat_id': 101, 'text': 'hello', 'update_id': 20}
    control._receive(message)
    with pytest.raises(ValueError, match='matching'):
        control.complete(dict(effects[0], _shared_session='wrong'), 'invalid')
    control.complete(effects[0], 'applied')
    with pytest.raises(RuntimeError, match='acceptance'):
        control._acknowledge()
    assert not acks
    with pytest.raises(TimeoutError):
        control._acknowledge()
    control._receive(message)
    control._acknowledge()
    control._receive(message)
    assert len(effects) == 1 and acks == [20, 20]
    assert replies == [f'control-{control.session}-20'] * 2


def test_inherited_lowercase_identity_matches_original_registry_key(client):
    """The wire representation must not change the recovered execution's registry key."""
    from functools import partial
    from types import SimpleNamespace

    from utils import runtime_registry, telegram_control
    from utils.stacking import runtime_recovery

    original = 'a01b' * 8
    control = SharedControl('100:local-fixture', '101', original, lambda message: None, lambda text, event: True)
    assert control.execution == original.upper()
    plan = runtime_registry.RuntimeCombinationRegistry()
    plan.register_tasks(original, [{'global_id': 7}])
    receipts: list[str] = []
    runtime = SimpleNamespace(
        TELEGRAM_BOT=SimpleNamespace(complete_inbound_message=lambda msg, reply: receipts.append(reply)),
        parse_skip_command=telegram_control.parse_skip_command,
        resolve_runtime_skip_command_target=partial(
            runtime_recovery.resolve_runtime_skip_command_target, registry=plan
        ),
        mark_feature_process_runtime_skip=runtime_recovery.mark_feature_process_runtime_skip,
        format_skip_ack=telegram_control.format_skip_ack,
        RUNTIME_COMBINATION_REGISTRY=plan,
        REGISTRY_SKIPPED=runtime_registry.SKIPPED,
        REGISTRY_COMPLETED=runtime_registry.COMPLETED,
        REGISTRY_FAILED=runtime_registry.FAILED,
        REGISTRY_STARTING=runtime_registry.STARTING,
        REGISTRY_ACTIVE=runtime_registry.ACTIVE,
    )
    flags = bytearray(8)
    message = {'_shared_session': control.session, 'text': f'skip execution={control.execution} combination=7'}
    runtime_recovery.handle_feature_process_runtime_skip_message(
        message, original, {'lock': threading.Lock(), 'flags': flags}, set(), _runtime=runtime
    )
    record = plan.get(original, 7)
    assert record and record['lifecycle_state'] == runtime_registry.SKIPPED
    assert flags[7] == 1 and len(receipts) == 1


@pytest.mark.parametrize('suspended', [True, False])
def test_stale_queue_after_suspend_or_fork(client, monkeypatch, suspended):
    """Neither public consumer may dispatch stale offers before the next heartbeat."""
    import time

    monkeypatch.setenv('DDOS_TELEGRAM_CONTROL_MODE', 'shared')
    bot = client()
    control = SharedControl('100:local-fixture', '101', 'ABC', bot.inbound_messages.put, lambda *_: True)
    bot._shared_control = control
    bot._inbound_listener_thread = threading.current_thread()
    bot._inbound_listener_owner_pid = os.getpid()
    control._heartbeat = (time.time(), time.monotonic())
    assert bot._inbound_ready()
    if suspended:
        control._heartbeat = (time.time() - 86401, time.monotonic())
    else:
        control._pid += 1
    bot.inbound_messages.put({'text': 'skip execution=ABC combination=3'})
    assert not bot.drain_inbound_messages()
    assert bot.get_inbound_message(timeout=0) is None


def _fast_stop(monkeypatch):
    """Exercise retries synchronously and fail if the client spins."""
    stop = threading.Event()
    waits = []

    def wait(delay):
        waits.append(delay)
        if len(waits) > 8:
            pytest.fail('control did not settle')
        return stop.is_set()

    monkeypatch.setattr(stop, 'wait', wait)
    return stop


@pytest.mark.parametrize('local', [False, True])
def test_peer_control_rejoins_clean_session(client, monkeypatch, local):
    """Renew a clean target after relay expiry or local expiry with a lost finish receipt."""
    monkeypatch.setenv('DDOS_TELEGRAM_PEER_GROUP', 'fixture')
    stop = _fast_stop(monkeypatch)
    requests = []
    replies = []
    delivered: list[dict] = []

    def reply(text, event):
        replies.append(event)
        if len(replies) == 2:
            stop.set()
        return True

    def exchange(token, chat, request):
        session = request['session']
        action = request['action']
        requests.append((session, action))
        status = 'active'
        message = None
        if action == 'finish':
            if session == old and requests.count((old, 'finish')) == 1:
                raise TimeoutError('lost finish response')
            status = 'finished'
        elif session == old and len(requests) == 2:
            status = 'finished'
            message = {'chat_id': 101, 'text': 'old offer', 'update_id': 20}
        return {'status': status, 'target': 'ABC@' + session, 'message': message}

    monkeypatch.setattr(telegram_relay, 'control_exchange', exchange)
    control = SharedControl('100:local-fixture', '101', 'ABC', delivered.append, reply)
    old = control.session
    if local:
        current = control.current
        monkeypatch.setattr(control, 'current', lambda: (not replies or control.session != old) and current())
    control.run(stop)
    new = control.session
    assert new != old
    expected = [(old, 'finish'), (old, 'finish')] if local else [(old, 'pull')]
    assert requests == [(old, 'pull'), *expected, (new, 'pull'), (new, 'finish')]
    assert replies == [f'control-{session}-registered' for session in (old, new)]
    assert not delivered


@pytest.mark.parametrize('completed', [False, True])
def test_expired_peer_with_pending_decision_never_rejoins(client, monkeypatch, completed):
    """An open delivery or a completed but unacknowledged effect requires reconciliation."""
    monkeypatch.setenv('DDOS_TELEGRAM_PEER_GROUP', 'fixture')
    received: list[dict] = []
    control = SharedControl('100:local-fixture', '101', 'ABC', received.append, lambda *_: True)
    old = control.session
    monkeypatch.setattr(control, '_record', lambda update_id, state: state)
    control._receive({'chat_id': 101, 'text': 'old offer', 'update_id': 1})
    if completed:
        control.complete(received[0], 'decision')
    control._heartbeat = (0, 0)
    monkeypatch.setattr(telegram_relay, 'control_exchange', lambda *_: pytest.fail('expired decision exchanged'))
    control.run(_fast_stop(monkeypatch))
    assert control.session == old and control._pending == 1 and not control.current()


@pytest.mark.parametrize('shutdown', [False, True])
def test_inherited_peer_never_exchanges(client, monkeypatch, shutdown):
    """A child cannot acknowledge, renew or finish its parent's control session."""
    monkeypatch.setenv('DDOS_TELEGRAM_PEER_GROUP', 'fixture')
    control = SharedControl('100:local-fixture', '101', 'ABC', lambda *_: None, lambda *_: True)
    old = control.session
    control._pid += 1
    stop = _fast_stop(monkeypatch)
    if shutdown:
        stop.set()
    monkeypatch.setattr(telegram_relay, 'control_exchange', lambda *_: pytest.fail('inherited control exchanged'))
    control.run(stop)
    assert control.session == old


def test_static_control_preserves_expiry_behavior(client, monkeypatch):
    control = SharedControl('100:local-fixture', '101', 'ABC', lambda *_: None, lambda *_: True)
    old = control.session
    control._heartbeat = (0, 0)
    monkeypatch.setattr(telegram_relay, 'control_exchange', lambda *_: pytest.fail('static control exchanged'))
    control.run(_fast_stop(monkeypatch))
    assert control.session == old and not control.current()
