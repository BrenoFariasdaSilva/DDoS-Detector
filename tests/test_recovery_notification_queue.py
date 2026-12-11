"""Exercise existing outbound storage without a real Telegram bot or credentials."""

import concurrent.futures
from datetime import timedelta
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils import telegram_queue

TOKEN = 'test-only-credential'
CHAT = 'fixture-chat'


@pytest.fixture(autouse=True)
def private_queue(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('DDOS_TELEGRAM_MIGRATE_LEGACY', '1')
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    monkeypatch.delenv('TELEGRAM_API_KEY', raising=False)
    monkeypatch.delenv('CHAT_ID', raising=False)
    monkeypatch.setattr(telegram_queue, '_host_identity', lambda: 'fixture-machine')
    monkeypatch.setattr(
        telegram_queue, '_legacy_paths', lambda *_: (str(tmp_path / 'old.jsonl'), str(tmp_path / 'old.lock'))
    )


@pytest.fixture
def transport(monkeypatch):
    module = importlib.import_module('telegram_bot')
    # These storage/concurrency fixtures mock transport; pacing is tested against a real mock API separately.
    monkeypatch.setattr(module, '_pacing_intervals', lambda _: (0.0, 0.0))
    monkeypatch.setattr(module.random.SystemRandom, 'uniform', lambda *_: 1.0)
    return module


@pytest.fixture
def bot():
    return SimpleNamespace(TELEGRAM_BOT_TOKEN=TOKEN, CHAT_ID=CHAT, bot=object())


def records():
    return telegram_queue.read_queue(telegram_queue.queue_paths(TOKEN, CHAT)[0])


def test_enqueue_is_private_persistent_and_contains_no_credentials(tmp_path):
    assert telegram_queue.enqueue(TOKEN, CHAT, ['[OOM DETECTED] ' + TOKEN], event_id='logical-event')
    path, lock = map(Path, telegram_queue.queue_paths(TOKEN, CHAT))
    assert path.is_relative_to(tmp_path / 'state')
    assert path.stat().st_mode & 0o777 == 0o600
    assert Path(lock).stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    content = path.read_text()
    assert TOKEN not in content
    assert CHAT not in content
    assert '[redacted]' in content
    assert telegram_queue.next_due(TOKEN, CHAT) == 0


def test_lightweight_enqueue_imports_no_telegram_transport(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            '-W',
            'error',
            '-c',
            (
                "import sys; from utils.telegram_queue import enqueue; "
                "assert 'telegram' not in sys.modules and 'telegram_bot' not in sys.modules; "
                "assert enqueue('subprocess-only-token', 'subprocess-only-chat', ['safe'], event_id='event')"
            ),
        ],
        cwd=tmp_path,
        env={**os.environ, 'PYTHONPATH': str(repo), 'TMPDIR': str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_event_is_deduplicated_after_delivery_and_reload(transport, bot, monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(transport, 'send_telegram_payload', lambda *_: sent.append(True))
    assert transport.enqueue_telegram_messages(bot, ['[RECOVERY COMPLETED]'], event_id='event')
    transport.drain_telegram_queue(bot)
    assert len(sent) == 1
    assert records()[0]['status'] == 'delivered'
    assert 'messages' not in records()[0]
    importlib.reload(telegram_queue)
    monkeypatch.setattr(telegram_queue, '_host_identity', lambda: 'fixture-machine')
    monkeypatch.setattr(
        telegram_queue, '_legacy_paths', lambda *_: (str(tmp_path / 'old.jsonl'), str(tmp_path / 'old.lock'))
    )
    assert not transport.enqueue_telegram_messages(bot, ['duplicate'], event_id='event')
    transport.drain_telegram_queue(bot)
    assert len(sent) == 1
    assert transport.next_due_telegram_retry(bot) is None


def test_non_event_messages_keep_legacy_removal_semantics(transport, bot, monkeypatch):
    monkeypatch.setattr(transport, 'send_telegram_payload', lambda *_: None)
    assert transport.enqueue_telegram_messages(bot, ['ordinary message'])
    transport.drain_telegram_queue(bot)
    assert len(records()) == 1 and records()[0]['status'] == 'delivered'
    assert 'messages' not in records()[0] and all('text' not in part for part in records()[0]['parts'])


def test_existing_sender_never_calls_network_on_scientific_thread(transport, bot, monkeypatch, tmp_path):
    from utils import oom_notifications

    never = Mock(side_effect=AssertionError('scientific thread attempted network delivery'))
    monkeypatch.setattr(transport, 'drain_telegram_queue', never)
    monkeypatch.setattr(transport, 'send_telegram_payload', never)
    kicked = []
    monkeypatch.setattr(oom_notifications, '_kick_drainer', lambda *args: kicked.append(args))
    monkeypatch.setattr(transport, 'TELEGRAM_DEVICE_INFO', 'fixture-host - Linux')
    monkeypatch.setattr(transport, 'RUNNING_CODE', 'pca.py')
    monkeypatch.setattr(transport, 'EXECUTION_ID', 'logical-id')
    assert transport.send_telegram_message(bot, 'Native checkpoint recovered') is None
    never.assert_not_called()
    assert kicked == [(str(tmp_path), (TOKEN, CHAT))]
    expected = transport.escape_markdown_v2(
        'fixture-host - Linux - pca.py - Execution ID: logical-id: Native checkpoint recovered'
    )
    assert records()[0]['messages'] == [expected]


def test_sender_retains_durable_message_if_background_launch_fails(transport, bot, monkeypatch, capsys):
    from utils import oom_notifications

    monkeypatch.setattr(oom_notifications, '_kick_drainer', Mock(side_effect=RuntimeError('spawn ' + TOKEN)))
    assert transport.send_telegram_message(bot, ['queued before spawn']) is None
    assert len(records()) == 1
    assert 'queued before spawn' in records()[0]['messages'][0]
    assert TOKEN not in capsys.readouterr().out


def test_sender_keeps_existing_disabled_condition(transport, bot, monkeypatch, tmp_path):
    from utils import oom_notifications

    kick = Mock(side_effect=AssertionError('disabled notification spawned a worker'))
    monkeypatch.setattr(oom_notifications, '_kick_drainer', kick)
    transport.send_telegram_message(bot, ['disabled'], condition=False)
    kick.assert_not_called()
    assert not list((tmp_path / 'state').rglob('*.jsonl'))


def test_sender_storage_failure_is_isolated_and_redacted(transport, bot, monkeypatch, capsys):
    from utils import oom_notifications

    monkeypatch.setattr(transport, 'enqueue_telegram_messages', Mock(side_effect=OSError('storage ' + TOKEN)))
    kick = Mock(side_effect=AssertionError('uncommitted message spawned a worker'))
    monkeypatch.setattr(oom_notifications, '_kick_drainer', kick)
    assert transport.send_telegram_message(bot, ['not persisted']) is None
    kick.assert_not_called()
    assert TOKEN not in capsys.readouterr().out


def test_blocked_network_does_not_hold_producer_lock(transport, bot, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    sent = []

    def network(_bot, messages, _chat):
        sent.extend(messages)
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(transport, 'send_telegram_payload', network)
    transport.enqueue_telegram_messages(bot, ['first'], event_id='first')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        draining = pool.submit(transport.drain_telegram_queue, bot)
        assert entered.wait(5)

        def append():
            result = transport.enqueue_telegram_messages(bot, ['second'], event_id='second')
            finished.set()
            return result

        producing = pool.submit(append)
        try:
            assert finished.wait(2), 'network delivery held the producer lock'
            assert producing.result() is True
        finally:
            release.set()
        draining.result(timeout=5)
    assert sent == ['first', 'second']
    assert len([r for r in records() if r.get('status') == 'delivered']) == 2


def test_only_one_network_consumer_can_deliver(transport, bot, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    sent = []

    def network(*_):
        sent.append(True)
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(transport, 'send_telegram_payload', network)
    transport.enqueue_telegram_messages(bot, ['one'], event_id='one')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(transport.drain_telegram_queue, bot)
        assert entered.wait(5)
        second = pool.submit(transport.drain_telegram_queue, bot)
        try:
            second.result(timeout=2)
        finally:
            release.set()
        first.result(timeout=5)
    assert sent == [True]


def test_multiprocess_producers_share_one_durable_event(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    code = (
        'from utils.telegram_queue import enqueue; '
        'enqueue(\'multiprocess-token\', \'multiprocess-chat\', [\'one logical notice\'], event_id=\'shared\')'
    )
    env = {**os.environ, 'PYTHONPATH': str(repo), 'TMPDIR': str(tmp_path)}
    children = [subprocess.Popen([sys.executable, '-W', 'error', '-c', code], cwd=tmp_path, env=env) for _ in range(8)]
    for child in children:
        assert child.wait(timeout=10) == 0
    paths = list((tmp_path / 'state').rglob('*.jsonl'))
    assert len(paths) == 1
    assert len(telegram_queue.read_queue(str(paths[0]))) == 1


def test_retry_after_persists_full_cooldown_without_sleep(transport, bot, monkeypatch):
    monkeypatch.setenv('PTB_TIMEDELTA', 'true')
    now = [100.0]
    monkeypatch.setattr(transport.time, 'time', lambda: now[0])
    monkeypatch.setattr(transport.time, 'sleep', Mock(side_effect=AssertionError('delivery must not sleep')))
    calls = []

    def network(*_):
        calls.append(True)
        raise transport.RetryAfter(timedelta(seconds=3600))

    monkeypatch.setattr(transport, 'send_telegram_payload', network)
    transport.enqueue_telegram_messages(bot, ['limited'], event_id='limited')
    transport.enqueue_telegram_messages(bot, ['later'], event_id='later')
    transport.drain_telegram_queue(bot)
    assert len(calls) == 1
    assert transport.next_due_telegram_retry(bot) == 3700
    transport.drain_telegram_queue(bot)
    assert len(calls) == 1
    now[0] = 3700
    monkeypatch.setattr(transport, 'send_telegram_payload', lambda *_: calls.append(True))
    transport.drain_telegram_queue(bot)
    assert len(calls) == 3
    assert transport.next_due_telegram_retry(bot) is None


def test_network_failure_retains_item_and_redacts_error(transport, bot, monkeypatch, capsys):
    monkeypatch.setattr(transport, 'send_telegram_payload', Mock(side_effect=RuntimeError('secret ' + TOKEN)))
    transport.enqueue_telegram_messages(bot, ['pending'], event_id='pending')
    transport.drain_telegram_queue(bot)
    item = records()[0]
    assert item['attempts'] == 1 and item['next_attempt_at'] > item['created_at']
    assert item['last_error'] == 'RuntimeError'
    assert TOKEN not in json.dumps(records())
    assert TOKEN not in capsys.readouterr().out


def test_retry_preserves_lifecycle_order_without_blocking_other_executions(transport, bot, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(transport.time, 'time', lambda: now[0])
    attempts = []
    delivered = []

    def network(_bot, messages, _chat):
        attempts.extend(messages)
        if messages == ['[OOM DETECTED]'] and now[0] == 100:
            raise RuntimeError('offline')
        delivered.extend(messages)

    monkeypatch.setattr(transport, 'send_telegram_payload', network)
    transport.enqueue_telegram_messages(bot, ['[OOM DETECTED]'], event_id='detected', stream_id='pca:original')
    transport.enqueue_telegram_messages(bot, ['[OOM RESTARTED]'], event_id='restarted', stream_id='pca:original')
    transport.enqueue_telegram_messages(bot, ['other execution'], event_id='other', stream_id='rfe:other')
    transport.drain_telegram_queue(bot)
    assert attempts == ['[OOM DETECTED]', 'other execution']
    assert delivered == ['other execution']
    assert transport.next_due_telegram_retry(bot) == 105
    now[0] = 105
    transport.drain_telegram_queue(bot)
    assert delivered == ['other execution', '[OOM DETECTED]', '[OOM RESTARTED]']
    assert transport.next_due_telegram_retry(bot) is None


def test_native_and_recovery_messages_share_canonical_stream(transport, bot, monkeypatch):
    from utils import notification_context, oom_notifications

    monkeypatch.setattr(transport, 'EXECUTION_ID', 'logical')
    monkeypatch.setattr(transport, 'RUNNING_CODE', 'extratrees.py')
    monkeypatch.setattr(oom_notifications, '_kick_drainer', lambda *_: None)
    expected = notification_context.notification_stream_id('extra_trees', 'logical')
    transport.enqueue_telegram_messages(bot, ['[OOM DETECTED]'], event_id='detected', stream_id=expected)
    transport.send_telegram_message(bot, ['native start'])
    assert [record['stream_id'] for record in records()] == [expected, expected]


def test_permanent_rejection_does_not_block_later_same_stream(transport, bot, monkeypatch):
    delivered = []

    def network(_bot, messages, _chat):
        if messages == ['rejected']:
            raise transport.BadRequest('invalid payload')
        delivered.extend(messages)

    monkeypatch.setattr(transport, 'send_telegram_payload', network)
    transport.enqueue_telegram_messages(bot, ['rejected'], event_id='rejected', stream_id='same')
    transport.enqueue_telegram_messages(bot, ['later'], event_id='later', stream_id='same')
    transport.drain_telegram_queue(bot)
    assert delivered == ['later']
    assert records()[0]['status'] == 'rejected'
    assert transport.next_due_telegram_retry(bot) is None


def test_legacy_unscoped_messages_preserve_due_item_selection(transport, bot, monkeypatch):
    monkeypatch.setattr(transport.time, 'time', lambda: 100.0)
    delivered = []

    def network(_bot, messages, _chat):
        if messages == ['temporarily offline']:
            raise RuntimeError('offline')
        delivered.extend(messages)

    monkeypatch.setattr(transport, 'send_telegram_payload', network)
    transport.enqueue_telegram_messages(bot, ['temporarily offline'])
    transport.enqueue_telegram_messages(bot, ['independent legacy message'])
    transport.drain_telegram_queue(bot)
    assert delivered == ['independent legacy message']
    assert transport.next_due_telegram_retry(bot) == 105


def test_permanent_rejection_remains_inspectable(transport, bot, monkeypatch, capsys):
    monkeypatch.setattr(transport, 'send_telegram_payload', Mock(side_effect=transport.BadRequest('bad ' + TOKEN)))
    transport.enqueue_telegram_messages(bot, ['rejected'], event_id='rejected')
    transport.drain_telegram_queue(bot)
    assert records()[0]['status'] == 'rejected'
    assert records()[0]['messages'] == ['rejected']
    assert transport.next_due_telegram_retry(bot) is None
    assert TOKEN not in capsys.readouterr().out
    assert not transport.enqueue_telegram_messages(bot, ['duplicate'], event_id='rejected')


def test_append_during_network_delivery_is_not_lost(transport, bot, monkeypatch):
    sent = []

    def network(_bot, messages, _chat):
        sent.extend(messages)
        if messages == ['original']:
            transport.enqueue_telegram_messages(bot, ['concurrent'], event_id='concurrent')

    monkeypatch.setattr(transport, 'send_telegram_payload', network)
    transport.enqueue_telegram_messages(bot, ['original'], event_id='original')
    transport.drain_telegram_queue(bot)
    assert sent == ['original', 'concurrent']


def test_corrupt_queue_is_reported_and_not_overwritten():
    path, _ = telegram_queue.queue_paths(TOKEN, CHAT)
    Path(path).write_text('{partial')
    with pytest.raises(ValueError, match='corrupt; original records preserved'):
        telegram_queue.enqueue(TOKEN, CHAT, ['new'], event_id='new')
    assert Path(path).read_text() == '{partial'


def test_symlink_queue_cannot_overwrite_unrelated_file(tmp_path):
    path, _ = telegram_queue.queue_paths(TOKEN, CHAT)
    other = tmp_path / 'unrelated'
    other.write_text('preserve')
    Path(path).symlink_to(other)
    with pytest.raises(OSError):
        telegram_queue.enqueue(TOKEN, CHAT, ['new'])
    assert other.read_text() == 'preserve'


def test_failed_replace_preserves_previous_queue_and_removes_temporary(monkeypatch):
    telegram_queue.enqueue(TOKEN, CHAT, ['previous'], event_id='previous')
    path, _ = telegram_queue.queue_paths(TOKEN, CHAT)
    previous = Path(path).read_bytes()
    monkeypatch.setattr(telegram_queue.os, 'replace', Mock(side_effect=OSError('injected failure')))
    with pytest.raises(OSError, match='injected failure'):
        telegram_queue.enqueue(TOKEN, CHAT, ['new'], event_id='new')
    assert Path(path).read_bytes() == previous
    assert not list(Path(path).parent.glob('*.tmp'))


def test_owned_legacy_pending_records_migrate_once(tmp_path):
    old = tmp_path / 'old.jsonl'
    old.write_text(json.dumps({'messages': ['legacy'], 'attempts': 2, 'next_attempt_at': 0}) + '\n')
    assert telegram_queue.enqueue(TOKEN, CHAT, ['current'], event_id='current')
    assert telegram_queue.read_queue(str(old)) == []
    assert [r['messages'] for r in records()] == [['legacy'], ['current']]
    assert not telegram_queue.enqueue(TOKEN, CHAT, ['duplicate'], event_id='current')
    assert len(records()) == 2


def test_legacy_network_lock_does_not_block_new_queue(tmp_path):
    old = tmp_path / 'old.jsonl'
    old.write_text(json.dumps({'messages': ['legacy']}) + '\n')
    with telegram_queue.locked(str(tmp_path / 'old.lock')):
        assert telegram_queue.enqueue(TOKEN, CHAT, ['new'], event_id='new')
    assert [r['messages'] for r in records()] == [['new']]
    assert telegram_queue.next_due(TOKEN, CHAT) == 0
    assert len(records()) == 2


def test_host_scopes_do_not_share_queue(monkeypatch):
    first = telegram_queue.queue_paths(TOKEN, CHAT)[0]
    monkeypatch.setattr(telegram_queue, '_host_identity', lambda: 'different-machine')
    assert telegram_queue.queue_paths(TOKEN, CHAT)[0] != first


def test_foreign_account_cannot_read_queue(monkeypatch):
    telegram_queue.enqueue(TOKEN, CHAT, ['owned'])
    path, _ = telegram_queue.queue_paths(TOKEN, CHAT)
    owner = os.getuid()
    monkeypatch.setattr(telegram_queue, '_uid', lambda: owner + 1)
    with pytest.raises(RuntimeError, match='not privately owned'):
        telegram_queue.read_queue(path)


def test_enqueue_synchronizes_file_and_directory(monkeypatch):
    import stat

    original = os.fsync
    synchronized = []

    def observe(descriptor):
        synchronized.append(os.fstat(descriptor).st_mode)
        original(descriptor)

    monkeypatch.setattr(telegram_queue.os, 'fsync', observe)
    telegram_queue.enqueue(TOKEN, CHAT, ['durable'], event_id='durable')
    assert any(stat.S_ISREG(mode) for mode in synchronized)
    assert any(stat.S_ISDIR(mode) for mode in synchronized)


def test_published_event_survives_directory_sync_failure(monkeypatch):
    queue_path, _ = telegram_queue.queue_paths(TOKEN, CHAT)
    original = telegram_queue._sync_directory

    def fail_queue_directory_sync(path):
        if str(path) == queue_path:
            raise OSError('directory sync unavailable')
        original(path)

    monkeypatch.setattr(telegram_queue, '_sync_directory', fail_queue_directory_sync)
    with pytest.raises(OSError, match='directory sync unavailable'):
        telegram_queue.enqueue(TOKEN, CHAT, ['published'], event_id='published')
    monkeypatch.setattr(telegram_queue, '_sync_directory', original)
    assert not telegram_queue.enqueue(TOKEN, CHAT, ['duplicate'], event_id='published')
    assert len(records()) == 1


def test_lost_delivery_ack_preserves_pending_record(transport, bot, monkeypatch):
    sent = []
    monkeypatch.setattr(transport, 'send_telegram_payload', lambda *_: sent.append(True))
    transport.enqueue_telegram_messages(bot, ['pending acknowledgement'], event_id='ack')
    original = transport.write_telegram_queue

    def lose_ack(path, items):
        if any(record.get('status') == 'delivered' for record in items):
            raise OSError('ack persistence failed')
        original(path, items)

    monkeypatch.setattr(transport, 'write_telegram_queue', lose_ack)
    with pytest.raises(OSError, match='ack persistence failed'):
        transport.drain_telegram_queue(bot)
    assert len(sent) == 1 and records()[0].get('status') != 'delivered'
    monkeypatch.setattr(transport, 'write_telegram_queue', original)
    recovered_at = records()[0]['next_attempt_at'] + 1
    monkeypatch.setattr(transport.time, 'time', lambda: recovered_at)
    transport.drain_telegram_queue(bot)
    assert len(sent) == 2
    assert records()[0]['status'] == 'delivered'


def test_relative_state_directory_is_rejected(monkeypatch):
    monkeypatch.setenv('XDG_STATE_HOME', 'relative')
    with pytest.raises(ValueError, match='absolute'):
        telegram_queue.enqueue(TOKEN, CHAT, ['new'])


def test_environment_only_credentials_use_existing_bot(transport, monkeypatch):
    monkeypatch.setenv('TELEGRAM_API_KEY', TOKEN)
    monkeypatch.setenv('CHAT_ID', CHAT)
    factory = Mock(return_value=object())
    monkeypatch.setattr(transport, 'Bot', factory)
    bot = transport.TelegramBot()
    factory.assert_called_once_with(token=TOKEN)
    assert bot.CHAT_ID == CHAT


def test_worker_claim_is_shared_across_inherited_descriptors(transport, bot, monkeypatch):
    monkeypatch.setattr(transport, 'send_telegram_payload', lambda *_: None)
    transport.enqueue_telegram_messages(bot, ['pending'], event_id='pending')
    with telegram_queue.worker_launch(TOKEN, CHAT) as lease:
        assert lease is not None
        child_descriptor = os.dup(lease.fileno())
    try:
        with telegram_queue.worker_launch(TOKEN, CHAT) as contender:
            assert contender is None
        assert telegram_queue.worker_next_due(TOKEN, CHAT, child_descriptor) == 0
        transport.drain_telegram_queue(bot)
        assert telegram_queue.worker_next_due(TOKEN, CHAT, child_descriptor) is None
    finally:
        try:
            os.close(child_descriptor)
        except OSError as error:
            assert error.errno == 9
    transport.enqueue_telegram_messages(bot, ['new'], event_id='new')
    with telegram_queue.worker_launch(TOKEN, CHAT) as replacement:
        assert replacement is not None


def test_real_child_handoff_closes_parent_lease_before_unlock(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    telegram_queue.enqueue(TOKEN, CHAT, ['pending'], event_id='pending')
    path, _ = telegram_queue.queue_paths(TOKEN, CHAT)
    code = (
        "import os; from utils import telegram_queue as q; q._host_identity=lambda:'fixture-machine'; "
        f"p,l=q.queue_paths({TOKEN!r},{CHAT!r}); "
        "assert q.acquire_lock(l,blocking=False) is None; print('parent-locked',flush=True); "
        f"assert q.worker_next_due({TOKEN!r},{CHAT!r},int(os.environ['LEASE_FD'])) is None; "
        "print('released',flush=True)"
    )
    with telegram_queue.worker_launch(TOKEN, CHAT) as lease:
        assert lease is not None
        telegram_queue.write_queue(path, [])
        child = subprocess.Popen(
            [sys.executable, '-W', 'error', '-c', code],
            cwd=tmp_path,
            env={**os.environ, 'PYTHONPATH': str(repo), 'LEASE_FD': str(lease.fileno())},
            pass_fds=(lease.fileno(),),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert child.stdout is not None
        assert child.stdout.readline().strip() == 'parent-locked'
    output, errors = child.communicate(timeout=10)
    assert child.returncode == 0, errors
    assert output.strip() == 'released'
    telegram_queue.enqueue(TOKEN, CHAT, ['replacement'], event_id='replacement')
    with telegram_queue.worker_launch(TOKEN, CHAT) as replacement:
        assert replacement is not None


def test_enqueue_racing_idle_exit_starts_replacement(monkeypatch):
    telegram_queue.enqueue(TOKEN, CHAT, ['old'], event_id='old')
    path, _ = telegram_queue.queue_paths(TOKEN, CHAT)
    with telegram_queue.worker_launch(TOKEN, CHAT) as lease:
        assert lease is not None
        child_descriptor = os.dup(lease.fileno())
        telegram_queue.write_queue(path, [])
    observed_empty = threading.Event()
    finish_empty_scan = threading.Event()
    producer_started = threading.Event()
    original = telegram_queue._pending_deadline

    def pause_empty_scan(items):
        deadline = original(items)
        if deadline is None and not observed_empty.is_set():
            observed_empty.set()
            assert finish_empty_scan.wait(5)
        return deadline

    monkeypatch.setattr(telegram_queue, '_pending_deadline', pause_empty_scan)

    def produce():
        producer_started.set()
        telegram_queue.enqueue(TOKEN, CHAT, ['new'], event_id='new')
        with telegram_queue.worker_launch(TOKEN, CHAT) as replacement:
            return replacement is not None

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        exiting = pool.submit(telegram_queue.worker_next_due, TOKEN, CHAT, child_descriptor)
        assert observed_empty.wait(5)
        producing = pool.submit(produce)
        assert producer_started.wait(5)
        finish_empty_scan.set()
        assert exiting.result(timeout=5) is None
        assert producing.result(timeout=5) is True


def test_worker_rejects_unrelated_descriptor_without_closing_it(tmp_path):
    telegram_queue.enqueue(TOKEN, CHAT, ['pending'])
    other = tmp_path / 'unrelated-file'
    other.write_text('preserve')
    with telegram_queue.worker_launch(TOKEN, CHAT) as lease:
        assert lease is not None
        child_descriptor = os.dup(lease.fileno())
    descriptor = os.open(other, os.O_RDONLY)
    try:
        with pytest.raises(ValueError, match='does not own this queue lease'):
            telegram_queue.worker_next_due(TOKEN, CHAT, descriptor)
        assert os.fstat(descriptor).st_ino == other.stat().st_ino
    finally:
        os.close(descriptor)
        telegram_queue.release_worker(TOKEN, CHAT, child_descriptor)


def test_empty_queue_does_not_spawn_worker():
    with telegram_queue.worker_launch(TOKEN, CHAT) as lease:
        assert lease is None


@pytest.mark.parametrize('deadline', [float('nan'), float('inf'), 'not-a-timestamp'])
def test_invalid_persisted_deadline_is_not_silently_discarded(deadline):
    path, _ = telegram_queue.queue_paths(TOKEN, CHAT)
    original = json.dumps({'messages': ['preserve'], 'next_attempt_at': deadline}) + '\n'
    Path(path).write_text(original)
    with pytest.raises(ValueError, match='corrupt; original records preserved'):
        telegram_queue.next_due(TOKEN, CHAT)
    assert Path(path).read_text() == original


def test_explicit_missing_provider_does_not_silently_change_source(transport, monkeypatch):
    monkeypatch.setenv('TELEGRAM_API_KEY', TOKEN)
    monkeypatch.setenv('CHAT_ID', CHAT)
    factory = Mock()
    monkeypatch.setattr(transport, 'Bot', factory)
    assert transport.TelegramBot(env_file='missing-private.env').bot is None
    factory.assert_not_called()


def test_explicit_provider_preserves_existing_environment_precedence(transport, monkeypatch, tmp_path):
    monkeypatch.setenv('TELEGRAM_API_KEY', TOKEN)
    monkeypatch.setenv('CHAT_ID', CHAT)
    provider = tmp_path / 'provider.env'
    provider.write_text('TELEGRAM_API_KEY=file-token\nCHAT_ID=file-chat\n')
    factory = Mock(return_value=object())
    monkeypatch.setattr(transport, 'Bot', factory)
    bot = transport.TelegramBot(env_file=provider)
    factory.assert_called_once_with(token=TOKEN)
    assert bot.CHAT_ID == CHAT
