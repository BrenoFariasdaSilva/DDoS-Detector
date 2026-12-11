"""Durable acceptance and transport acknowledgements without real Telegram access."""

import asyncio
from copy import copy
from typing import Any

import pytest

import telegram_bot as transport
from utils import telegram_queue as queue


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    monkeypatch.setenv('TELEGRAM_API_KEY', '123456:fixture-not-a-live-token')
    monkeypatch.setenv('CHAT_ID', '123')
    from utils import oom_notifications

    monkeypatch.setattr(oom_notifications, '_kick_drainer', lambda *_: None)
    return transport.TelegramBot()


def test_public_async_api_accepts_durably_without_network(isolated, monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail('producer invoked network')

    async def initialize(_self):
        return None

    monkeypatch.setattr(transport.Bot, 'initialize', initialize)
    monkeypatch.setattr(transport.Bot, 'send_message', forbidden)
    asyncio.run(isolated.send_messages(['hello']))
    path, _ = transport.resolve_telegram_queue_paths(isolated)
    records = queue.read_queue(path)
    assert len(records) == 1 and records[0]['messages'] == ['hello']


def test_missing_configuration_never_acknowledges_transport(monkeypatch):
    bot = transport.TelegramBot.__new__(transport.TelegramBot)
    bot.bot, bot.TELEGRAM_BOT_TOKEN, bot.CHAT_ID = None, None, None
    with pytest.raises(RuntimeError):
        transport.send_telegram_payload(bot, ['must survive'])


def test_transport_rejects_none_ack(isolated, monkeypatch):
    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def send_message(self, **_):
            return None

    isolated.bot = Client()
    monkeypatch.setattr(transport, 'Bot', lambda **_: Client())
    with pytest.raises(RuntimeError, match='acknowledgement'):
        transport.send_telegram_payload(isolated, ['hello'])


def test_parts_do_not_split_escaped_tokens_or_astral_characters():
    text = transport.escape_markdown_v2('😀\\!_' * 3000)
    parts = queue.message_parts([text])
    assert ''.join(p['text'] for p in parts) == text
    for part in parts:
        assert len(part['text'].encode('utf-16-le')) // 2 <= 4096
        trailing = len(part['text']) - len(part['text'].rstrip('\\'))
        assert trailing % 2 == 0


def test_transferred_events_are_not_dispatched_locally():
    assert queue.find_due_index([{'status': 'relay_accepted', 'next_attempt_at': 0}], 1) is None


@pytest.fixture
def api(isolated, monkeypatch):
    """Exercise the installed PTB/HTTPX stack against a loopback Bot API only."""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from urllib.parse import parse_qs

    class MockAPI(ThreadingHTTPServer):
        calls: list[dict[str, list[str]]]
        replies: list[Any]

    class Handler(BaseHTTPRequestHandler):
        server: MockAPI

        def log_message(self, *_):
            pass

        def do_POST(self):
            fields = parse_qs(self.rfile.read(int(self.headers['Content-Length'])).decode())
            if self.path.endswith('/getMe'):
                result = {'id': 123456, 'is_bot': True, 'first_name': 'Fixture', 'username': 'fixture_bot'}
                status, body = 200, {'ok': True, 'result': result}
            else:
                self.server.calls.append(fields)
                reply = self.server.replies.pop(0) if self.server.replies else None
                if callable(reply):
                    reply = reply(fields)
                if reply:
                    status, body = reply
                else:
                    status, body = 200, {
                        'ok': True,
                        'result': {
                            'message_id': len(self.server.calls),
                            'date': 1700000000,
                            'chat': {'id': int(fields['chat_id'][0]), 'type': 'private'},
                            'text': fields['text'][0],
                        },
                    }
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = MockAPI(('127.0.0.1', 0), Handler)
    server.calls, server.replies = [], []
    thread = Thread(target=server.serve_forever)
    thread.start()
    real_bot = transport.Bot
    monkeypatch.setattr(
        transport, 'Bot', lambda **kw: real_bot(**kw, base_url=f'http://127.0.0.1:{server.server_port}/bot')
    )
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def read_records(bot):
    return queue.read_queue(transport.resolve_telegram_queue_paths(bot)[0])


def test_real_ack_and_credential_log_redaction(api, isolated, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger='httpx'):
        ack = transport.send_telegram_payload(isolated, ['hello'])
    assert ack['message_id'] == 1 and ack['chat_id'] == 123
    assert 'HTTP Request:' in caplog.text
    assert isolated.TELEGRAM_BOT_TOKEN not in caplog.text
    assert '[redacted]' in caplog.text


def test_multipart_retry_does_not_resend_confirmed_part(api, isolated, monkeypatch):
    monkeypatch.setattr(transport, '_pacing_intervals', lambda _: (0, 0))
    api.replies[:] = [None, (503, {'ok': False, 'description': 'temporary failure'})]
    transport.enqueue_telegram_messages(isolated, ['a' * 5000], event_id='multipart')
    transport.drain_telegram_queue(isolated)
    item = read_records(isolated)[0]
    assert item['parts'][0]['status'] == 'confirmed'
    assert item['parts'][0]['acknowledgement']['message_id'] == 1
    assert item['parts'][1]['status'] == 'pending'
    path, lock = transport.resolve_telegram_queue_paths(isolated)
    with queue.locked(lock):
        item['next_attempt_at'] = 0
        queue.write_queue(path, [item])
    transport.drain_telegram_queue(isolated)
    receipt = read_records(isolated)[0]
    assert receipt['status'] == 'delivered'
    assert [len(c['text'][0]) for c in api.calls] == [4096, 904, 904]
    assert len(receipt['parts']) == 2


def test_real_rate_limit_shared_across_default_destinations(api, isolated, monkeypatch):
    from datetime import timedelta
    import time

    monkeypatch.setenv('PTB_TIMEDELTA', 'true')
    api.replies[:] = [
        (429, {'ok': False, 'error_code': 429, 'description': 'Too Many Requests', 'parameters': {'retry_after': 3601}})
    ]
    transport.enqueue_telegram_messages(isolated, ['limited'], event_id='limited')
    before = time.time()
    transport.drain_telegram_queue(isolated)
    other = copy(isolated)
    other.CHAT_ID = '456'
    transport.enqueue_telegram_messages(other, ['other destination'])
    due = transport.next_due_telegram_retry(other)
    assert due is not None and due >= before + 3601
    transport.drain_telegram_queue(other)
    assert len(api.calls) == 1
    assert transport.resolve_telegram_retry_delay(transport.RetryAfter(timedelta(seconds=4000)), 1) == 4000


def test_slow_http_does_not_block_durable_acceptance(api, isolated, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import statistics
    from threading import Event
    import time

    entered, release = Event(), Event()

    def blocked(_fields):
        entered.set()
        assert release.wait(5)

    api.replies[:] = [blocked]
    transport.enqueue_telegram_messages(isolated, ['slow'], event_id='slow')
    measurements = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        sending = pool.submit(transport.drain_telegram_queue, isolated)
        assert entered.wait(5)
        try:
            for number in range(20):
                start = time.perf_counter()
                transport.enqueue_telegram_messages(isolated, [f'queued-{number}'], event_id=f'event-{number}')
                measurements.append(time.perf_counter() - start)
            assert len(read_records(isolated)) == 21
        finally:
            release.set()
        sending.result(timeout=5)
    assert max(measurements) < 1, 'local acceptance blocked on the slow network request'
    print(
        {
            'events': 21,
            'accepted': 21,
            'api_confirmed_parts': len(api.calls),
            'enqueue_p50_ms': statistics.median(measurements) * 1000,
            'enqueue_p95_ms': sorted(measurements)[18] * 1000,
            'enqueue_max_ms': max(measurements) * 1000,
        }
    )


def test_cooldown_survives_ack_write_failure(api, isolated, monkeypatch):
    monkeypatch.setenv('PTB_TIMEDELTA', 'true')
    api.replies[:] = [(429, {'ok': False, 'description': 'Too Many Requests', 'parameters': {'retry_after': 7200}})]
    transport.enqueue_telegram_messages(isolated, ['limited'], event_id='limited')
    original = transport.write_telegram_queue
    path, _ = transport.resolve_telegram_queue_paths(isolated)

    def fail_deferred(target, records):
        if target == path and any(record.get('status') == 'deferred' for record in records):
            raise OSError('injected reconciliation failure')
        original(target, records)

    monkeypatch.setattr(transport, 'write_telegram_queue', fail_deferred)
    with pytest.raises(OSError, match='reconciliation'):
        transport.drain_telegram_queue(isolated)
    controls = queue.read_queue(queue.authority_paths(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID)[0])
    assert controls[0]['bot_not_before'] >= read_records(isolated)[0]['attempt_started_at'] + 7200
    assert read_records(isolated)[0]['status'] == 'sending'


def test_formatting_repair_preserves_literal_content(api, isolated, monkeypatch):
    monkeypatch.setattr(transport, '_pacing_intervals', lambda _: (0, 0))
    api.replies[:] = [(400, {'ok': False, 'description': "Bad Request: can't parse entities"})]
    message = transport.escape_markdown_v2('Code: `a_b` [x] 😀! \\')
    transport.enqueue_telegram_messages(isolated, [message], event_id='format')
    transport.drain_telegram_queue(isolated)
    assert read_records(isolated)[0]['status'] == 'delivered'
    assert api.calls[1]['text'] == ['Code: `a_b` [x] 😀! \\']
    assert 'parse_mode' not in api.calls[1]


@pytest.mark.parametrize('code,reason', [(401, 'Unauthorized'), (403, 'Forbidden'), (400, 'chat not found')])
def test_permanent_failure_retained_and_credentials_pause_bot(api, isolated, code, reason):
    api.replies[:] = [(code, {'ok': False, 'description': reason})]
    transport.enqueue_telegram_messages(isolated, ['rejected'], event_id='rejected')
    transport.drain_telegram_queue(isolated)
    item = read_records(isolated)[0]
    assert item['status'] == 'rejected' and item['attempts'] == 1
    assert item['messages'] == ['rejected']
    assert transport.next_due_telegram_retry(isolated) is None
    if code == 401:
        transport.enqueue_telegram_messages(isolated, ['later'], event_id='later')
        transport.drain_telegram_queue(isolated)
        assert len(api.calls) == 1
        assert transport.next_due_telegram_retry(isolated) is None


def test_recipient_mismatch_is_ambiguous_and_retained(api, isolated):
    api.replies[:] = [
        (
            200,
            {
                'ok': True,
                'result': {
                    'message_id': 99,
                    'date': 1700000000,
                    'chat': {'id': 456, 'type': 'private'},
                    'text': 'wrong chat',
                },
            },
        )
    ]
    transport.enqueue_telegram_messages(isolated, ['pending'], event_id='pending')
    transport.drain_telegram_queue(isolated)
    item = read_records(isolated)[0]
    assert item['status'] == 'deferred' and item['last_error'] == 'RuntimeError'
    assert item['ambiguous_attempts'] == 1
    assert item['parts'][0]['status'] == 'pending'


def test_bot_permit_prevents_overlap_across_default_chat_queues(isolated, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entered, release = Event(), Event()
    calls = []

    def blocked(*args):
        calls.append(args)
        entered.set()
        assert release.wait(5)
        return {'message_id': 1}

    monkeypatch.setattr(transport, 'send_telegram_payload', blocked)
    other = copy(isolated)
    other.CHAT_ID = '456'
    transport.enqueue_telegram_messages(isolated, ['first'], event_id='first')
    transport.enqueue_telegram_messages(other, ['other'], event_id='other')
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(transport.drain_telegram_queue, isolated)
        assert entered.wait(5)
        try:
            second = pool.submit(transport.drain_telegram_queue, other)
            assert second.result(timeout=1) is False
            assert len(calls) == 1
        finally:
            release.set()
        first.result(timeout=5)


def test_sigkill_mid_multipart_retains_confirmed_part_and_ambiguous_attempt(api, isolated, tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    from threading import Event
    import time

    entered, release = Event(), Event()

    def blocked(_fields):
        entered.set()
        assert release.wait(10)

    api.replies[:] = [None, blocked]
    source = Path(transport.__file__).parent
    code = """
import telegram_bot as t
real=t.Bot
t.Bot=lambda **kw: real(**kw,base_url=__import__('os').environ['FIXTURE_API'])
t._pacing_intervals=lambda _: (0,0)
b=t.TelegramBot()
t.enqueue_telegram_messages(b,['a'*5000],event_id='crash')
t.drain_telegram_queue(b)
"""
    child = subprocess.Popen(
        [sys.executable, '-W', 'error', '-c', code],
        cwd=tmp_path,
        env={**os.environ, 'PYTHONPATH': str(source), 'FIXTURE_API': f'http://127.0.0.1:{api.server_port}/bot'},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert entered.wait(8)
        child.kill()
        child.communicate(timeout=5)
        assert child.returncode < 0
        item = read_records(isolated)[0]
        assert item['parts'][0]['status'] == 'confirmed'
        assert item['parts'][1]['status'] == 'pending'
        assert item['status'] == 'sending' and item['attempts'] == 2
        # SIGKILL releases the kernel permit, but recovery must honor its persisted hold.
        calls = len(api.calls)
        transport.drain_telegram_queue(isolated)
        assert len(api.calls) == calls
        assert item['next_attempt_at'] > time.time()
    finally:
        release.set()
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=5)


def test_structured_acceptance_is_local_not_remote_confirmation(isolated):
    receipt = queue.accept(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID, ['accepted'], event_id='structured')
    repeated = queue.accept(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID, ['accepted'], event_id='structured')
    assert receipt.accepted and receipt.created and receipt.state == 'pending'
    assert receipt.item_id == repeated.item_id and repeated.created is False
    assert repeated.accepted and repeated.state == 'pending'


def test_relay_producer_namespace_cannot_retransfer_authority_queue(isolated, monkeypatch):
    local_path, _ = transport.resolve_telegram_queue_paths(isolated)
    transport.enqueue_telegram_messages(isolated, ['authority'], event_id='authority')
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_URL', 'https://relay.example.test:8443')
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_PRODUCER', 'host-a')
    producer_path, _ = transport.resolve_telegram_queue_paths(isolated)
    assert local_path != producer_path
    assert queue.read_queue(producer_path) == []
    transport.enqueue_telegram_messages(isolated, ['producer'], event_id='producer')
    assert queue.read_queue(local_path)[0]['event_id'] == 'authority'
    assert queue.read_queue(producer_path)[0]['event_id'] == 'producer'


def test_control_bot_is_separate_from_shared_outbound(isolated, monkeypatch):
    seen = []
    isolated._control_bot_token = '123457:control-fixture'
    isolated._inbound_listener_stop_event.set()

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    def factory(**kwargs):
        seen.append(kwargs['token'])
        return Client()

    async def discard(_):
        return True, None

    monkeypatch.setattr(transport, 'Bot', factory)
    monkeypatch.setattr(isolated, '_discard_pending_inbound_updates', discard)
    asyncio.run(isolated._poll_inbound_messages(1, 1))
    assert seen == ['123457:control-fixture']
    transport.enqueue_telegram_messages(isolated, ['outbound'])
    assert '123457:control-fixture' not in str(read_records(isolated))
    assert isolated.TELEGRAM_BOT_TOKEN not in isolated._safe_inbound_error(
        RuntimeError(isolated.TELEGRAM_BOT_TOKEN + ' ' + isolated._control_bot_token)
    )
    assert isolated._control_bot_token not in isolated._safe_inbound_error(RuntimeError(isolated._control_bot_token))


def test_new_work_wakes_waiting_worker_across_processes(isolated, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import os
    from pathlib import Path
    import subprocess
    import sys
    import time

    wakeup = queue.WorkerWakeup(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(wakeup.wait, 20)
            start = time.perf_counter()
            child = subprocess.run(
                [
                    sys.executable,
                    '-W',
                    'error',
                    '-c',
                    (
                        "from utils.telegram_queue import enqueue,notify_worker; "
                        "import os; t=os.environ['TELEGRAM_API_KEY']; c=os.environ['CHAT_ID']; "
                        "enqueue(t,c,['new eligible event']); notify_worker(t,c)"
                    ),
                ],
                cwd=tmp_path,
                env={**os.environ, 'PYTHONPATH': str(Path(transport.__file__).parent)},
                capture_output=True,
                text=True,
                timeout=5,
            )
            assert child.returncode == 0, child.stderr
            waiting.result(timeout=2)
            assert time.perf_counter() - start < 3
            assert len(read_records(isolated)) == 1
    finally:
        wakeup.close()


def test_detached_retry_finishes_after_original_producer_exits(api, isolated, tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys

    api.replies[:] = [(429, {'ok': False, 'description': 'Too Many Requests', 'parameters': {'retry_after': 1}})]
    transport.enqueue_telegram_messages(isolated, ['final event'], event_id='final')
    code = """
import os
import telegram_bot as t
from utils import oom_notifications as n
real=t.Bot
t.Bot=lambda **kw: real(**kw,base_url=os.environ['FIXTURE_API'])
n._drain_worker()
"""
    result = subprocess.run(
        [sys.executable, '-W', 'error', '-c', code],
        cwd=tmp_path,
        env={
            **os.environ,
            'PYTHONPATH': str(Path(transport.__file__).parent),
            'FIXTURE_API': f'http://127.0.0.1:{api.server_port}/bot',
            'PTB_TIMEDELTA': 'true',
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ''
    assert len(api.calls) == 2
    receipt = read_records(isolated)[0]
    assert receipt['status'] == 'delivered' and receipt['parts'][0]['acknowledgement']['message_id'] == 2
    assert transport.next_due_telegram_retry(isolated) is None


def test_private_read_does_not_chmod_an_already_private_readonly_secret(tmp_path, monkeypatch):
    import os
    from utils.telegram_relay import _private_text

    secret = tmp_path / 'secret'
    secret.write_text('a' * 64)
    secret.chmod(0o600)

    def readonly(*_):
        raise OSError('read-only filesystem')

    monkeypatch.setattr(os, 'fchmod', readonly)
    assert _private_text(str(secret)) == 'a' * 64


@pytest.mark.parametrize('value', ['0', '-1', 'nan', 'inf', 'text'])
def test_invalid_pacing_cannot_disable_provider_protection(monkeypatch, value):
    monkeypatch.setenv('DDOS_TELEGRAM_BOT_INTERVAL_SECONDS', value)
    with pytest.raises(ValueError):
        transport._pacing_intervals('123')


def test_configured_pacing_can_be_more_conservative(monkeypatch):
    monkeypatch.setenv('DDOS_TELEGRAM_BOT_INTERVAL_SECONDS', '0.1')
    monkeypatch.setenv('DDOS_TELEGRAM_CHAT_INTERVAL_SECONDS', '4')
    assert transport._pacing_intervals('-123') == (0.1, 4)


def test_process_thread_burst_has_no_missing_ids_or_duplicate_source_sequences(isolated, tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    import time

    code = """
import os
from concurrent.futures import ThreadPoolExecutor
from utils.telegram_queue import enqueue
producer=os.environ['FIXTURE_PRODUCER']
def produce(thread):
    for n in range(25):
        event=f'{producer}:{thread}:{n}'
        assert enqueue(os.environ['TELEGRAM_API_KEY'],os.environ['CHAT_ID'],[event],
                       event_id=event,stream_id=f'{producer}:{thread}')
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(produce,range(2)))
"""
    started = time.perf_counter()
    children = [
        subprocess.Popen(
            [sys.executable, '-W', 'error', '-c', code],
            cwd=tmp_path,
            env={**os.environ, 'PYTHONPATH': str(Path(transport.__file__).parent), 'FIXTURE_PRODUCER': str(producer)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for producer in range(4)
    ]
    try:
        for child in children:
            output, errors = child.communicate(timeout=30)
            assert child.returncode == 0, output + errors
            assert errors == ''
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate(timeout=5)
    records = read_records(isolated)
    expected = {f'{producer}:{thread}:{n}' for producer in range(4) for thread in range(2) for n in range(25)}
    assert {record['event_id'] for record in records} == expected
    assert len(records) == 200
    assert sorted(record['context']['source_sequence'] for record in records) == list(range(1, 201))
    print(
        {
            'burst_generated': 200,
            'locally_accepted': 200,
            'pending': 200,
            'unexpected_missing_ids': 0,
            'enqueue_events_per_second': 200 / (time.perf_counter() - started),
        }
    )


def test_alias_ack_paces_canonical_destination(api, isolated):
    import time

    api.replies[:] = [
        (
            200,
            {
                'ok': True,
                'result': {
                    'message_id': 77,
                    'date': 1700000000,
                    'chat': {'id': -123, 'type': 'supergroup', 'username': 'fixture'},
                    'text': 'alias',
                },
            },
        )
    ]
    transport.enqueue_telegram_messages(isolated, ['alias'], chat_id='@fixture', event_id='alias')
    before = time.time()
    transport.drain_telegram_queue(isolated)
    transport.enqueue_telegram_messages(isolated, ['canonical'], chat_id='-123', event_id='canonical')
    due = transport.next_due_telegram_retry(isolated)
    assert due is not None and due >= before + 3.1
    transport.drain_telegram_queue(isolated)
    assert len(api.calls) == 1
    assert read_records(isolated)[0]['parts'][0]['acknowledgement']['chat_id'] == -123


def test_unresolved_alias_cannot_bypass_known_destination_cooldown(isolated):
    transport.enqueue_telegram_messages(isolated, ['alias'], chat_id='@fixture', event_id='alias')
    authority, _ = queue.authority_paths(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID)
    queue.write_queue(authority, [{'bot_not_before': 0, 'chats': {'-123': 9999999999}}])
    assert transport.next_due_telegram_retry(isolated) == 9999999999
    assert transport._pacing_intervals('@fixture')[1] == 3.1


def test_stream_round_robin_prevents_large_burst_starvation(api, isolated, monkeypatch):
    monkeypatch.setattr(transport, '_pacing_intervals', lambda _: (0, 0))
    for index in range(4):
        transport.enqueue_telegram_messages(isolated, [f'stacking-{index}'], stream_id='stacking')
    transport.enqueue_telegram_messages(isolated, ['ga'], stream_id='ga')
    transport.enqueue_telegram_messages(isolated, ['hpo'], stream_id='hpo')
    transport.drain_telegram_queue(isolated)
    assert [call['text'][0] for call in api.calls] == [
        'stacking-0',
        'ga',
        'hpo',
        'stacking-1',
        'stacking-2',
        'stacking-3',
    ]
    assert len(read_records(isolated)) == 6
    assert all(record['status'] == 'delivered' for record in read_records(isolated))


def test_source_sequence_survives_confirmed_payload_compaction(isolated, monkeypatch):
    monkeypatch.setattr(transport, '_pacing_intervals', lambda _: (0, 0))
    monkeypatch.setattr(transport, 'send_telegram_payload', lambda *_: {'message_id': 1})
    first = queue.accept(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID, ['first'])
    assert read_records(isolated)[0]['context']['source_sequence'] == 1
    transport.drain_telegram_queue(isolated)
    assert len(read_records(isolated)) == 1 and read_records(isolated)[0]['status'] == 'delivered'
    assert 'messages' not in read_records(isolated)[0]
    second = queue.accept(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID, ['second'])
    assert first.item_id != second.item_id
    assert read_records(isolated)[-1]['context']['source_sequence'] == 2


@pytest.mark.parametrize(
    'invalid',
    [
        {'messages': []},
        {'messages': ['valid'], 'stream_id': []},
        {'messages': ['valid'], 'parts': []},
        {'messages': ['valid'], 'schema_version': 999},
        {'messages': ['valid'], 'attempts': 'invalid'},
        {'messages': ['valid'], 'status': 'unknown'},
    ],
)
def test_poisoned_pending_record_is_retained_without_starving_healthy_stream(isolated, monkeypatch, invalid):
    path, _ = transport.resolve_telegram_queue_paths(isolated)
    poison = {'item_id': 'poison', 'next_attempt_at': 0, **invalid}
    queue.write_queue(path, [poison])
    transport.enqueue_telegram_messages(isolated, ['healthy'], event_id='healthy', stream_id='healthy')
    calls = []
    monkeypatch.setattr(transport, 'send_telegram_payload', lambda _b, messages, _c: calls.extend(messages))
    monkeypatch.setattr(transport, '_pacing_intervals', lambda _: (0, 0))
    transport.drain_telegram_queue(isolated)
    records = read_records(isolated)
    assert calls == ['healthy']
    assert records[0]['item_id'] == 'poison' and records[0]['status'] == 'quarantined'
    assert records[0]['messages'] == invalid['messages']
    assert records[1]['status'] == 'delivered'


def test_standalone_default_is_safe_without_explicit_send(monkeypatch, capsys):
    import sys

    monkeypatch.setattr(sys, 'argv', ['telegram_bot.py'])

    def forbidden():
        pytest.fail('default CLI attempted credentials or real test delivery')

    monkeypatch.setattr(transport, 'TelegramBot', forbidden)
    asyncio.run(transport.main())
    assert '--send-test' in capsys.readouterr().out


def test_partial_relay_configuration_cannot_fall_back_to_local_authority(isolated, monkeypatch):
    from utils import telegram_relay

    local_path, _ = transport.resolve_telegram_queue_paths(isolated)
    transport.enqueue_telegram_messages(isolated, ['local authority'], event_id='local')
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_PRODUCER', 'host-a')
    monkeypatch.setenv('DDOS_TELEGRAM_RELAY_BOT', 'research')
    monkeypatch.delenv('DDOS_TELEGRAM_RELAY_URL', raising=False)
    transport.enqueue_telegram_messages(isolated, ['misconfigured producer'], event_id='producer')
    producer_path, _ = transport.resolve_telegram_queue_paths(isolated)
    calls = []
    monkeypatch.setattr(transport, 'send_telegram_payload', lambda *args: calls.append(args))
    transport.drain_telegram_queue(isolated)
    assert calls == []
    assert telegram_relay.relay_configured() is True
    assert local_path != producer_path
    assert queue.read_queue(local_path)[0]['event_id'] == 'local'
    assert queue.read_queue(producer_path)[0]['status'] == 'blocked'


def test_invalid_pacing_is_blocked_before_any_api_request(api, isolated, monkeypatch):
    monkeypatch.setenv('DDOS_TELEGRAM_BOT_INTERVAL_SECONDS', 'nan')
    transport.enqueue_telegram_messages(isolated, ['must not send'], event_id='invalid-pacing')
    transport.drain_telegram_queue(isolated)
    assert api.calls == []
    item = read_records(isolated)[0]
    assert item['status'] == 'blocked' and item['attempts'] == 0
    assert item['last_error'] == 'InvalidPacingConfiguration'


def test_group_pacing_error_does_not_block_valid_private_destination(api, isolated, monkeypatch):
    monkeypatch.setenv('DDOS_TELEGRAM_CHAT_INTERVAL_SECONDS', '2')
    transport.enqueue_telegram_messages(isolated, ['blocked group'], chat_id='-123', event_id='group')
    transport.enqueue_telegram_messages(isolated, ['healthy private'], chat_id='123', event_id='private')
    transport.drain_telegram_queue(isolated)
    assert [call['chat_id'][0] for call in api.calls] == ['123']
    assert [record['status'] for record in read_records(isolated)] == ['blocked', 'delivered']


def test_duplicate_acceptance_retries_failed_durability_barrier(isolated, monkeypatch):
    path, _ = transport.resolve_telegram_queue_paths(isolated)
    original = queue._sync_directory
    sync_attempts = []

    def unavailable(target):
        if str(target) == path:
            sync_attempts.append(target)
            raise OSError('directory synchronization unavailable')
        original(target)

    monkeypatch.setattr(queue, '_sync_directory', unavailable)
    with pytest.raises(OSError, match='synchronization'):
        queue.accept(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID, ['original'], event_id='durability')
    with pytest.raises(OSError, match='synchronization'):
        queue.accept(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID, ['original'], event_id='durability')
    assert len(sync_attempts) == 2
    monkeypatch.setattr(queue, '_sync_directory', original)
    receipt = queue.accept(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID, ['original'], event_id='durability')
    assert receipt.accepted and not receipt.created
    assert len(read_records(isolated)) == 1


def test_ordinary_delivery_retains_compact_confirmation_and_per_run_count(api, isolated):
    from utils.telegram_delivery import queue_status

    transport.enqueue_telegram_messages(isolated, ['ordinary completion'], stream_id='hpo:run-7')
    item_id = read_records(isolated)[0]['item_id']
    transport.drain_telegram_queue(isolated)
    status = queue_status(isolated.TELEGRAM_BOT_TOKEN, isolated.CHAT_ID)
    assert status['counts'] == {'delivered': 1}
    assert status['events'][0]['item_id'] == item_id
    assert status['events'][0]['run'] == 'hpo:run-7'
    assert status['events'][0]['parts'][0]['acknowledgement']['message_id'] == 1
    receipt = read_records(isolated)[0]
    assert 'messages' not in receipt and all('text' not in part for part in receipt['parts'])


@pytest.mark.parametrize('destination', ['', 0, False, 1.5])
def test_invalid_override_is_rejected_instead_of_routed_to_default(isolated, destination):
    with pytest.raises(ValueError, match='destination'):
        transport.enqueue_telegram_messages(isolated, ['wrong destination'], chat_id=destination)
    assert read_records(isolated) == []
