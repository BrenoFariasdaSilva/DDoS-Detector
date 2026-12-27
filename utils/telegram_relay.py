"""Authenticated TLS handoff to one durable Telegram dispatch authority.

The relay acknowledges its own EXTRA-synchronous transaction, never Telegram
receipt. Retained event IDs make retransmission safe after a lost HTTP response.
Run exactly one authority for a bot; independent replicas are not failover peers.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import signal
import ssl
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from utils import telegram_peers, telegram_queue, telegram_setup
from utils.telegram_authority import ControlAuthority, producer_destinations, validate_control

MAX_REQUEST_BYTES = 1024 * 1024
IMMUTABLE_FIELDS = (
    'item_id',
    'event_id',
    'stream_id',
    'created_at',
    'pid',
    'messages',
    'chat_id',
    'context',
    'parse_mode',
    'created_local',
    'schema_version',
    'host',
)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _private_text(path: str) -> str:
    descriptor = telegram_queue._open_private(Path(path), os.O_RDONLY)
    with os.fdopen(descriptor, encoding='utf-8') as stream:
        return stream.read(MAX_REQUEST_BYTES + 1)


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 1024 or any(ord(char) < 32 for char in value):
        raise ValueError(f'invalid {field}')
    return value


def validate_event(value: Any) -> dict[str, Any]:
    """Validate untrusted handoff records before opening a storage transaction."""
    if not isinstance(value, dict) or set(value) != {'item_id', 'bot', 'chat_id', 'record'}:
        raise ValueError('invalid event schema')
    for field in ('item_id', 'bot', 'chat_id'):
        _identifier(value[field], field)
    record = value['record']
    if not isinstance(record, dict) or set(record) - set(IMMUTABLE_FIELDS):
        raise ValueError('invalid record schema')
    if record.get('item_id') != value['item_id']:
        raise ValueError('record identity mismatch')
    messages = record.get('messages')
    if not isinstance(messages, list) or not messages or not all(isinstance(part, str) for part in messages):
        raise ValueError('invalid messages')
    if len(_canonical(value).encode()) > MAX_REQUEST_BYTES:
        raise ValueError('event exceeds request limit')
    for field in ('stream_id', 'event_id', 'created_local', 'host'):
        if record.get(field) is not None:
            _identifier(record[field], field)
    if record.get('parse_mode', 'MarkdownV2') not in (None, 'MarkdownV2', 'Markdown', 'HTML'):
        raise ValueError('invalid parse mode')
    if record.get('schema_version', 1) not in (1, 2):
        raise ValueError('unsupported record schema version')
    if record.get('context') is not None and not isinstance(record['context'], dict):
        raise ValueError('invalid context')
    if 'created_at' in record:
        timestamp = record['created_at']
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError('invalid producer timestamp')
    for field in ('pid', 'schema_version'):
        if field in record and (type(record[field]) is not int or record[field] < 1):
            raise ValueError(f'invalid {field}')
    if record.get('chat_id') is not None:
        destination = record['chat_id']
        if type(destination) not in (int, str) or str(destination) != value['chat_id']:
            raise ValueError('record destination mismatch')
    return value


class RelayStore:
    """Private relay receipt journal; unconfirmed events and tombstones are retained."""

    def __init__(self, state_directory: str):
        directory = Path(state_directory)
        if not directory.is_absolute() or directory.resolve() != directory:
            raise ValueError('relay state directory must be an absolute path without symlinks')
        telegram_queue._private_directory(directory)
        self.path = directory / 'relay.sqlite3'
        descriptor = telegram_queue._open_private(self.path, os.O_CREAT | os.O_RDWR)
        os.close(descriptor)
        with closing(self._connect()) as connection:
            connection.executescript("""CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
                INSERT INTO schema_version SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM schema_version);
                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    producer TEXT NOT NULL, item_id TEXT NOT NULL, payload TEXT NOT NULL,
                    payload_hash TEXT NOT NULL, accepted_at REAL NOT NULL,
                    forwarded_at REAL, last_error TEXT,
                    UNIQUE(producer, item_id));""")
            if connection.execute('SELECT version FROM schema_version').fetchall() != [(1,)]:
                raise ValueError('unsupported relay schema version')
            connection.commit()
        telegram_queue._sync_directory(self.path)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=2)
        connection.execute('PRAGMA synchronous=EXTRA')
        connection.execute('PRAGMA busy_timeout=2000')
        return connection

    def accept(self, producer: str, event: dict[str, Any]) -> dict[str, Any]:
        """Commit before returning the stable ID and digest receipt; reject ID reuse."""
        _identifier(producer, 'producer')
        validate_event(event)
        digest = _digest(event)
        with closing(self._connect()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            existing = connection.execute(
                'SELECT payload_hash FROM events WHERE producer=? AND item_id=?', (producer, event['item_id'])
            ).fetchone()
            if existing and existing[0] != digest:
                raise ValueError('event ID reused with different payload')
            connection.execute(
                'INSERT OR IGNORE INTO events(producer,item_id,payload,payload_hash,accepted_at) VALUES (?,?,?,?,?)',
                (producer, event['item_id'], _canonical(event), digest, time.time()),
            )
        return {
            'version': 1,
            'producer': producer,
            'item_id': event['item_id'],
            'payload_hash': digest,
            'status': 'relay_accepted',
        }

    def pending(self) -> list[tuple[str, dict[str, Any]]]:
        """Read a bounded acceptance-order batch without keeping a transaction open."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT producer,payload FROM events WHERE forwarded_at IS NULL "
                "AND (last_error IS NULL OR last_error NOT LIKE 'blocked:%') ORDER BY sequence LIMIT 100"
            ).fetchall()
        return [(producer, json.loads(payload)) for producer, payload in rows]

    def forwarded(self, producer: str, item_id: str) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                'UPDATE events SET forwarded_at=?,last_error=NULL WHERE producer=? AND item_id=?',
                (time.time(), producer, item_id),
            )

    def failed(self, producer: str, item_id: str, error: Exception) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                'UPDATE events SET last_error=? WHERE producer=? AND item_id=?',
                (
                    ('blocked:' if isinstance(error, (ValueError, KeyError)) else 'deferred:') + type(error).__name__,
                    producer,
                    item_id,
                ),
            )

    def retry(self, producer: str, item_id: str) -> bool:
        with closing(self._connect()) as connection, connection:
            result = connection.execute(
                'UPDATE events SET last_error=NULL WHERE producer=? AND item_id=?', (producer, item_id)
            )
            return bool(result.rowcount)

    def event(self, producer: str, item_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                'SELECT payload FROM events WHERE producer=? AND item_id=?', (producer, item_id)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def status(self, producer: str, item_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                'SELECT payload_hash,accepted_at,forwarded_at,last_error FROM events WHERE producer=? AND item_id=?',
                (producer, item_id),
            ).fetchone()
        if row is None:
            return None
        return {
            'item_id': item_id,
            'producer': producer,
            'payload_hash': row[0],
            'accepted_at': row[1],
            'forwarded_at': row[2],
            'last_error': row[3],
            'status': 'authority_queued' if row[2] else 'relay_accepted',
        }


def _credentials(config: dict[str, Any], producer: str) -> tuple[str, dict[str, Any]]:
    entry = config['producers'].get(producer)
    if not isinstance(entry, dict):
        raise PermissionError('unauthorized producer')
    secret = telegram_queue.environment().get(entry.get('secret_env', ''), '')
    if len(secret) < 32:
        raise ValueError('relay producer secret must contain at least 32 characters')
    return secret, entry


def validate_config(config: Any) -> dict[str, Any]:
    """Resolve only named private environment credentials; no tokens enter event records."""
    if not isinstance(config, dict) or set(config) - {'enrollment'} != {'bots', 'producers'}:
        raise ValueError('invalid relay configuration')
    if not isinstance(config['bots'], dict) or not config['bots'] or not isinstance(config['producers'], dict):
        raise ValueError('relay requires bots and producers')
    for alias, bot in config['bots'].items():
        _identifier(alias, 'bot alias')
        if not isinstance(bot, dict) or set(bot) - {'control_users'} != {'token_env', 'default_chat_id'}:
            raise ValueError('invalid relay bot configuration')
        if not telegram_queue.environment().get(bot['token_env']):
            raise ValueError('relay bot credential unavailable')
        _identifier(bot['default_chat_id'], 'default destination')
    secrets: set[str] = set()
    entries = list(config['producers'].items())
    if 'enrollment' in config:
        enrollment = config['enrollment']
        if not isinstance(enrollment, dict) or enrollment.get('secret_env') != telegram_setup.KEY:
            raise ValueError('invalid enrollment policy')
        if not re.fullmatch('[a-f0-9]{64}', telegram_queue.environment().get(telegram_setup.KEY, '')):
            raise ValueError('missing enrollment key')
        entries.append((None, enrollment))
    for producer, entry in entries:
        if producer is None:
            secret = telegram_queue.environment()[telegram_setup.KEY]
        else:
            _identifier(producer, 'producer')
            secret, entry = _credentials(config, producer)
        if secret in secrets:
            raise ValueError('each producer requires an independent secret')
        secrets.add(secret)
        if set(entry) != {'secret_env', 'destinations'} or not isinstance(entry['destinations'], dict):
            raise ValueError('invalid producer authorization')
        for alias, destinations in entry['destinations'].items():
            if alias not in config['bots'] or not isinstance(destinations, list) or not destinations:
                raise ValueError('invalid destination authorization')
            for destination in destinations:
                _identifier(destination, 'authorized destination')
    validate_control(config)
    return config


class BoundedTLSServer(ThreadingHTTPServer):
    """Bound simultaneous client requests, including incomplete TLS handshakes."""

    request_queue_size = 64
    daemon_threads = False
    block_on_close = True

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler], context: ssl.SSLContext):
        """Limit each private listener to 32 concurrent requests."""
        self.tls_context = context
        self.request_slots = threading.BoundedSemaphore(32)
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self.request_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.request_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.request_slots.release()

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(10)
        try:
            return self.tls_context.wrap_socket(connection, server_side=True, do_handshake_on_connect=False), address
        except BaseException:
            connection.close()
            raise


class RelayHTTPServer(BoundedTLSServer):
    """TLS-only restricted relay with bounded request size and socket lifetime."""

    def __init__(self, address: tuple[str, int], store: RelayStore, config: dict[str, Any], context: ssl.SSLContext):
        self.store = store
        self.config = validate_config(config)
        self.control = ControlAuthority(store.path, self.config)
        self.wake = threading.Event()
        self.next_warning = 0.0
        super().__init__(address, RelayHandler, context)

    def handle_error(self, request, client_address):
        """Keep malformed requests and disconnects out of credential-bearing tracebacks."""
        if time.monotonic() >= self.next_warning:
            self.next_warning = time.monotonic() + 60
            print('Telegram relay request failed. Check client connectivity and server storage.', flush=True)


class RelayHandler(BaseHTTPRequestHandler):
    server: RelayHTTPServer
    protocol_version = 'HTTP/1.0'

    def log_message(self, format: str, *args: Any) -> None:
        """Do not expose authorization headers, payloads, paths or credentials."""

    def _reply(self, code: int, payload: dict[str, Any]) -> None:
        body = _canonical(payload).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _producer(self) -> str:
        producer = self.headers.get('X-Producer-ID', '')
        config = self.server.config
        supplied = self.headers.get('Authorization', '')
        if producer not in config['producers'] and 'enrollment' in config:
            match = re.fullmatch(r'Bearer ([a-f0-9]{64})[.]([a-f0-9]{64})', supplied)
            if match and producer == telegram_setup.producer_id(match[1]):
                key = telegram_queue.environment().get(telegram_setup.KEY, '')
                if key and hmac.compare_digest(match[2], telegram_setup.proof(key, match[1])):
                    return producer
            raise PermissionError('unauthorized producer')
        secret, _ = _credentials(config, producer)
        if not hmac.compare_digest(supplied, 'Bearer ' + secret):
            raise PermissionError('unauthorized producer')
        return producer

    def do_POST(self) -> None:
        try:
            producer = self._producer()
            if self.path.startswith('/v1/events/') and self.path.endswith('/retry'):
                item_id = unquote(self.path[len('/v1/events/') : -len('/retry')])
                if self.headers.get('Content-Length', '0') != '0' or self.headers.get('Transfer-Encoding'):
                    raise ValueError('retry request must have no body')
                if not self.server.store.retry(producer, item_id):
                    self._reply(404, {'error': 'not found'})
                    return
                original = self.server.store.event(producer, item_id)
                recorded = self.server.store.status(producer, item_id)
                if original and recorded and recorded['forwarded_at']:
                    from utils.telegram_delivery import retry_queued

                    bot = self.server.config['bots'][original['bot']]
                    retry_queued(
                        telegram_queue.environment()[bot['token_env']],
                        bot['default_chat_id'],
                        authority_event_id(producer, item_id),
                    )
                self.server.wake.set()
                self._reply(200, {'item_id': item_id, 'status': 'retry_requested'})
                return
            if self.path not in ('/v1/events', '/v1/control') or self.headers.get('Transfer-Encoding'):
                self._reply(400, {'error': 'invalid request'})
                return
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= MAX_REQUEST_BYTES:
                self._reply(413, {'error': 'invalid request size'})
                return
            payload = json.loads(self.rfile.read(size))
            allowed = producer_destinations(self.server.config, producer)
            if self.path == '/v1/control':
                if not isinstance(payload, dict):
                    raise ValueError('invalid control request')
                alias = _identifier(payload.get('bot'), 'bot alias')
                chat = _identifier(payload.get('chat_id'), 'chat')
                if chat not in allowed.get(alias, []):
                    raise PermissionError('destination unauthorized')
                bot = self.server.config['bots'][alias]
                token = telegram_queue.environment()[bot['token_env']]
                proof = self.headers.get('X-Bot-Binding', '')
                if chat not in bot.get('control_users', {}) or not hmac.compare_digest(proof, _binding(token, payload)):
                    raise PermissionError('control unavailable')
                result = self.server.control.exchange(producer, payload)
                self._reply(200, {'request': _digest(payload), 'producer': producer, 'result': result})
                return
            event = validate_event(payload)
            if event['chat_id'] not in allowed.get(event['bot'], []):
                raise PermissionError('destination unauthorized')
            receipt = self.server.store.accept(producer, event)
            self.server.wake.set()
            self._reply(200, receipt)
        except PermissionError:
            self._reply(403, {'error': 'unauthorized'})
        except (ValueError, UnicodeError, TypeError):
            self._reply(409, {'error': 'invalid event or conflicting identity'})
        except (OSError, sqlite3.Error):
            self._reply(503, {'error': 'durable storage unavailable'})

    def do_GET(self) -> None:
        try:
            producer = self._producer()
            prefix = '/v1/events/'
            if not self.path.startswith(prefix):
                self._reply(404, {'error': 'not found'})
                return
            item_id = unquote(self.path[len(prefix) :])
            status = delivery_status(self.server.store, self.server.config, producer, item_id)
            self._reply(200 if status else 404, status or {'error': 'not found'})
        except PermissionError:
            self._reply(403, {'error': 'unauthorized'})
        except (ValueError, OSError, sqlite3.Error):
            self._reply(503, {'error': 'status unavailable'})


def delivery_status(store: RelayStore, config: dict[str, Any], producer: str, item_id: str) -> dict[str, Any] | None:
    """Reconcile relay acceptance with retained authority part acknowledgements."""
    status = store.status(producer, item_id)
    event = store.event(producer, item_id)
    if status is None or event is None:
        return status
    if not status['forwarded_at']:
        if str(status.get('last_error', '')).startswith('blocked:'):
            status['status'] = 'bridge_blocked'
        elif status.get('last_error'):
            status['status'] = 'bridge_deferred'
        return status
    bot = config['bots'].get(event['bot'])
    if bot is None:
        status.update(status='bridge_blocked', last_error='configured_bot_removed')
        return status
    path, lock_path = telegram_queue.queue_paths(telegram_queue.environment()[bot['token_env']], bot['default_chat_id'])
    with telegram_queue.locked(lock_path):
        record = next(
            (
                item
                for item in telegram_queue.read_queue(path)
                if item.get('event_id') == authority_event_id(producer, item_id)
            ),
            None,
        )
    if record is None:
        status.update(status='reconciliation_required', last_error='authority_record_missing')
        return status
    status.update(
        status=record.get('status', 'pending'),
        attempts=record.get('attempts', 0),
        next_attempt_at=record.get('next_attempt_at'),
        last_error=record.get('last_error'),
        ambiguous_attempts=record.get('ambiguous_attempts', 0),
        parts=[
            {'index': index, 'status': part.get('status'), 'acknowledgement': part.get('acknowledgement')}
            for index, part in enumerate(record.get('parts', []))
        ],
    )
    return status


def relay_configured() -> bool:
    return telegram_queue.relay_selected()


def _client_settings() -> tuple[str, str, str, ssl.SSLContext]:
    settings = telegram_peers.resolve(telegram_queue.environment())
    url = settings.get('DDOS_TELEGRAM_RELAY_URL', '').rstrip('/')
    parsed = urlsplit(url)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('relay URL must use authenticated HTTPS')
    if parsed.path or parsed.query or parsed.fragment:
        raise ValueError('relay URL must be an HTTPS origin')
    if telegram_setup.PORTABLE.intersection(telegram_queue.environment()):
        return url, *telegram_setup.portable_client(settings)
    producer = _identifier(telegram_queue.environment().get('DDOS_TELEGRAM_RELAY_PRODUCER'), 'producer')
    secret = _private_text(telegram_queue.environment()['DDOS_TELEGRAM_RELAY_SECRET_FILE']).strip()
    if len(secret) < 32:
        raise ValueError('relay secret must contain at least 32 characters')
    context = ssl.create_default_context(cafile=telegram_queue.environment().get('DDOS_TELEGRAM_RELAY_CA_FILE'))
    return url, producer, secret, context


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('relay redirects are not permitted')


def _open_request(request: Request, context: ssl.SSLContext):
    return build_opener(HTTPSHandler(context=context), _NoRedirect()).open(request, timeout=15)


def _binding(token: str, payload: dict[str, Any]) -> str:
    """Detect alias/token mismatches without sending a bot credential to the relay."""
    return hmac.new(token.encode(), _canonical(payload).encode(), hashlib.sha256).hexdigest()


def control_exchange(token: str, chat_id: str, request: dict[str, Any]) -> dict[str, Any]:
    """Exchange one command or receipt over authenticated TLS from the listener thread."""
    url, producer, secret, context = _client_settings()
    alias = _identifier(
        telegram_peers.resolve(telegram_queue.environment()).get('DDOS_TELEGRAM_RELAY_BOT'), 'bot alias'
    )
    payload = dict(request, bot=alias, chat_id=str(chat_id))
    operation = Request(
        url + '/v1/control',
        data=_canonical(payload).encode(),
        method='POST',
        headers={
            'Authorization': 'Bearer ' + secret,
            'X-Producer-ID': producer,
            'Content-Type': 'application/json',
            'X-Bot-Binding': _binding(token, payload),
        },
    )
    with _open_request(operation, context) as response:
        receipt = json.loads(response.read(MAX_REQUEST_BYTES + 1))
        if (
            response.status != 200
            or not isinstance(receipt, dict)
            or receipt.get('request') != _digest(payload)
            or receipt.get('producer') != producer
            or not isinstance(receipt.get('result'), dict)
        ):
            raise ValueError('control receipt mismatch')
        return receipt['result']


def submit_event(event: dict[str, Any]) -> dict[str, Any]:
    """Submit with verified TLS and require the exact durable receipt identity/digest."""
    validate_event(event)
    url, producer, secret, context = _client_settings()
    request = Request(
        url + '/v1/events',
        data=_canonical(event).encode(),
        method='POST',
        headers={'Authorization': 'Bearer ' + secret, 'X-Producer-ID': producer, 'Content-Type': 'application/json'},
    )
    with _open_request(request, context) as response:
        if response.status != 200:
            raise ValueError('relay did not acknowledge durable acceptance')
        receipt = json.loads(response.read(8193))
    expected = {
        'version': 1,
        'producer': producer,
        'item_id': event['item_id'],
        'payload_hash': _digest(event),
        'status': 'relay_accepted',
    }
    if receipt != expected:
        raise ValueError('relay receipt does not match submitted event')
    return receipt


def transfer_pending(token: str, chat_id: str) -> bool:
    """Transfer a bounded local batch without a producer lock during HTTP or backoff."""
    path, lock_path = telegram_queue.queue_paths(token, chat_id)
    try:
        alias = _identifier(
            telegram_peers.resolve(telegram_queue.environment()).get('DDOS_TELEGRAM_RELAY_BOT'), 'bot alias'
        )
    except ConnectionError:
        return False
    except ValueError:
        with telegram_queue.locked(lock_path):
            records = telegram_queue.read_queue(path)
            for _, record in telegram_queue._pending_heads(records):
                record.update(status='blocked', last_error='relay_configuration_incomplete')
            telegram_queue.write_queue(path, records)
        return False
    with telegram_queue.locked(lock_path):
        records = telegram_queue.read_queue(path)
        pending = [
            dict(record)
            for _, record in telegram_queue._pending_heads(records)
            if float(record.get('next_attempt_at', 0) or 0) <= time.time()
        ][:100]
    success = True
    for record in pending:
        immutable = {key: record[key] for key in IMMUTABLE_FIELDS if key in record}
        event = {
            'item_id': record['item_id'],
            'bot': alias,
            'chat_id': str(record.get('chat_id') if record.get('chat_id') is not None else chat_id),
            'record': immutable,
        }
        receipt = None
        failure = None
        blocked = False
        try:
            if isinstance(record.get('context'), dict) and record['context'].get('authority_handoff'):
                raise ValueError('authority outbox cannot be used as a producer outbox')
            receipt = submit_event(event)
        except (ValueError, KeyError, OSError) as error:
            success = False
            blocked = isinstance(error, (ValueError, KeyError))
            failure = 'relay_' + type(error).__name__
            if isinstance(error, HTTPError):
                blocked = error.code in {400, 401, 403, 404, 409, 413, 422}
                failure = f'relay_http_{error.code}'
                error.close()
            elif isinstance(error, URLError) and isinstance(error.reason, ssl.SSLCertVerificationError):
                blocked = True
                failure = 'relay_tls_verification_failed'
        with telegram_queue.locked(lock_path):
            current = telegram_queue.read_queue(path)
            for target in current:
                if target.get('item_id') == record['item_id']:
                    if target.get('status') in {'relay_accepted', 'delivered'}:
                        if receipt is not None and target.get('relay_receipt') not in (None, receipt):
                            raise ValueError('persisted relay receipt conflicts with concurrent handoff')
                        continue  # A late failed transfer cannot undo another transfer's durable receipt.
                    if receipt is not None:
                        target.update(status='relay_accepted', relay_receipt=receipt, relay_accepted_at=time.time())
                        target.pop('last_error', None)
                    else:
                        attempts = int(target.get('attempts', 0)) + 1
                        delay = min(300, 5 * 2 ** min(attempts - 1, 6))
                        target.update(
                            attempts=attempts,
                            next_attempt_at=time.time() + delay,
                            last_error=failure,
                            status='blocked' if blocked else 'pending',
                        )
            telegram_queue.write_queue(path, current)
        if receipt is None and not blocked:
            break  # One unavailable relay must not produce a flood of connection attempts.
    return success


def authority_event_id(producer: str, item_id: str) -> str:
    return 'relay-' + hashlib.sha256(_canonical([producer, item_id]).encode()).hexdigest()


def forward_pending(store: RelayStore, config: dict[str, Any]) -> int:
    """Commit to the existing authority outbox before recording the bridge handoff."""
    from utils.oom_notifications import _kick_drainer

    count = 0
    for producer, event in store.pending():
        try:
            bot = config['bots'][event['bot']]
            token, chat = telegram_queue.environment()[bot['token_env']], bot['default_chat_id']
            record = event['record']
            stream = record.get('stream_id')
            telegram_queue.enqueue(
                token,
                chat,
                record['messages'],
                target_chat_id=event['chat_id'],
                event_id=authority_event_id(producer, event['item_id']),
                stream_id=f'{producer}:{stream}' if stream else None,
                parse_mode=record.get('parse_mode', 'MarkdownV2'),
                context={
                    'authority_handoff': True,
                    'producer': producer,
                    'original_item_id': event['item_id'],
                    'original': record.get('context'),
                    'original_created_at': record.get('created_at'),
                },
            )
            store.forwarded(producer, event['item_id'])
            _kick_drainer(os.getcwd(), (token, chat))
            count += 1
        except (ValueError, KeyError, OSError, RuntimeError) as error:
            store.failed(producer, event['item_id'], error)
    return count


def control_status(directory: Path) -> dict[str, Any]:
    """Read poll health and obligation counts without exposing messages or loading credentials."""
    from utils.telegram_delivery import _owned_process

    path = directory / 'relay.sqlite3'
    if path.resolve() != path or not path.is_file():
        raise ValueError('expected absolute relay state directory')
    active = _owned_process(str(path) + '.authority.lock')
    reports = []
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=2)) as db:
        db.execute('BEGIN')
        for bot, health, success, retry in db.execute('SELECT bot,health,last_success,retry_after FROM control_poll'):
            counts = dict(
                db.execute('SELECT state,count(*) FROM control_deliveries WHERE bot=? GROUP BY state', (bot,))
            )
            live, offline = db.execute(
                'SELECT count(*),count(CASE WHEN seen<? THEN 1 END) FROM control_runs WHERE bot=? AND finished IS NULL',
                (time.time() - 60, bot),
            ).fetchone()
            reports.append(
                dict(
                    bot=bot[:8],
                    health=health,
                    last_success=success,
                    retry_after=retry,
                    registered=live,
                    offline=offline,
                    deliveries=counts,
                )
            )
    return {'relay_running': active, 'pollers': reports}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    serve = subparsers.add_parser('serve', help='run one TLS relay and durable dispatch bridge')
    serve.add_argument('--state-dir', required=True)
    serve.add_argument('--config', required=True, help='private JSON authorization configuration')
    serve.add_argument('--host', default='127.0.0.1')
    serve.add_argument('--port', type=int, required=True)
    serve.add_argument('--cert', required=True)
    serve.add_argument('--key', required=True)
    inspect = subparsers.add_parser('status', help='read a relay receipt without sending Telegram messages')
    inspect.add_argument('item_id')
    health = subparsers.add_parser('control-status', help='inspect local pollers and command obligations')
    health.add_argument('--state-dir', type=Path, required=True)
    clear = subparsers.add_parser('clear-conflict', help='release one poller after verifying exclusive ownership')
    clear.add_argument('--state-dir', type=Path, required=True)
    clear.add_argument('--fingerprint', required=True)
    args = parser.parse_args(argv)
    if args.command == 'clear-conflict':
        path = args.state_dir / 'relay.sqlite3'
        if path.resolve() != path or not path.is_file():
            parser.error('expected existing private relay directory')
        telegram_queue._private_directory(path.parent)
        with telegram_queue.locked(str(path) + '.authority.lock', blocking=False) as lease:
            if lease is None:
                parser.error('stop the relay before clearing a conflict')
            with closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True)) as db, db:
                db.execute('PRAGMA synchronous=EXTRA')
                changed = db.execute(
                    "UPDATE control_poll SET health='starting' WHERE substr(bot,1,8)=?"
                    " AND health IN ('external poller','webhook')",
                    (args.fingerprint,),
                ).rowcount
                if changed != 1:
                    parser.error('expected one conflicting bot fingerprint')
        return 0
    if args.command == 'control-status':
        try:
            report = control_status(args.state_dir)
        except (OSError, sqlite3.Error, ValueError):
            parser.error('cannot read control state. Check the directory, schema and storage')
        print(_canonical(report))
        healthy = (
            report['relay_running']
            and report['pollers']
            and all(
                row['health'] == 'ok' and time.time() - (row['last_success'] or 0) < 60 for row in report['pollers']
            )
        )
        return 0 if healthy else 1
    if args.command == 'status':
        url, producer, secret, context = _client_settings()
        request = Request(
            url + '/v1/events/' + quote(args.item_id, safe=''),
            headers={'Authorization': 'Bearer ' + secret, 'X-Producer-ID': producer},
        )
        with _open_request(request, context) as response:
            print(response.read(MAX_REQUEST_BYTES).decode())
        return 0
    if relay_configured():
        parser.error('authority must not also be configured as a remote producer')
    config = validate_config(json.loads(_private_text(args.config)))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(args.cert, args.key)
    store = RelayStore(args.state_dir)
    with telegram_queue.locked(str(store.path) + '.authority.lock', blocking=False) as owner:
        if owner is None:
            parser.error('this authority state directory already has an active relay')
        with RelayHTTPServer((args.host, args.port), store, config, context) as server, server.control.running():
            thread = threading.Thread(target=server.serve_forever, name='telegram-relay-http')
            thread.start()
            stop = threading.Event()

            def stopped(*_args):
                stop.set()
                server.wake.set()

            previous = {signum: signal.signal(signum, stopped) for signum in (signal.SIGTERM, signal.SIGINT)}
            try:
                while not stop.is_set():
                    server.wake.clear()
                    forward_pending(store, config)
                    # Reconcile detached-worker failure even when no producer submits another event.
                    from utils.oom_notifications import _kick_drainer

                    for bot in config['bots'].values():
                        _kick_drainer(
                            os.getcwd(), (telegram_queue.environment()[bot['token_env']], bot['default_chat_id'])
                        )
                    server.wake.wait(5)
            except KeyboardInterrupt:
                pass
            finally:
                server.shutdown()
                thread.join()
                for signum, handler in previous.items():
                    signal.signal(signum, handler)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
