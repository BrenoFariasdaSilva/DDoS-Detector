"""Private persistent storage for the framework's existing outbound Telegram queue.

Producers hold only the local mutation lock. Network consumers use a separate
lock and acknowledge stable item identities after delivery. Event receipts stop
repeat enqueueing; an API acknowledgement lost in a crash can still be retried.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import socket
import select
import stat
import sys
import tempfile
import time
from typing import Any, Iterator
import uuid
from datetime import datetime
from dataclasses import dataclass

from utils.notification_context import escape_markdown_v2

_fcntl: Any = importlib.import_module('fcntl') if os.name == 'posix' else None

_DELIVERY_ENVIRONMENT: ContextVar[Mapping[str, str] | None] = ContextVar('telegram_delivery_environment', default=None)


def environment() -> Mapping[str, str]:
    """Read delivery routing from this execution context without changing process globals."""
    scoped = _DELIVERY_ENVIRONMENT.get()
    return os.environ if scoped is None else scoped


@contextmanager
def delivery_environment(values: Mapping[str, str] | None) -> Iterator[None]:
    """Isolate one callback's private provider across concurrent recovery threads."""
    if values is None:
        yield
        return
    token = _DELIVERY_ENVIRONMENT.set(dict(values))
    try:
        yield
    finally:
        _DELIVERY_ENVIRONMENT.reset(token)


def notifications_disabled() -> bool:
    """A disabled experiment must never recover credentials through dotenv or a delivery scope."""
    return (
        os.environ.get('DDOS_NOTIFICATIONS_DISABLED') == '1' or environment().get('DDOS_NOTIFICATIONS_DISABLED') == '1'
    )


def _host_identity() -> str:
    for path in (Path('/etc/machine-id'), Path('/var/lib/dbus/machine-id')):
        try:
            value = path.read_text().strip()
            if value:
                return value
        except OSError:
            continue
    return socket.gethostname()


def _uid() -> int:
    if _fcntl is None:
        raise RuntimeError('durable Telegram queue requires POSIX file locks')
    return os.getuid()


def _private_directory(path: Path) -> None:
    missing = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    for directory in reversed(missing):
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            pass
        else:
            _sync_directory(directory)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != _uid():
        raise RuntimeError('Telegram queue directory is not privately owned')
    path.chmod(0o700)


def queue_paths(token: str, chat_id: str) -> tuple[str, str]:
    """Resolve the existing outbound queue in private host/account-scoped state."""
    if not token or not chat_id:
        raise ValueError('Telegram queue requires configured credentials')
    from utils import telegram_election, telegram_peers, telegram_setup

    if telegram_peers.PEER in environment():
        if not environment().get(telegram_setup.JOIN):
            raise ValueError('missing peer group key')
    elif telegram_election.MARKERS.intersection(environment()) and not telegram_setup.PORTABLE.issubset(environment()):
        raise ValueError('resolve first-start registration before accessing the producer queue')

    # Portable services and experiments must see one outbox even under different login environments.
    portable = bool(telegram_setup.PORTABLE.intersection(environment()))
    raw_root = None if portable else environment().get('XDG_STATE_HOME')
    root = Path(raw_root) if raw_root else Path(environment().get('HOME', str(Path.home()))) / '.local' / 'state'
    if not root.is_absolute():
        raise ValueError('Telegram state directory must be absolute')
    scope = hashlib.sha256(f'{_host_identity()}\0{_uid()}'.encode()).hexdigest()[:24]
    relay_url = environment().get(telegram_peers.PEER, environment().get('DDOS_TELEGRAM_RELAY_URL'))
    if relay_selected():
        producer = environment().get('DDOS_TELEGRAM_RELAY_PRODUCER', '')
        if portable:
            producer = telegram_setup.producer_id(telegram_setup.host_credential(environment()))
        producer_scope = f'{relay_url}\0{producer}'
        scope += '-producer-' + hashlib.sha256(producer_scope.encode()).hexdigest()[:16]
    directory = root / 'ddos-detector' / 'telegram' / scope
    for owned in (root / 'ddos-detector', root / 'ddos-detector' / 'telegram', directory):
        _private_directory(owned)
    digest = hashlib.sha256(f'{token}:{chat_id}'.encode('utf-8', errors='ignore')).hexdigest()[:24]
    return str(directory / f'{digest}.jsonl'), str(directory / f'{digest}.lock')


def relay_selected() -> bool:
    """Any routing setting selects producer mode, including incomplete configuration."""
    return any(
        name in environment()
        for name in (
            'DDOS_TELEGRAM_PEER_GROUP',
            'DDOS_TELEGRAM_REGISTRY',
            'DDOS_TELEGRAM_REGISTRY_BEARER',
            'DDOS_TELEGRAM_REGISTRY_CERT',
            'DDOS_TELEGRAM_AUTHORIZED_USERS',
            'DDOS_TELEGRAM_RELAY_CERT',
            'DDOS_TELEGRAM_RELAY_JOIN',
            'DDOS_TELEGRAM_CONTROL_MODE',
            'DDOS_TELEGRAM_RELAY_URL',
            'DDOS_TELEGRAM_RELAY_PRODUCER',
            'DDOS_TELEGRAM_RELAY_SECRET_FILE',
            'DDOS_TELEGRAM_RELAY_CA_FILE',
            'DDOS_TELEGRAM_RELAY_BOT',
        )
    )


def _open_private(path: str | Path, flags: int) -> int:
    descriptor = os.open(path, flags | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != _uid():
            raise RuntimeError('Telegram queue file is not privately owned')
        if stat.S_IMODE(info.st_mode) != 0o600:
            os.fchmod(descriptor, 0o600)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _sync_directory(path: str | Path) -> None:
    descriptor = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def acquire_lock(path: str, *, blocking: bool = True) -> Any:
    """Acquire a private queue or delivery lock; return None on a busy nonblocking lock."""
    _uid()
    descriptor = _open_private(path, os.O_RDWR | os.O_CREAT)
    stream = os.fdopen(descriptor, 'a+', encoding='utf-8')
    try:
        _fcntl.flock(stream.fileno(), _fcntl.LOCK_EX | (0 if blocking else _fcntl.LOCK_NB))
    except BlockingIOError:
        stream.close()
        return None
    except BaseException:
        stream.close()
        raise
    return stream


def release_lock(stream: Any) -> None:
    """Release a queue lock without leaking its descriptor."""
    if stream is None:
        return
    try:
        _fcntl.flock(stream.fileno(), _fcntl.LOCK_UN)
    finally:
        stream.close()


@contextmanager
def locked(path: str, *, blocking: bool = True) -> Iterator[Any]:
    """Bound ownership of one local mutation or independent delivery lock."""
    stream = acquire_lock(path, blocking=blocking)
    try:
        yield stream
    finally:
        release_lock(stream)


PRODUCER_LOCK_SECONDS = 1.0


@contextmanager
def _mutation_lock(path: str, bounded: bool) -> Iterator[None]:
    """Bound experiment waits without revoking a writer or weakening worker serialization."""
    if not bounded:
        with locked(path):
            yield
        return
    deadline = time.monotonic() + PRODUCER_LOCK_SECONDS
    while True:
        with locked(path, blocking=False) as lease:
            if lease is not None:
                yield
                return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Telegram queue writer busy')
        time.sleep(min(remaining, 0.01))


def read_queue(path: str) -> list[dict[str, Any]]:
    """Read queue records without discarding corrupt or partial persisted evidence."""
    try:
        descriptor = _open_private(path, os.O_RDONLY)
    except FileNotFoundError:
        return []
    try:
        with os.fdopen(descriptor, encoding='utf-8') as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        if not all(isinstance(record, dict) for record in records):
            raise ValueError('invalid record type')
        for record in records:
            if not math.isfinite(float(record.get('next_attempt_at', 0) or 0)):
                raise ValueError('invalid retry deadline')
    except (ValueError, UnicodeError) as error:
        raise ValueError('Telegram queue is corrupt; original records preserved') from error
    return records


def write_queue(path: str, records: list[dict[str, Any]]) -> None:
    """Atomically replace and synchronize queue records and their directory entry."""
    target = Path(path)
    if target.exists() or target.is_symlink():
        descriptor = _open_private(target, os.O_RDONLY)
        os.close(descriptor)
    temporary = target.with_name(f'.{target.name}.{uuid.uuid4().hex}.tmp')
    descriptor = _open_private(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=True, allow_nan=False, default=str) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        _sync_directory(target)
    finally:
        temporary.unlink(missing_ok=True)


def _legacy_paths(token: str, chat_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(f'{token}:{chat_id}'.encode('utf-8', errors='ignore')).hexdigest()[:24]
    prefix = Path(tempfile.gettempdir()) / f'ddos_detector_telegram_outbound_{digest}'
    return str(prefix.with_suffix('.jsonl')), str(prefix.with_suffix('.lock'))


def _migrate_legacy(path: str, token: str, chat_id: str) -> None:
    if environment().get('DDOS_TELEGRAM_MIGRATE_LEGACY') != '1':
        return
    legacy, legacy_lock = _legacy_paths(token, chat_id)
    try:
        info = Path(legacy).lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_uid != _uid():
        return
    try:
        lock_info = Path(legacy_lock).lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(lock_info.st_mode) or lock_info.st_uid != _uid():
            return
    try:
        with locked(legacy_lock, blocking=False) as lock:
            if lock is None:
                return
            original = read_queue(legacy)
            if not original:
                return
            # Migration is an explicit stopped-producer cutover; retain exact original bytes.
            archive = legacy + '.archive-' + uuid.uuid4().hex
            source = _open_private(legacy, os.O_RDONLY)
            target = _open_private(archive, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            with os.fdopen(source, 'rb') as reader, os.fdopen(target, 'wb') as writer:
                writer.write(reader.read())
                writer.flush()
                os.fsync(writer.fileno())
            _sync_directory(archive)
            for record in original:
                record.setdefault('item_id', 'legacy-' + uuid.uuid4().hex)
                if 'last_error' in record:
                    record['last_error'] = 'Legacy delivery failure; details omitted'
                if isinstance(record.get('messages'), list):
                    record['messages'] = [_redact(str(message), token) for message in record['messages']]
            write_queue(legacy, original)
            current = read_queue(path)
            seen = {record.get('item_id') for record in current}
            current.extend(record for record in original if record['item_id'] not in seen)
            write_queue(path, current)
            write_queue(legacy, [])
    except FileNotFoundError:
        return


def _redact(message: str, token: str) -> str:
    return message.replace(token, '[redacted]').replace(escape_markdown_v2(token), '[redacted]')


@dataclass(frozen=True)
class Acceptance:
    """Local durable commit receipt; this is never a Telegram delivery ACK."""

    accepted: bool
    item_id: str
    event_id: str | None
    created: bool
    state: str


def accept(
    token: str,
    chat_id: str,
    messages: list[str],
    *,
    target_chat_id: Any = None,
    event_id: str | None = None,
    stream_id: str | None = None,
    parse_mode: str | None = 'MarkdownV2',
    context: dict[str, Any] | None = None,
    bounded: bool = False,
) -> Acceptance:
    """Durably enqueue once per event ID without importing a bot or calling the network."""
    if notifications_disabled():
        raise RuntimeError('Telegram disabled for this run')
    if event_id is not None and (not isinstance(event_id, str) or not event_id or len(event_id) > 1024):
        raise ValueError('invalid Telegram lifecycle event identity')
    if stream_id is not None and (not isinstance(stream_id, str) or not stream_id or len(stream_id) > 1024):
        raise ValueError('invalid Telegram notification stream identity')
    if not isinstance(messages, list) or not all(isinstance(message, str) for message in messages):
        raise ValueError('Telegram messages must be a list of strings')
    validate_destination(target_chat_id)
    path, lock_path = queue_paths(token, chat_id)
    with _mutation_lock(lock_path, bounded):
        _migrate_legacy(path, token, chat_id)
        records = read_queue(path)
        existing = next(
            (record for record in records if event_id is not None and record.get('event_id') == event_id), None
        )
        if existing is not None:
            # A previous rename may be visible after its durability barrier failed.
            descriptor = _open_private(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            _sync_directory(path)
            return Acceptance(True, existing['item_id'], event_id, False, existing.get('status', 'pending'))
        item_id = uuid.uuid4().hex
        sequence_path = path + '.sequence'
        counters = read_queue(sequence_path)
        sequence = int(counters[0]['sequence']) + 1 if counters else 1
        write_queue(sequence_path, [{'sequence': sequence}])
        captured_context = {
            'script': Path(sys.argv[0]).name,
            'execution_id': environment().get('DDOS_DETECTOR_OOM_EXECUTION_ID'),
            'event_kind': 'notification',
            **(context or {}),
            'source_sequence': sequence,
        }
        cleaned = [_redact(message, token) for message in messages]
        # The relay carries producer metadata inside its original context.
        # Derive continuations from the redacted text, never from a new payload.
        source = captured_context.get('original') if captured_context.get('authority_handoff') else captured_context
        size = source.get('stacking_header_chars') if isinstance(source, dict) else None
        continuation = cleaned[0][:size] if cleaned and type(size) is int and 0 < size <= 1024 else ''
        records.append(
            {
                'item_id': item_id,
                'event_id': event_id,
                'stream_id': stream_id,
                'created_at': time.time(),
                'created_local': datetime.now().astimezone().isoformat(),
                'schema_version': 2,
                'host': socket.gethostname(),
                'context': captured_context,
                'pid': os.getpid(),
                'chat_id': target_chat_id,
                'messages': cleaned,
                'parse_mode': parse_mode,
                'parts': _message_parts(cleaned, parse_mode, continuation),
                'attempts': 0,
                'next_attempt_at': 0.0,
            }
        )
        write_queue(path, records)
    return Acceptance(True, item_id, event_id, True, 'pending')


def enqueue(
    token: str,
    chat_id: str,
    messages: list[str],
    *,
    target_chat_id: Any = None,
    event_id: str | None = None,
    stream_id: str | None = None,
    parse_mode: str | None = 'MarkdownV2',
    context: dict[str, Any] | None = None,
    bounded: bool = False,
) -> bool:
    """Compatibility adapter returning whether the durable event was newly inserted."""
    return accept(
        token,
        chat_id,
        messages,
        target_chat_id=target_chat_id,
        event_id=event_id,
        stream_id=stream_id,
        parse_mode=parse_mode,
        context=context,
        bounded=bounded,
    ).created


def message_parts(messages: list[str], parse_mode: str | None = 'MarkdownV2') -> list[dict[str, Any]]:
    """Split at Unicode and Markdown escape boundaries using a conservative UTF-16 budget.

    Producers supply literal escaped MarkdownV2. Rich markup that spans a split
    may be rejected by Telegram; the sender retains it for explicit repair.
    """
    return _message_parts(messages, parse_mode, '')


def _message_parts(messages: list[str], parse_mode: str | None, continuation: str) -> list[dict[str, Any]]:
    """Repeat a bounded producer header on each independently retried part."""
    text = '\n'.join(messages)
    prefix = ''
    prefix_units = len(continuation.encode('utf-16-le')) // 2
    parts = []
    start = index = units = 0
    while index < len(text):
        end = index + (2 if parse_mode == 'MarkdownV2' and text[index] == '\\' and index + 1 < len(text) else 1)
        cost = len(text[index:end].encode('utf-16-le')) // 2
        if units + cost > 4096:
            parts.append({'text': prefix + text[start:index], 'parse_mode': parse_mode, 'status': 'pending'})
            start, units, prefix = index, prefix_units, continuation
        units += cost
        index = end
    if start < len(text):
        parts.append({'text': prefix + text[start:], 'parse_mode': parse_mode, 'status': 'pending'})
    if not parts:
        raise ValueError('empty Telegram notification')
    return parts


def validate_pending_record(record: dict[str, Any]) -> None:
    """Reject unusable pending payloads without interpreting or dropping their content."""
    if record.get('status') in {'delivered', 'rejected', 'blocked', 'quarantined', 'relay_accepted', 'cooldown'}:
        return
    if record.get('status', 'pending') not in {'pending', 'deferred', 'sending'}:
        raise ValueError('unknown pending state')
    if record.get('schema_version', 1) not in (1, 2):
        raise ValueError('unsupported schema version')
    validate_destination(record.get('chat_id'))
    messages = record.get('messages')
    if not isinstance(messages, list) or not messages or not all(isinstance(text, str) for text in messages):
        raise ValueError('invalid message list')
    mode = record.get('parse_mode', 'MarkdownV2')
    if mode not in (None, 'MarkdownV2', 'Markdown', 'HTML'):
        raise ValueError('unsupported parse mode')
    stream = record.get('stream_id')
    if stream is not None and (not isinstance(stream, str) or not stream or len(stream) > 1024):
        raise ValueError('invalid stream identity')
    if type(record.get('attempts', 0)) is not int or record.get('attempts', 0) < 0:
        raise ValueError('invalid attempts')
    parts = record.get('parts')
    if parts is None:
        message_parts(messages, mode)
    elif (
        not isinstance(parts, list)
        or not parts
        or any(
            not isinstance(part, dict)
            or not isinstance(part.get('text'), str)
            or not part.get('text')
            or part.get('status') not in {'pending', 'confirmed'}
            or part.get('parse_mode', mode) not in (None, 'MarkdownV2', 'Markdown', 'HTML')
            for part in parts
        )
        or all(part.get('status') == 'confirmed' for part in parts)
    ):
        raise ValueError('invalid part state')


def validate_destination(destination: Any) -> None:
    """Only None selects the default; malformed overrides must never route elsewhere."""
    if destination is not None and (
        type(destination) not in (int, str) or not str(destination).strip() or str(destination) == '0'
    ):
        raise ValueError('invalid Telegram destination override')


def authority_paths(token: str, chat_id: str) -> tuple[str, str]:
    """Share one local send permit and cooldown across all destinations of a bot."""
    path, _ = queue_paths(token, chat_id)
    prefix = Path(path).parent / ('bot-' + hashlib.sha256(token.encode()).hexdigest()[:24])
    return str(prefix) + '.jsonl', str(prefix) + '.send.lock'


def notify_worker(token: str, chat_id: str) -> None:
    """Wake an existing local dispatcher without blocking a producer on a reader."""
    path = queue_paths(token, chat_id)[0] + '.wake'
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
    except (FileNotFoundError, OSError):
        return  # The durable queue remains the source of truth when no reader is running.
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISFIFO(info.st_mode) or info.st_uid != _uid():
            raise RuntimeError('Telegram wakeup path is not a privately owned FIFO')
        try:
            os.write(descriptor, b'1')
        except (BlockingIOError, BrokenPipeError):
            pass  # A full pipe already contains a wakeup.
    finally:
        os.close(descriptor)


class WorkerWakeup:
    """Private event-driven wakeup; queue deadlines still survive any lost signal."""

    def __init__(self, token: str, chat_id: str):
        path = queue_paths(token, chat_id)[0] + '.wake'
        try:
            os.mkfifo(path, mode=0o600)
            _sync_directory(path)
        except FileExistsError:
            pass
        self.descriptor = os.open(path, os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
        info = os.fstat(self.descriptor)
        if not stat.S_ISFIFO(info.st_mode) or info.st_uid != _uid():
            os.close(self.descriptor)
            raise RuntimeError('Telegram wakeup path is not a privately owned FIFO')
        os.fchmod(self.descriptor, 0o600)

    def wait(self, timeout: float) -> None:
        if select.select([self.descriptor], [], [], timeout)[0]:
            while True:
                try:
                    if not os.read(self.descriptor, 4096):
                        break
                except BlockingIOError:
                    break

    def close(self) -> None:
        os.close(self.descriptor)


def receipt(item: dict[str, Any]) -> dict[str, Any] | None:
    """Compact delivered payloads while retaining each event's inspectable API confirmation."""
    return {
        'item_id': item['item_id'],
        'event_id': item.get('event_id'),
        'stream_id': item.get('stream_id'),
        'status': 'delivered',
        'delivered_at': time.time(),
        'parts': [{key: value for key, value in part.items() if key != 'text'} for part in item.get('parts', [])],
        'created_at': item.get('created_at'),
        'created_local': item.get('created_local'),
        'schema_version': item.get('schema_version', 1),
        'pid': item.get('pid'),
        'chat_id': item.get('chat_id'),
        'attempts': item.get('attempts', 0),
        'ambiguous_attempts': item.get('ambiguous_attempts', 0),
        'last_error': item.get('last_error'),
        'context': item.get('context', {}),
        'host': item.get('host'),
    }


def next_due(token: str, chat_id: str) -> float | None:
    """Return the earliest pending deadline, excluding receipts and rejected records."""
    path, lock_path = queue_paths(token, chat_id)
    with locked(lock_path):
        _migrate_legacy(path, token, chat_id)
        records = read_queue(path)
    return effective_deadline(records, token, chat_id)


def effective_deadline(records: list[dict[str, Any]], token: str, chat_id: str) -> float | None:
    """Combine per-item deadlines with shared bot and destination pacing."""
    controls = read_queue(authority_paths(token, chat_id)[0])
    control = controls[0] if controls else {}
    if control.get('credential_blocked'):
        return None
    bot_due = float(control.get('bot_not_before', 0))
    chats = control.get('chats', {})
    deadlines = [
        max(
            float(record.get('next_attempt_at', 0) or 0),
            bot_due,
            destination_deadline(chats, str(record['chat_id'] if record.get('chat_id') is not None else chat_id)),
        )
        for _, record in _pending_heads(records)
    ]
    legacy_due = _pending_deadline(records)
    return max(min(deadlines), legacy_due or 0) if deadlines else None


def destination_deadline(chats: dict[str, Any], destination: str) -> float:
    """An unresolved username can alias any known chat; wait conservatively until resolved."""
    if destination.startswith('@'):
        return max((float(value) for value in chats.values()), default=0.0)
    return float(chats.get(destination, 0))


def _pending_deadline(records: list[dict[str, Any]]) -> float | None:
    deadlines = [float(record.get('next_attempt_at', 0.0) or 0.0) for _, record in _pending_heads(records)]
    cooldown = max(
        (float(record.get('next_attempt_at', 0) or 0) for record in records if record.get('status') == 'cooldown'),
        default=0.0,
    )
    return max(min(deadlines), cooldown) if deadlines else None


def _pending_heads(records: list[dict[str, Any]]) -> Iterator[tuple[int, dict[str, Any]]]:
    seen: set[str] = set()
    for index, record in enumerate(records):
        if record.get('status') in {'delivered', 'rejected', 'blocked', 'quarantined', 'relay_accepted', 'cooldown'}:
            continue
        stream = record.get('stream_id')
        if stream is not None:
            if not isinstance(stream, str) or not stream:
                yield index, record  # Let the dispatcher quarantine poison without blocking healthy streams.
                continue
            if stream in seen:
                continue
            seen.add(stream)
        yield index, record


def find_due_index(records: list[dict[str, Any]], now: float) -> int | None:
    """Deliver only the earliest pending record per stream; unrelated streams remain runnable."""
    cooldown = max(
        (float(record.get('next_attempt_at', 0) or 0) for record in records if record.get('status') == 'cooldown'),
        default=0.0,
    )
    if cooldown > now:
        return None
    return next(
        (index for index, record in _pending_heads(records) if float(record.get('next_attempt_at', 0) or 0) <= now),
        None,
    )


@contextmanager
def worker_launch(token: str, chat_id: str, *, bounded: bool = False) -> Iterator[Any]:
    """Claim one inherited worker lease while serializing producer handoff and idle exit.

    Spawn the existing outbound worker inside this context with the yielded
    descriptor in pass_fds. Closing the parent's copy before the mutation lock
    is released prevents an enqueue from racing a child's final empty scan.
    """
    path, lock_path = queue_paths(token, chat_id)
    with _mutation_lock(lock_path, bounded):
        _migrate_legacy(path, token, chat_id)
        if _pending_deadline(read_queue(path)) is None:
            yield None
            return
        lease = acquire_lock(path + '.worker.lock', blocking=False)
        try:
            yield lease
        finally:
            if lease is not None:
                # The child shares this open file description; do not explicitly unlock it.
                lease.close()


def _verify_worker(path: str, descriptor: int) -> None:
    if type(descriptor) is not int or descriptor < 3:
        raise ValueError('invalid Telegram worker descriptor')
    expected = Path(path + '.worker.lock').lstat()
    actual = os.fstat(descriptor)
    if (
        not stat.S_ISREG(expected.st_mode)
        or not stat.S_ISREG(actual.st_mode)
        or expected.st_uid != _uid()
        or actual.st_uid != _uid()
        or (expected.st_dev, expected.st_ino) != (actual.st_dev, actual.st_ino)
    ):
        raise ValueError('Telegram worker descriptor does not own this queue lease')
    _fcntl.flock(descriptor, _fcntl.LOCK_EX | _fcntl.LOCK_NB)


def worker_next_due(token: str, chat_id: str, descriptor: int) -> float | None:
    """Read the next deadline and atomically release the worker lease on an empty queue."""
    path, lock_path = queue_paths(token, chat_id)
    with locked(lock_path):
        _verify_worker(path, descriptor)
        _migrate_legacy(path, token, chat_id)
        deadline = effective_deadline(read_queue(path), token, chat_id)
        if deadline is None:
            os.close(descriptor)
        return deadline


def release_worker(token: str, chat_id: str, descriptor: int) -> None:
    """Close only a verified worker descriptor when an outbound worker stops early."""
    path, lock_path = queue_paths(token, chat_id)
    with locked(lock_path):
        _verify_worker(path, descriptor)
        os.close(descriptor)
