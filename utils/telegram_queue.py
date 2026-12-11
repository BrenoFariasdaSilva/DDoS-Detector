"""Private persistent storage for the framework's existing outbound Telegram queue.

Producers hold only the local mutation lock. Network consumers use a separate
lock and acknowledge stable item identities after delivery. Event receipts stop
repeat enqueueing; an API acknowledgement lost in a crash can still be retried.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import socket
import stat
import tempfile
import time
from typing import Any, Iterator
import uuid

from utils.notification_context import escape_markdown_v2

_fcntl: Any = importlib.import_module('fcntl') if os.name == 'posix' else None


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
    raw_root = os.environ.get('XDG_STATE_HOME')
    root = Path(raw_root) if raw_root else Path.home() / '.local' / 'state'
    if not root.is_absolute():
        raise ValueError('Telegram state directory must be absolute')
    scope = hashlib.sha256(f'{_host_identity()}\0{_uid()}'.encode()).hexdigest()[:24]
    directory = root / 'ddos-detector' / 'telegram' / scope
    for owned in (root / 'ddos-detector', root / 'ddos-detector' / 'telegram', directory):
        _private_directory(owned)
    digest = hashlib.sha256(f'{token}:{chat_id}'.encode('utf-8', errors='ignore')).hexdigest()[:24]
    return str(directory / f'{digest}.jsonl'), str(directory / f'{digest}.lock')


def _open_private(path: str | Path, flags: int) -> int:
    descriptor = os.open(path, flags | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != _uid():
            raise RuntimeError('Telegram queue file is not privately owned')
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


def enqueue(
    token: str,
    chat_id: str,
    messages: list[str],
    *,
    target_chat_id: Any = None,
    event_id: str | None = None,
    stream_id: str | None = None,
) -> bool:
    """Durably enqueue once per event ID without importing a bot or calling the network."""
    if event_id is not None and (not isinstance(event_id, str) or not event_id or len(event_id) > 1024):
        raise ValueError('invalid Telegram lifecycle event identity')
    if stream_id is not None and (not isinstance(stream_id, str) or not stream_id or len(stream_id) > 1024):
        raise ValueError('invalid Telegram notification stream identity')
    if not isinstance(messages, list) or not all(isinstance(message, str) for message in messages):
        raise ValueError('Telegram messages must be a list of strings')
    path, lock_path = queue_paths(token, chat_id)
    with locked(lock_path):
        _migrate_legacy(path, token, chat_id)
        records = read_queue(path)
        if event_id is not None and any(record.get('event_id') == event_id for record in records):
            return False
        records.append(
            {
                'item_id': uuid.uuid4().hex,
                'event_id': event_id,
                'stream_id': stream_id,
                'created_at': time.time(),
                'pid': os.getpid(),
                'chat_id': target_chat_id,
                'messages': [_redact(message, token) for message in messages],
                'attempts': 0,
                'next_attempt_at': 0.0,
            }
        )
        write_queue(path, records)
    return True


def receipt(item: dict[str, Any]) -> dict[str, Any] | None:
    """Retain only deduplication evidence after a lifecycle or legacy item is delivered."""
    if item.get('event_id') is None and not str(item.get('item_id', '')).startswith('legacy-'):
        return None
    return {
        'item_id': item['item_id'],
        'event_id': item.get('event_id'),
        'status': 'delivered',
        'delivered_at': time.time(),
    }


def next_due(token: str, chat_id: str) -> float | None:
    """Return the earliest pending deadline, excluding receipts and rejected records."""
    path, lock_path = queue_paths(token, chat_id)
    with locked(lock_path):
        _migrate_legacy(path, token, chat_id)
        records = read_queue(path)
    return _pending_deadline(records)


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
        if record.get('status') in {'delivered', 'rejected', 'cooldown'}:
            continue
        stream = record.get('stream_id')
        if stream is not None:
            if not isinstance(stream, str) or not stream:
                raise ValueError('invalid persisted Telegram notification stream')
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
def worker_launch(token: str, chat_id: str) -> Iterator[Any]:
    """Claim one inherited worker lease while serializing producer handoff and idle exit.

    Spawn the existing outbound worker inside this context with the yielded
    descriptor in pass_fds. Closing the parent's copy before the mutation lock
    is released prevents an enqueue from racing a child's final empty scan.
    """
    path, lock_path = queue_paths(token, chat_id)
    with locked(lock_path):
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
        deadline = _pending_deadline(read_queue(path))
        if deadline is None:
            os.close(descriptor)
        return deadline


def release_worker(token: str, chat_id: str, descriptor: int) -> None:
    """Close only a verified worker descriptor when an outbound worker stops early."""
    path, lock_path = queue_paths(token, chat_id)
    with locked(lock_path):
        _verify_worker(path, descriptor)
        os.close(descriptor)
