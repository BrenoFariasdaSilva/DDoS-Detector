"""Immutable local run evidence. Checksums detect damage, not malicious re-signing."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from uuid import uuid4

_MAX_BYTES = 8 * 1024 * 1024
_CHUNK = 1024 * 1024
_FINAL = ("completed", "cached", "interrupted", "unknown")


def _canonical(value: object) -> bytes:
    """Serialize JSON without locale, whitespace or insertion-order dependence."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def stable_digest(value: object) -> str:
    """Return the SHA-256 of canonical JSON."""
    return hashlib.sha256(_canonical(value)).hexdigest()


@contextmanager
def _directory(path: Path, *, create: bool = False) -> Iterator[int]:
    """Pin every directory by descriptor to prevent redirection by symlinks."""
    if ".." in path.parts:
        raise ValueError("Parent traversal is not allowed in evidence paths")
    absolute = path.absolute()
    if absolute == Path("/"):
        raise ValueError("A dedicated evidence directory is required")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        parts = absolute.parts[1:]
        if sys.platform == "darwin" and parts[0] in {"tmp", "var"}:
            parts = ("private", *parts)  # macOS system aliases
        for name in parts:
            if create:
                try:
                    os.mkdir(name, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
                else:
                    os.fsync(fd)
            child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _stream(directory: int, name: str, *, bounded: bool) -> Iterator[bytes]:
    """Read one ordinary file and reject replacement, truncation or growth."""
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected a regular file")
        if bounded and info.st_size > _MAX_BYTES:
            raise ValueError("Oversized manifest")
        remaining = info.st_size
        while remaining:
            block = os.read(fd, min(remaining, _CHUNK))
            if not block:
                raise ValueError("File truncated during verification")
            remaining -= len(block)
            yield block
        current = os.stat(name, dir_fd=directory, follow_symlinks=False)
        # Unlinking the publication staging name changes ctime of a newly
        # linked immutable record. Its canonical checksum still protects content.
        before, after = _identity(info), _identity(current)
        if before[:-1] != after[:-1] or (not bounded and before != after):
            raise ValueError("File changed during verification")
    finally:
        os.close(fd)


def file_digest(path: Path) -> str:
    """Hash a stable regular file using at most one MiB per read."""
    digest = hashlib.sha256()
    with _directory(path.parent) as directory:
        for block in _stream(directory, path.name, bounded=False):
            digest.update(block)
    return digest.hexdigest()


def _location(record: dict) -> Path:
    """Validate the schema before using any identifier as a path component."""
    version = record.get("schema_version")
    if type(version) is not int or version != 1:
        raise ValueError("Unsupported manifest schema")
    for key, length in (("logical_id", 64), ("attempt_id", 32)):
        value = record.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{%d}" % length, value):
            raise ValueError(f"Invalid {key}")
    producer = record.get("producer")
    if not isinstance(producer, str) or not producer.strip():
        raise ValueError("Invalid producer")
    timestamp = record.get("observed_at")
    if not isinstance(timestamp, str) or not re.match(r"^\d{4}-\d\d-\d\d[T ]\d\d:\d\d", timestamp):
        raise ValueError("Invalid observation timestamp")
    try:
        datetime.fromisoformat(timestamp)
    except ValueError:
        raise ValueError("Invalid observation timestamp") from None
    state = record.get("state")
    if state not in ("started", *_FINAL):
        raise ValueError("Invalid attempt state")
    name = "started.json" if state == "started" else "final.json"
    return Path(record["logical_id"], record["attempt_id"], name)


def _encode(record: dict) -> bytes:
    return _canonical({"record": record, "sha256": stable_digest(record)}) + b"\n"


def publish(root: Path, record: dict) -> Path:
    """Durably link a complete record once. Identical retries are idempotent."""
    if root.absolute() in (Path("/"), Path.cwd()):
        raise ValueError("A dedicated evidence directory is required")
    relative = _location(record)
    path = root / relative
    payload = _encode(record)
    if len(payload) > _MAX_BYTES:
        raise ValueError("Oversized manifest")
    with _directory(path.parent, create=True) as directory:
        _check_start(directory, relative, record)
        temp = f".pending-{uuid4().hex}"
        fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fchmod(stream.fileno(), 0o400)
                os.fsync(stream.fileno())
            try:
                os.link(temp, path.name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
            except FileExistsError:
                if b"".join(_stream(directory, path.name, bounded=True)) != payload:
                    raise ValueError("Immutable manifest conflict") from None
        finally:
            os.unlink(temp, dir_fd=directory)
            os.fsync(directory)
    return path


def _check_start(directory: int, relative: Path, record: dict) -> None:
    """Verify a linked start even when a consumer reads only the final record."""
    if "start_sha256" not in record:
        return
    if relative.name != "final.json":
        raise ValueError("Only a final manifest can reference a start")
    try:
        start = _read(directory, relative.with_name("started.json"))
    except FileNotFoundError:
        raise ValueError("Missing linked start manifest") from None
    if start["producer"] != record["producer"] or record["start_sha256"] != stable_digest(start):
        raise ValueError("Conflicting linked start manifest")


def _read(directory: int, relative: Path) -> dict:
    payload = b"".join(_stream(directory, relative.name, bounded=True))
    try:
        record = json.loads(payload.decode("ascii"))["record"]
        if isinstance(record, dict) and _location(record) == relative and _encode(record) == payload:
            _check_start(directory, relative, record)
            return record
    except (KeyError, TypeError, ValueError, RecursionError):
        pass
    raise ValueError("Invalid manifest schema, location or checksum")


def read(path: Path) -> dict:
    """Validate canonical envelope, path binding and digest before returning evidence."""
    with _directory(path.parent) as directory:
        return _read(directory, Path(*path.parts[-3:]))


def _entries(directory: int, length: int) -> Iterator[str]:
    with os.scandir(directory) as entries:
        for entry in entries:
            if not re.fullmatch(r"[0-9a-f]{%d}" % length, entry.name) or not entry.is_dir(follow_symlinks=False):
                raise ValueError("Unexpected provenance directory entry")
            yield entry.name


def _digest(value: object) -> bool:
    """Unknown hashes are partial evidence. Malformed claims are errors."""
    if value is None:
        return False
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid evidence digest")
    return True


def _count(event: dict, field: str) -> int | None:
    if field not in event:
        return None
    value = event[field]
    if type(value) is not int or value < 0:
        raise ValueError("Invalid evidence count")
    return value


def _membership(item: object) -> bool:
    if item is None:
        return False
    if not isinstance(item, dict):
        raise ValueError("Invalid membership evidence")
    return all((_digest(item.get("sha256")), _count(item, "count")))


_GENERATION_DIGESTS = (
    "source_sha256",
    "train_rows_sha256",
    "encoded_sha256",
    "allocation_sha256",
    "settings_sha256",
    "sha256",
    "generator_sha256",
    "quality_report_sha256",
)


def validate_generation_event(event: dict) -> None:
    """Permit only the generator's known compact fields, including partial historical observations."""
    if (
        not set(event).issubset(
            {*_GENERATION_DIGESTS, "role", "complete_history", "validation_source_sha256", "rows", "seed"}
        )
        or type(event.get("complete_history")) is not bool
    ):
        raise ValueError("Invalid generation event fields")
    _event_complete(event)


def valid_augmentation(event: dict) -> bool:
    """Reject unrelated fields or partial membership in a worker status message."""
    selected = event.get("selected")
    return (
        isinstance(selected, dict)
        and set(selected) == {"sha256", "count"}
        and event.get("role") == "augmentation"
        and _event_complete(event)
    )


def _event_complete(event: dict) -> bool:
    role = event.get("role")
    if "seed" in event and event["seed"] is not None and type(event["seed"]) is not int:
        raise ValueError("Invalid evidence seed")
    if role in ("input", "declared_input", "output"):
        return all((_digest(event.get("sha256")), _count(event, "size") is not None))
    if role == "features":
        return _membership(event)
    if role in ("holdout", "fold", "validation", "unknown"):
        return all((_membership(event.get("train")), _membership(event.get("test")), role != "unknown"))
    if role == "tuning":
        _count(event, "fold_count")
        if "budget" in event:
            budget = _count(event, "budget")
            recovered = _count(event, "recovered")
            if (
                not budget
                or recovered is None
                or recovered > budget
                or type(event.get("refit")) is not bool
                or event.get("held_out_test_used") is not False
                or not _digest(event.get("parameters_sha256"))
                or not _digest(event.get("experiment"))
            ):
                raise ValueError("Invalid HPO selection evidence")
        valid = [_digest(value) for key, value in event.items() if key.endswith("_sha256") or key == "experiment"]
        return all(valid) and _digest(event.get("source_sha256"))
    if role == "augmentation":
        ratio = event.get("ratio")
        if ratio is None or type(ratio) not in (float, int) or not math.isfinite(ratio) or ratio < 0:
            raise ValueError("Invalid augmentation ratio")
        return all(
            (
                _membership(event.get("selected")),
                type(event.get("seed")) is int,
                _digest(event.get("allocation_sha256")),
                _digest(event.get("selection_sha256")),
            )
        )
    if role == "generation":
        if "validation_source_sha256" in event:
            _digest(event["validation_source_sha256"])
        present = [_digest(event.get(key)) for key in _GENERATION_DIGESTS]
        return all(
            (*present, _count(event, "rows"), event.get("complete_history") is True, type(event.get("seed")) is int)
        )
    if role == "cache":
        if event.get("state") != "cached" or not _count(event, "count"):
            raise ValueError("Invalid cache evidence")
        return True
    raise ValueError("Invalid evidence role")


def _complete(final: dict, start: dict) -> bool:
    """Require a bound start, complete counters and observed input and output hashes."""
    source = start.get("source", {})
    if not isinstance(source, dict):
        raise ValueError("Invalid source metadata")
    entry = _digest(source.get("entry_sha256"))
    events = final.get("evidence", [])
    if not isinstance(events, list) or not all(isinstance(item, dict) for item in events):
        raise ValueError("Invalid evidence list")
    omitted = _count(final, "omitted")
    hits = _count(final, "cache_hits")
    roles = set()
    cached = 0
    complete = True
    for item in events:
        if not _event_complete(item):
            complete = False
        roles.add(item["role"])
        if item["role"] == "cache":
            cached += item["count"]
    if hits is not None and (cached > hits or (final.get("state") == "cached" and not hits)):
        raise ValueError("Inconsistent cache evidence")
    return (
        "start_sha256" in final
        and entry
        and complete
        and omitted == 0
        and hits == cached
        and "output" in roles
        and bool(roles.intersection({"input", "declared_input", "tuning"}))
    )


def _attempt(directory: int, relative: Path) -> tuple[str, int, bool]:
    """Ignore unpublished temporary files and reconcile start and final records."""
    records: dict[str, dict] = {}
    with os.scandir(directory) as entries:
        for entry in entries:
            if not entry.is_file(follow_symlinks=False):
                raise ValueError("Unexpected attempt entry")
            if re.fullmatch(r"\.pending-[0-9a-f]{32}", entry.name):
                continue
            if entry.name not in ("started.json", "final.json"):
                raise ValueError("Unexpected attempt file")
            records[entry.name] = _read(directory, relative / entry.name)
    if len({record["producer"] for record in records.values()}) > 1:
        raise ValueError("Conflicting attempt producers")
    final = records.get("final.json", {})
    complete = _complete(final, records.get("started.json", {}))
    return final.get("state", "unfinished"), len(records), bool(final) and not complete


def verify(root: Path, policy: str) -> dict:
    """Summarize a dedicated store without treating missing evidence as success."""
    if policy not in ("compatibility", "strict"):
        raise ValueError("Expected compatibility or strict policy")
    counts = dict.fromkeys((*_FINAL, "unfinished", "attempts", "records", "partial"), 0)
    try:
        with _directory(root) as directory:
            for logical in _entries(directory, 64):
                found = False
                with _directory(root / logical) as runs:
                    for attempt in _entries(runs, 32):
                        found = True
                        relative = Path(logical, attempt)
                        with _directory(root / relative) as current:
                            state, size, partial = _attempt(current, relative)
                        counts["partial"] += int(partial)
                        counts[state] += 1
                        counts["attempts"] += 1
                        counts["records"] += size
                if not found:
                    counts["unfinished"] += 1
    except FileNotFoundError:
        if os.path.lexists(root):
            raise
    missing = not counts["attempts"] or counts["unfinished"] or counts["unknown"] or counts["interrupted"]
    if (missing or counts["partial"]) and policy == "strict":
        raise ValueError("Missing or incomplete provenance")
    return {"policy": policy, "status": "unknown" if missing or counts["partial"] else "verified", **counts}
