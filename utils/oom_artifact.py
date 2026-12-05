"""Verified completed-output records for script-specific OOM recovery."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import stat
import time
from collections.abc import Iterator
from typing import Any

from utils.artifact_integrity import sha256_stream
from utils.atomic_file import atomic_write


def file_sha256(path: Path) -> str:
    """Hash a regular file in bounded memory."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f'not a regular artifact: {path}')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f'not a regular artifact: {path}')
        return sha256_stream(stream)


def completion_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + '.oom-complete.json')


def completed_matches(output: Path, identity: str) -> bool:
    """Accept only the expected identity and exact bytes of a completed file."""
    try:
        record = json.loads(completion_path(output).read_text(encoding='utf-8'))
        return (
            isinstance(record, dict)
            and record.get('schema_version') == 1
            and record.get('identity') == identity
            and record.get('sha256') == file_sha256(output)
        )
    except (OSError, ValueError, TypeError):
        return False


def publish_completion(output: Path, identity: str) -> None:
    """Publish completion only after the final output has been fully written."""
    record = {'schema_version': 1, 'identity': identity, 'sha256': file_sha256(output)}

    def write_record(staged: str) -> None:
        Path(staged).write_text(json.dumps(record, sort_keys=True), encoding='utf-8')

    atomic_write(completion_path(output), write_record)


@contextmanager
def output_lock(output: Path) -> Iterator[None]:
    """Serialize verification and publication by final output path."""
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_suffix(output.suffix + '.oom.lock')
    with lock_path.open('a+b') as lock_file:
        if os.name == 'nt':
            msvcrt: Any = importlib.import_module('msvcrt')

            if lock_file.seek(0, os.SEEK_END) == 0:
                lock_file.write(b'\0')
                lock_file.flush()
            while True:
                lock_file.seek(0)
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
