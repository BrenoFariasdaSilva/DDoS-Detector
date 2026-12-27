"""Serialize local and relay getUpdates owners for one bot in a single account."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from typing import BinaryIO

from utils.boot_registry import private_directory, private_open


def _account_home() -> Path:
    """Use the account database, independent of HOME, TMPDIR and XDG overrides."""
    import pwd

    return Path(pwd.getpwuid(os.getuid()).pw_dir)


@contextmanager
def poll_lock(token: str) -> Iterator[BinaryIO | None]:
    """Keep one stable lock inode per token. Only contention yields None."""
    import fcntl

    if not token:
        raise ValueError("missing polling identity")
    home = _account_home()
    if not home.is_absolute() or not home.is_dir():
        raise ValueError("missing account home for Telegram control")
    directory = home / ".ddos-detector-poll"
    private_directory(directory)
    name = hashlib.sha256(token.encode()).hexdigest() + ".lock"
    descriptor = private_open(directory / name, os.O_CREAT | os.O_RDWR)
    with os.fdopen(descriptor, "r+b") as stream:
        if os.fstat(descriptor).st_nlink != 1:
            raise ValueError("unsafe Telegram poll lock")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
            return
        # Closing a forked copy must never explicitly unlock the parent's lease.
        yield stream
