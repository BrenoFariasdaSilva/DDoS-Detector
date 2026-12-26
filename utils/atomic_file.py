"""Publish one completed file without exposing partially written bytes."""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import tempfile
from collections.abc import Callable


def atomic_write(
    destination: str | Path, writer: Callable[[str], object], validator: Callable[[Path], None] | None = None
) -> None:
    """Write beside the destination and replace it only after successful validation."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=f'.{target.stem}.', suffix=target.suffix, delete=False
    ) as stream:
        staged = Path(stream.name)
    try:
        writer(str(staged))
        if validator is not None:
            validator(staged)
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def cleanup_staged(destination: str | Path) -> None:
    """Remove orphaned temp files for one output while its output lock is held."""
    target = Path(destination)
    pattern = re.compile(rf"\.{re.escape(target.stem)}\.[A-Za-z0-9_]{{8}}{re.escape(target.suffix)}")
    if not target.parent.is_dir():
        return
    for entry in target.parent.iterdir():
        if pattern.fullmatch(entry.name) and stat.S_ISREG(entry.lstat().st_mode):
            entry.unlink()
