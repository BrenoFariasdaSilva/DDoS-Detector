"""Publish one completed file without exposing partially written bytes."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from collections.abc import Callable


def atomic_write(
    destination: str | Path, writer: Callable[[str], None], validator: Callable[[Path], None] | None = None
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
