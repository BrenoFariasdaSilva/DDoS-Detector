"""Shared progress rendering for interactive terminals and durable log files.

The tqdm adapter changes presentation only: iteration, updates, and task
ownership remain with the callers. Detached progress never rewrites lines.
"""
from __future__ import annotations

import sys
import time
from typing import Any

from tqdm import tqdm as NativeTqdm

from Logger import ANSI_ESCAPE_REGEX


DETACHED_INTERVAL_SECONDS = 30.0


def format_count_progress(completed: int, total: int, *, elapsed: float,
                          recovered: int = 0, unit: str = "units") -> str:
    """Render observed counts and an ETA based only on newly completed work."""
    if total <= 0 or not 0 <= recovered <= completed <= total:
        raise ValueError("Invalid progress counts")
    filled = 20 * completed // total
    percent = 100 * completed / total
    new = completed - recovered
    if completed == total:
        eta = "0s"
    elif new and elapsed > 0:
        eta = f"{elapsed / new * (total - completed):.0f}s"
    else:
        eta = "unavailable"
    return (f"[{('#' * filled).ljust(20, '-')}] {percent:5.1f}% | "
            f"{completed}/{total} {unit} | Elapsed: {elapsed:.1f}s | ETA: {eta}")


class DurableTqdm(NativeTqdm):
    """Keep native tqdm on raw TTYs; emit bounded snapshots on logged streams.

    Logger mirrors to disk even when the console is a TTY, so it must use
    durable records in both cases. Explicit disable and iteration semantics
    are delegated to tqdm. A final snapshot does not imply success.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        stream = kwargs.get("file")
        if stream is None:
            stream = sys.stderr
        self._durable = (hasattr(stream, "is_tty") or
                         not getattr(stream, "isatty", lambda: False)())
        self._last_snapshot: str | None = None
        self._last_snapshot_time = float("-inf")
        self._force_snapshot = False
        if self._durable:
            kwargs["mininterval"] = max(
                DETACHED_INTERVAL_SECONDS, kwargs.get("mininterval", 0.1)
            )
        super().__init__(*args, **kwargs)

    def display(self, msg: str | None = None, pos: int | None = None) -> bool:
        """Replace cursor operations with complete, throttled progress lines."""
        if not self._durable:
            return super().display(msg, pos)
        if msg == "":
            return False
        now = time.monotonic()
        if not self._force_snapshot and now - self._last_snapshot_time < DETACHED_INTERVAL_SECONDS:
            return False
        snapshot = ANSI_ESCAPE_REGEX.sub("", str(self) if msg is None else msg)
        snapshot = " ".join(snapshot.splitlines()).strip()
        if snapshot and snapshot != self._last_snapshot:
            self.fp.write(f"[PROGRESS] {snapshot}\n")
            self.fp.flush()
            self._last_snapshot = snapshot
            self._last_snapshot_time = now
        return False

    def clear(self, nolock: bool = False) -> None:
        """Never erase a durable record when tqdm.write is called."""
        if not self._durable:
            super().clear(nolock=nolock)

    def close(self) -> None:
        """Preserve the last observed count, including incomplete work."""
        if getattr(self, "_durable", False) and not getattr(self, "disable", True):
            self._force_snapshot = True
            with self.get_lock():
                self.display()
            self._force_snapshot = False
        super().close()
