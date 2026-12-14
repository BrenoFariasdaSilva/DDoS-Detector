"""Apply immutable Stacking context before durable logging and notification delivery."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from contextvars import Context, copy_context
import hashlib
import json
import sys
import threading
from typing import Any, ParamSpec, TypeVar

from utils.stacking import run_context
from utils.stacking.process_titles import thread_target

_P = ParamSpec("_P")
_R = TypeVar("_R")


class _LineStream:
    """Bind print fragments to their originating thread and scope before joining."""

    def __init__(self, stream: Any):
        self.stream = stream
        self._pending: dict[threading.Thread, tuple[Context, str]] = {}
        self._lock = threading.RLock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)

    def _emit(self, line: str) -> None:
        # Keep structured records readable by existing JSON consumers.
        if line.strip() and not line.startswith("[RUN] "):
            line = run_context.local_message(line)
        self.stream.write(line + "\n")

    def write(self, text: str) -> int:
        with self._lock:
            owner = threading.current_thread()
            previous = self._pending.pop(owner, None)
            fragment = ""
            if previous is not None:
                saved, fragment = previous
                if saved.run(run_context.current) is not run_context.current():
                    saved.run(self._emit, fragment)
                    fragment = ""
            parts = (fragment + text).split("\n")
            for line in parts[:-1]:
                self._emit(line)
            if parts[-1]:
                self._pending[owner] = (copy_context(), parts[-1])
        return len(text)

    def flush(self) -> None:
        with self._lock:
            previous = self._pending.pop(threading.current_thread(), None)
            if previous is not None:
                saved, fragment = previous
                saved.run(self._emit, fragment)
            self.stream.flush()

    def finish(self) -> None:
        with self._lock:
            for saved, fragment in self._pending.values():
                saved.run(self._emit, fragment)
            self._pending.clear()
            self.stream.flush()


@contextmanager
def contextual_streams() -> Iterator[None]:
    """Install once at process entry, outside concurrent run and callback scopes."""
    if threading.current_thread() is not threading.main_thread() or isinstance(sys.stdout, _LineStream):
        yield
        return
    stdout = _LineStream(sys.stdout)
    stderr = stdout if sys.stdout is sys.stderr else _LineStream(sys.stderr)
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            yield
        finally:
            stdout.finish()
            if stderr is not stdout:
                stderr.finish()


def owned_thread(function: Callable[_P, _R], role: str, *, shared: bool = False) -> Callable[_P, _R]:
    """Leave other scripts using the shared reporters untouched."""
    context = run_context.current()
    if context is None:
        return function
    if not shared:
        return thread_target(function, role, context.run_id or None)

    def listen(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with run_context.scope(role="Coordinator", phase="notifications", execution_id=context.execution_id):
            return function(*args, **kwargs)

    return thread_target(listen, role, shared=True)


def notification(
    messages: list[str], event_id: str | None, metadata: dict, escape: Callable[[str], str]
) -> tuple[list[str], str | None]:
    """Add one escaped header before the outbox snapshots a delivery.

    Public async senders supply escaped MarkdownV2. The synchronous producer
    escapes its own body, so only the new header needs escaping here.
    """
    context = run_context.current()
    if context is None or not messages or not (context.execution_id or context.run_id):
        return messages, event_id
    execution = context.execution_id or metadata.get("execution_id")
    prefix = f"Execution ID: {execution} | " if execution else ""
    header = escape(prefix + run_context.telegram_message(""))
    metadata.update(
        execution_id=execution, run_id=context.run_id, phase=context.phase, stacking_header_chars=len(header)
    )
    if event_id:
        identity = [execution, context.run_id, context.identity, context.phase, context.attempt, event_id]
        event_id = "stacking-" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    # The startup summary already contains the copyable ID on a line of
    # its own. Promote that exact line into the envelope, once per delivery.
    if execution:
        line = escape(f"Execution ID: {execution}")
        messages = ["\n".join(part for part in message.split("\n") if part != line) for message in messages]
    return [header + messages[0], *messages[1:]], event_id
