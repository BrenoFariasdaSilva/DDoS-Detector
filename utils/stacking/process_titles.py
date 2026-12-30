"""Scoped Stacking and HPO display names. Ownership and recovery never consult these labels."""

from __future__ import annotations

import ctypes
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import Context, ContextVar, copy_context
from pathlib import Path
from typing import ParamSpec, TypeVar

from utils.process_name import resolve_runtime_process_name

_BASE: ContextVar[str | None] = ContextVar("stacking_base_title", default=None)
_RUN: ContextVar[int | None] = ContextVar("stacking_title_run", default=None)
_P = ParamSpec("_P")
_R = TypeVar("_R")
_SHORT = {
    "Coordinator": "COORD",
    "Evaluator": "EVAL",
    "Inline": "INLINE",
    "Boot Supervisor": "BOOT",
    "OOM Supervisor": "OOM",
    "Supervisor": "SUP",
    "Explainability": "XAI",
    "Progress": "PROG",
    "Notification": "NOTIFY",
    "Telegram": "TG",
}
_FEATURE = {
    "Full Features": "FULL",
    "GA Features": "GA",
    "Extra Trees Features": "ET",
    "PCA Components": "PCA",
    "RFE Features": "RFE",
    "Explicit Features": "EXPL",
}


def base_title() -> str | None:
    """Return the unsuffixed parent title to pass explicitly through spawn."""
    return _BASE.get()


def _short(role: str, run_id: int | None) -> str:
    """Keep the run near the start of the Linux 15-byte comm field."""
    prefix = "DDOS" if run_id is None else f"DDOS-R{run_id}"
    suffix = _SHORT.get(role, role.upper())
    return f"{prefix}-{suffix}".encode("ascii", "ignore")[:15].decode("ascii")


def _thread_name(name: bytes | None = None) -> bytes | None:
    """Read or set only the calling OS thread, independently of the Python thread object."""
    with suppress(AttributeError, OSError, ValueError):
        if sys.platform == "linux":
            path = Path("/proc/thread-self/comm")
            if name is None:
                return path.read_bytes().removesuffix(b"\n")
            path.write_bytes(name)
        elif sys.platform == "darwin":
            # setproctitle.setthreadtitle is a no-op on macOS.
            libc = ctypes.CDLL(None)
            if name is None:
                libc.pthread_self.restype = ctypes.c_void_p
                libc.pthread_getname_np.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t)
                label = ctypes.create_string_buffer(64)
                if libc.pthread_getname_np(libc.pthread_self(), label, len(label)) == 0:
                    return label.value
            else:
                libc.pthread_setname_np(name)
    return None


@contextmanager
def process_title(
    base: str | None,
    role: str,
    run_id: int | None = None,
    *,
    feature: str = "",
    worker: int | None = None,
    short_name: str | None = None,
) -> Iterator[None]:
    """Install the role at the ownership boundary and restore both title and comm on exit."""
    base = base or base_title() or "DDoSDetector-stacking.py"
    scoped = base if run_id is None else f"{base} [Run {run_id}]"
    if role == "Feature":
        code = _FEATURE.get(feature, feature)
        full = f"{scoped} [Feature {code}] [Worker {worker}]"
        short = _short(f"{code}{worker}", run_id)
    else:
        full = f"{scoped} [{role}]"
        short = short_name or _short(role, run_id)
    base_token = _BASE.set(base)
    run_token = _RUN.set(run_id)
    owner = threading.current_thread() is threading.main_thread()
    previous = None
    old_comm = _thread_name() if owner else None
    try:
        if owner:
            with suppress(ImportError, AttributeError, OSError, ValueError):
                import setproctitle

                previous = setproctitle.getproctitle()
                setproctitle.setproctitle(full)
            if old_comm is not None:
                _thread_name(short.encode("ascii"))
        yield
    finally:
        _RUN.reset(run_token)
        _BASE.reset(base_token)
        if previous is not None:
            with suppress(AttributeError, OSError, ValueError):
                setproctitle.setproctitle(previous)
        if old_comm is not None:
            _thread_name(old_comm)


@contextmanager
def thread_title(
    role: str, run_id: int | None = None, *, short_name: str | None = None, python_name: str | None = None
) -> Iterator[None]:
    """Temporarily identify a framework-owned Python callback without touching other threads."""
    current = threading.current_thread()
    if current is threading.main_thread():
        yield
        return
    previous = current.name
    old_comm = _thread_name()
    name = short_name or _short(role, run_id if run_id is not None else _RUN.get())
    try:
        current.name = python_name or name
        if old_comm is not None:
            _thread_name(name.encode("ascii"))
        yield
    finally:
        current.name = previous
        if old_comm is not None:
            _thread_name(old_comm)


def thread_target(
    function: Callable[_P, _R], role: str, run_id: int | None = None, *, shared: bool = False
) -> Callable[_P, _R]:
    """Capture context at creation. Shared listeners start independently of a transient evaluator."""
    context = Context() if shared else copy_context()

    def invoke(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with thread_title(role, run_id):
            return function(*args, **kwargs)

    def target(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        return context.copy().run(invoke, *args, **kwargs)

    return target


@contextmanager
def supervisor_title(script: str, role: str, config: dict, requested: str | None) -> Iterator[None]:
    """Apply a supervisor title only after capturing the original invocation."""
    if script == "hyperparameters_optimization":
        from utils import hpo_titles

        base = resolve_runtime_process_name(requested, script_path=hpo_titles.SCRIPT, config=config)
        with hpo_titles.process(base, role):
            yield
        return
    if script != "stacking":
        yield
        return
    base = resolve_runtime_process_name(requested, script_path="stacking.py", config=config)
    with process_title(base, role):
        yield
