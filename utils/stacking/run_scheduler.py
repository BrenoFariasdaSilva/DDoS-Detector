"""Resource admission and supervision for prepared, independent Stacking runs."""

from __future__ import annotations

import ctypes
import json
import multiprocessing as mp
import os
import shutil
import signal
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import psutil
from threadpoolctl import threadpool_limits

from utils.oom_restart import capture_oom_baseline, capture_unreaped_oom, read_cgroup_paths
from utils.oom_supervisor import is_memory_exhaustion


@dataclass(frozen=True)
class RunTask:
    """One run's descriptors and incremental peak estimates, excluding shared mappings."""

    run_id: int
    payload: Any
    private_bytes: int
    scratch_bytes: int = 0
    exclusive: str = ''


@dataclass(frozen=True)
class RunBudget:
    """Available resources after existing processes, staging, and safety reserves."""

    memory_bytes: int
    scratch_bytes: int
    cpus: int
    max_workers: int | None = None


EventSink = Callable[[dict], None]
_EVALUATION_EVENT: ContextVar[Callable[[str, str], None] | None] = ContextVar('run_event', default=None)


def emit(execution_id: str, run_id: int, state: str, *, on_event: EventSink | None = None, **details: Any) -> None:
    """Deliver one ordered lifecycle record from the sole output owner."""
    event = dict(execution_id=execution_id, run_id=run_id, state=state, pid=os.getpid())
    event.update(details)
    if on_event is None:
        write_event(event)
    else:
        on_event(event)


def write_event(event: dict) -> None:
    """Keep each JSON record and its newline together when child streams share stdout."""
    sys.stdout.write('[RUN] ' + json.dumps(event, sort_keys=True) + '\n')
    sys.stdout.flush()


def report_commit(identity: str) -> None:
    """Notify the owner only after the run-local transaction is durable."""
    send = _EVALUATION_EVENT.get()
    if send is not None:
        send('committed', identity)


def report_phase(state: str) -> None:
    """Report progress from an inline or spawned evaluator."""
    send = _EVALUATION_EVENT.get()
    if send is not None:
        send(state, '')


def _check_payload(value: Any) -> None:
    """Reject accidental array, frame and estimator transfer before spawning."""
    if hasattr(value, 'fit') or any(
        cls.__name__ in ('ndarray', 'DataFrame', 'Series', 'Tensor') for cls in type(value).__mro__
    ):
        raise TypeError(f'expected a run descriptor, got {type(value).__name__}')
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _check_payload(getattr(value, field.name))
    elif isinstance(value, (tuple, list, set, frozenset, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            _check_payload(item)


def _budget(config: dict, scratch_dir: str | Path) -> RunBudget:
    """Respect the watcher's pressure boundary and all visible cgroup v2 ancestors."""
    threshold = config.get('memory_watcher', {}).get('system_memory_threshold_percent')
    fraction = min(1.0, max(0.0, float(90 if threshold is None else threshold) / 100))
    memory = psutil.virtual_memory()
    available = memory.available - int(memory.total * (1 - fraction))
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    root = Path('/sys/fs/cgroup')
    groups = {root} if sys.platform == 'linux' else set()
    for path in read_cgroup_paths():
        if '..' not in path.parts and path.is_relative_to(root):
            groups.update(p for p in (path, *path.parents) if p.is_relative_to(root))
    for group in groups:
        for name in ('memory.max', 'memory.high'):
            limit = group / name
            if limit.is_file() and (value := limit.read_text().strip()) != 'max':
                used = int((group / 'memory.current').read_text())
                available = min(available, int(int(value) * fraction) - used)
        cpu = group / 'cpu.max'
        if cpu.is_file():
            quota, period = cpu.read_text().split()
            if quota != 'max':
                cpus = min(cpus, max(1, int(quota) // int(period)))
    return RunBudget(max(0, available), int(shutil.disk_usage(scratch_dir).free * 0.9), cpus)


def _lane_cpus(config: dict, cpus: int) -> int:
    evaluation = config.get('evaluation', {})
    jobs = [int(evaluation.get(key, 1)) for key in ('n_jobs', 'feature_extraction_n_jobs')]
    if any(job < 0 for job in jobs):
        return cpus
    stacking = config.get('stacking', {})
    enabled = stacking.get('enabled_classifiers')
    # RF row workers require a top-level process. Gradient Boosting gets an
    # exclusive fit lock, but KNN can use native threads during other fits.
    if max(jobs) == 1 and enabled and 'KNN' in enabled:
        native = stacking.get('knn_performance', {}).get('native_threads', 0)
        value = os.environ.get('DDOS_KNN_NATIVE_THREADS', str(native))
        if value.isdecimal():
            jobs.append(int(value))
    for name, model in config.get('models', {}).items():
        if enabled and not any(key.lower().replace('-', '_').replace(' ', '_') == name for key in enabled):
            continue
        if isinstance(model, dict):
            jobs.append(int(model.get('torch_threads', 1)) + int(model.get('data_loader_workers', 0)))
    return max(1, *jobs)


def _interpreter_bytes() -> int:
    """Budget a fresh scientific runtime without multiplying shared library RSS."""
    process = psutil.Process()
    try:
        private = process.memory_full_info().uss
        # Darwin samples showed 400 MiB child footprints versus 275 MiB
        # coordinator USS. Include allocator headroom before the first spawn.
        return private + private // 2 if sys.platform == 'darwin' else private
    except (psutil.Error, AttributeError, OSError):
        return process.memory_info().rss


def _watch_parent(parent: int) -> None:
    """Stay in the enrolled process group and fail closed if its leader is lost."""
    if sys.platform == 'linux':
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
    else:
        owner = mp.parent_process()
        if owner is None:
            raise RuntimeError('missing run coordinator')

        def watch() -> None:
            wait([owner.sentinel])
            os._exit(1)

        threading.Thread(target=watch, daemon=True).start()
    if os.getppid() != parent:
        raise RuntimeError('run coordinator exited during startup')


def _evaluate(task: RunTask, evaluate: Callable[[RunTask], None], report: Callable[[str, str], None]) -> None:
    token = _EVALUATION_EVENT.set(report)
    try:
        report('active', '')
        evaluate(task)
    finally:
        _EVALUATION_EVENT.reset(token)


def _worker(task: RunTask, evaluate: Callable[[RunTask], None], channel: Connection, parent: int) -> None:
    """Execute one admitted run and send compact events without a queue feeder."""
    with channel:
        try:
            _watch_parent(parent)
            # Estimator and extraction jobs retain their own explicit settings.
            with threadpool_limits(limits=1):
                _evaluate(task, evaluate, lambda state, identity: channel.send((state, identity)))
            channel.send(('returned', ''))
        except BaseException as exc:
            channel.send(('oom' if is_memory_exhaustion(exc) else 'error', f'{type(exc).__name__}: {exc}'[:512]))
            raise SystemExit(1) from exc


@dataclass
class _Lane:
    task: RunTask
    process: BaseProcess
    reader: Connection
    started: float
    returned: bool = False
    failure: str = ''
    oom: bool = False


@contextmanager
def _cancellation() -> Iterator[Callable[[], None]]:
    """Defer signals only until spawned handles are registered for cleanup."""
    cancelled = False

    def cancel(signum: int, frame: Any) -> None:
        nonlocal cancelled
        cancelled = True

    def check() -> None:
        if cancelled:
            raise KeyboardInterrupt('experiment run scheduling cancelled')

    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('parallel run supervision requires the main thread')
    previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield check
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _shutdown(lanes: Iterable[_Lane]) -> None:
    """Bound cancellation across all lanes, escalating for blocked native calls."""
    descendants = []
    for lane in lanes:
        if lane.process.is_alive():
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                descendants.extend(psutil.Process(lane.process.pid).children(recursive=True))
            lane.process.terminate()
    for child in descendants:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            child.terminate()
    deadline = time.monotonic() + 2
    for lane in lanes:
        process = lane.process
        process.join(max(0.0, deadline - time.monotonic()))
        if process.is_alive():
            process.kill()
            process.join(2)
        # Keep a receiver alive until exit, including in-flight status writes.
        lane.reader.close()
        process.close()
    # psutil checks creation time before signalling, avoiding PID reuse.
    for child in descendants:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            if child.is_running():
                child.kill()


def _read(lane: _Lane, notify: Callable[..., None]) -> None:
    while not lane.reader.closed and lane.reader.poll():
        try:
            state, detail = lane.reader.recv()
        except EOFError:
            lane.reader.close()
            return
        if state == 'returned':
            lane.returned = True
        elif state in ('error', 'oom'):
            lane.failure = detail
            lane.oom = state == 'oom'
        else:
            extra = {'identity': detail} if state == 'committed' else {}
            notify(lane.task.run_id, state, pid=lane.process.pid, **extra)


def _reap(active: dict[int, _Lane], baseline: dict, notify: Callable[..., None]) -> None:
    """Drain until one lane exits. A clean exit alone cannot attest completion."""
    for run_id, lane in list(active.items()):
        process = lane.process
        _read(lane, notify)
        if not wait([process.sentinel], timeout=2 if lane.failure else 0):
            if lane.failure:
                error = MemoryError if lane.oom else RuntimeError
                raise error(f'Run {run_id}: {lane.failure}')
            continue
        pid = process.pid
        if pid is None:
            raise RuntimeError('missing child process identity')
        evidence = capture_unreaped_oom(pid, baseline, lane.started)
        process.join(timeout=2)
        if process.exitcode is None:
            raise RuntimeError(f'Run {run_id} failed to terminate')
        _read(lane, notify)
        code = process.exitcode
        lane.reader.close()
        process.close()
        del active[run_id]
        if code != 0 or not lane.returned:
            reason = lane.failure or f'worker exited without success (exit code {code})'
            notify(run_id, 'failed', pid=pid, reason=reason)
            error = MemoryError if lane.oom or (evidence and evidence.get('confirmed')) else RuntimeError
            raise error(f'Run {run_id}: {reason}')
        notify(run_id, 'completed', pid=pid)


def _spawn(task: RunTask, evaluate: Callable[[RunTask], None]) -> _Lane:
    context = mp.get_context('spawn')
    reader, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_worker, name=f'Stacking-Run-{task.run_id}', args=(task, evaluate, sender, os.getpid())
    )
    try:
        process.start()
        return _Lane(task, process, reader, time.monotonic())
    except BaseException:
        reader.close()
        process.close()
        raise
    finally:
        sender.close()


def execute_runs(
    tasks: Iterable[RunTask],
    evaluate: Callable[[RunTask], None],
    *,
    config: dict,
    refresh: Callable[[RunTask], RunTask | None],
    scratch_dir: str | Path,
    shared_bytes: int = 0,
    execution_id: str = '',
    on_event: EventSink | None = None,
    budget: RunBudget | None = None,
) -> None:
    """Admit in numeric order. Refresh waiting work before allocating its lane."""
    pending = deque(sorted(tasks, key=lambda task: task.run_id))
    if not pending:
        return
    if len({task.run_id for task in pending}) != len(pending):
        raise ValueError('duplicate experiment run')
    if shared_bytes < 0 or any(min(t.private_bytes, t.scratch_bytes) < 0 for t in pending):
        raise ValueError('negative run reservation')
    execution_id = execution_id or uuid.uuid4().hex

    def notify(run_id: int, state: str, **details: Any) -> None:
        emit(execution_id, run_id, state, on_event=on_event, **details)

    limits = budget or _budget(config, scratch_dir)
    if limits.cpus < 1 or (limits.max_workers is not None and limits.max_workers < 1):
        raise ValueError('run budget must admit at least one CPU and one worker')
    cpus = _lane_cpus(config, limits.cpus)
    inline = len(pending) == 1
    overhead = 0 if inline or budget is not None else _interpreter_bytes()
    active: dict[int, _Lane] = {}
    baseline = {} if inline else capture_oom_baseline()
    for task in pending:
        if not inline:
            _check_payload(task.payload)
        notify(task.run_id, 'pending')

    def blocked(task: RunTask) -> str:
        if active:
            if task.exclusive or any(lane.task.exclusive for lane in active.values()):
                return task.exclusive or 'exclusive run in progress'
            if limits.max_workers is not None and len(active) >= limits.max_workers:
                return 'worker limit'
            if (len(active) + 1) * cpus > limits.cpus:
                return 'CPU capacity'
        current = budget or _budget(config, scratch_dir)
        private = task.private_bytes + overhead
        memory = shared_bytes + sum(lane.task.private_bytes + overhead for lane in active.values())
        disk = sum(lane.task.scratch_bytes for lane in active.values())
        if private > min(limits.memory_bytes - memory, current.memory_bytes):
            return 'memory capacity'
        if task.scratch_bytes > min(limits.scratch_bytes - disk, current.scratch_bytes):
            return 'scratch capacity'
        return ''

    def refreshed(task: RunTask) -> RunTask | None:
        selected = refresh(task)
        if selected is not None:
            if selected.run_id != task.run_id or min(selected.private_bytes, selected.scratch_bytes) < 0:
                raise ValueError('invalid refreshed run identity or reservation')
            if not inline and selected.payload is not task.payload:
                _check_payload(selected.payload)
        return selected

    if inline:
        first = pending.popleft()
        selected = refreshed(first)
        if selected is None:
            notify(first.run_id, 'cached')
            return
        if reason := blocked(selected):
            notify(selected.run_id, 'failed', reason=reason)
            raise RuntimeError(f'Run {selected.run_id} exceeds available {reason}')
        notify(selected.run_id, 'reserved', inline=True)
        try:
            _evaluate(selected, evaluate, lambda state, key: notify(first.run_id, state, identity=key))
        except BaseException as exc:
            notify(selected.run_id, 'cancelled' if isinstance(exc, KeyboardInterrupt) else 'failed', reason=str(exc))
            raise
        notify(selected.run_id, 'completed')
        return

    if sys.platform not in ('linux', 'darwin'):
        raise RuntimeError('parallel experiment runs require Linux or macOS')
    with _cancellation() as check:
        try:
            while pending or active:
                check()
                _reap(active, baseline, notify)
                while pending:
                    first = pending[0]
                    if active and (reason := blocked(first)):
                        notify(first.run_id, 'waiting', reason=reason)
                        break
                    selected = refreshed(first)
                    check()
                    if selected is None:
                        pending.popleft()
                        notify(first.run_id, 'cached')
                        continue
                    if reason := blocked(selected):
                        if active:
                            notify(first.run_id, 'waiting', reason=reason)
                            break
                        pending.popleft()
                        notify(first.run_id, 'failed', reason=reason)
                        raise RuntimeError(f'Run {first.run_id} exceeds available {reason}')
                    notify(
                        first.run_id,
                        'reserved',
                        private_bytes=selected.private_bytes + overhead,
                        shared_bytes=shared_bytes,
                        scratch_bytes=selected.scratch_bytes,
                        cpus=cpus,
                    )
                    check()
                    active[first.run_id] = _spawn(selected, evaluate)
                    pending.popleft()
                    check()
                while active:
                    check()
                    readers = [lane.reader for lane in active.values() if not lane.reader.closed]
                    wait([*readers, *(lane.process.sentinel for lane in active.values())], timeout=0.25)
                    count = len(active)
                    _reap(active, baseline, notify)
                    if len(active) < count:
                        break
                check()
        finally:
            _shutdown(active.values())
            for lane in active.values():
                notify(lane.task.run_id, 'cancelled')
            for task in pending:
                notify(task.run_id, 'cancelled')
