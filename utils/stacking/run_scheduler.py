"""Resource admission and supervision for prepared, independent Stacking runs."""

from __future__ import annotations

import ctypes
import logging
import math
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from contextvars import Context, ContextVar
from dataclasses import dataclass, fields, is_dataclass, replace
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil
from threadpoolctl import threadpool_limits

from utils import provenance
from utils.oom_restart import capture_oom_baseline, capture_unreaped_oom
from utils.oom_supervisor import is_memory_exhaustion
from utils.stacking.memory_telemetry import creation_time, owned_snapshot
from utils.stacking.run_artifacts import requires_exclusive_fit
from utils.stacking.process_titles import base_title, process_title, thread_target
from utils.stacking.cli_config import validate_training_progress_interval_minutes
from utils.stacking.run_context import (
    DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES,
    RunContext,
    current,
    lifecycle_message,
    scope,
)
from utils.stacking.run_budget import (
    RunBudget as RunBudget,
    RunTask as RunTask,
    Reservation,
    AdmissionError,
    accelerator_available,
    decide as decide,
    observed_private,
    cpu_claim,
    interpreter_private,
    observed_scratch,
    probe as probe,
    refusal,
)

if TYPE_CHECKING:
    from utils.stacking.run_demand import FitDemand


Request = tuple[tuple, int | None, int | None, str | None]
Grant = Callable[[Request], bool]
_GRANT: ContextVar[Grant | None] = ContextVar('run_grant', default=None)


class _Deferred(BaseException):
    """Bypass classifier Exception handlers so evaluation unwinds and releases its locks."""


def request_phase(
    key: tuple, *, train_rows: int | None = None, test_rows: int | None = None, dtype: Any = None
) -> None:
    """Request a synchronous grant before allocating resources for a group or fit."""
    grant = _GRANT.get()
    if grant is not None and not grant((key, train_rows, test_rows, None if dtype is None else str(dtype))):
        raise _Deferred
    if grant is not None and len(key) == 3:
        from utils.stacking.pca_replay import select_group

        select_group(key)


Notice = tuple[RunContext, list[str], str | None, str | None]
Delivery = Callable[[Notice], bool]
_DELIVER: ContextVar[Delivery | None] = ContextVar('run_delivery', default=None)


def forward_notification(messages, event_id=None, stream_id=None) -> bool:
    """Transfer text and immutable scope only. The parent owns credentials and acceptance."""
    deliver = _DELIVER.get()
    context = current()
    if deliver is None or context is None:
        return False
    lines = [messages] if isinstance(messages, str) else list(messages)
    return deliver((context, lines, event_id, stream_id))


EventSink = Callable[[dict], None]
_EVALUATION_EVENT: ContextVar[Callable[[str, str], None] | None] = ContextVar('run_event', default=None)


def emit(execution_id: str, run_id: int, state: str, *, on_event: EventSink | None = None, **details: Any) -> None:
    """Deliver one ordered lifecycle record from the sole output owner."""
    event = dict(execution_id=execution_id, run_id=run_id, state=state, pid=os.getpid())
    event.update(details)
    event.setdefault('scope', 'experiment' if event.get('identity') else 'run' if run_id else 'shared')
    event.setdefault('role', 'Coordinator')
    event.setdefault('phase', state)
    event.setdefault('attempt', 1)
    event['event_schema'] = 2
    if on_event is None:
        write_event(event)
    else:
        on_event(event)


def write_event(event: dict) -> None:
    """Send a complete, already scoped line through the existing timestamped log sink."""
    Context().run(sys.stdout.write, lifecycle_message(event) + '\n')
    sys.stdout.flush()


class _Progress:
    """One monotonic cadence per waiting or predicting run, independent of admission retries."""

    def __init__(self, config: dict):
        key = 'training_progress_interval_minutes'
        minutes = config.get('evaluation', {}).get(key, DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES)
        self.interval = 60 * validate_training_progress_interval_minutes(minutes, f'evaluation.{key}', math=math)
        self.timers: dict[int, tuple[tuple, float, float]] = {}

    def update(self, run: int, signature: tuple, now: float) -> float | None:
        """Return elapsed phase seconds at a transition or one due update, skipping missed ticks."""
        previous = self.timers.get(run)
        start = now
        if previous and previous[0] == signature:
            _, start, last = previous
            if now - last < self.interval:
                return None
        self.timers[run] = signature, start, now
        return now - start

    def clear(self, run: int) -> None:
        """Drop the previous phase even when the same identity retries."""
        self.timers.pop(run, None)


def report_commit(identity: str) -> None:
    """Notify the owner only after the run-local transaction is durable."""
    send = _EVALUATION_EVENT.get()
    if send is not None:
        send('committed', identity)


def report_phase(state: str) -> None:
    """Report progress from an inline or spawned evaluator."""
    send = _EVALUATION_EVENT.get()
    if send is not None:
        value = current()
        send(state, value.identity if value else '')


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


def _budget(config: dict, scratch_dir: str | Path, output_dir: str | Path | None = None) -> RunBudget:
    return probe(config, scratch_dir, output_dir)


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
    if sys.platform == 'linux' and (anonymous := interpreter_private(process.pid)):
        return anonymous
    try:
        private = process.memory_full_info().uss
        # Darwin samples showed 400 MiB child footprints versus 275 MiB
        # coordinator USS. Include allocator headroom before the first spawn.
        return private + private // 2 if sys.platform == 'darwin' else private
    except (psutil.Error, AttributeError, OSError):
        return process.memory_info().rss


def _watch_parent(parent: int, run_id: int) -> None:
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

        threading.Thread(target=thread_target(watch, 'Watcher', run_id), daemon=True).start()
    if os.getppid() != parent:
        raise RuntimeError('run coordinator exited during startup')


def _evaluate(
    task: RunTask,
    evaluate: Callable[[RunTask], None],
    report: Callable[[str, str], None],
    grant: Grant,
    context: RunContext,
    title: str | None,
    delivery: Delivery | None,
) -> None:
    from utils.stacking.run_sinks import contextual_streams

    delivery_token = _DELIVER.set(delivery)
    token = _EVALUATION_EVENT.set(report)
    grant_token = _GRANT.set(grant)
    try:
        with scope(context), process_title(title, context.role, task.run_id), contextual_streams():
            report('active', '')
            evaluate(task)
    finally:
        _DELIVER.reset(delivery_token)
        _GRANT.reset(grant_token)
        _EVALUATION_EVENT.reset(token)


def _worker(
    task: RunTask,
    evaluate: Callable[[RunTask], None],
    channel: Connection,
    parent: int,
    context: RunContext,
    title: str | None,
    notifications: bool,
    relay: bool = False,
) -> None:
    """Execute one admitted run and send compact events without a queue feeder."""
    # Heartbeat threads and the main fit thread share one ordered duplex pipe.
    lock = threading.Lock()

    def send(state: str, detail: Any) -> None:
        with lock:
            channel.send((state, detail))

    def forward(notice: Notice) -> bool:
        with lock:
            channel.send(('notification', notice))
            return channel.recv() is True

    def grant(request: Request) -> bool:
        with lock:
            return exchange(request)

    def exchange(request: Request) -> bool:
        channel.send(('grant', (request, None)))
        answer = channel.recv()
        if isinstance(answer, str):
            # Query in the actual evaluator, never create a coordinator CUDA context.
            channel.send(('grant', (request, accelerator_available(answer))))
            answer = channel.recv()
        return answer is True

    with channel:
        try:
            _watch_parent(parent, task.run_id)
            # Estimator and extraction jobs retain their own explicit settings.
            transport = (lambda message: send(message["status"], message["event"])) if relay else None
            with threadpool_limits(limits=1), provenance.relay_augmentation(transport):
                _evaluate(task, evaluate, send, grant, context, title, forward if notifications else None)
            send('returned', '')
        except _Deferred:
            send('deferred', '')
        except BaseException as exc:
            send('oom' if is_memory_exhaustion(exc) else 'error', f'{type(exc).__name__}: {exc}'[:512])
            raise SystemExit(1) from exc


@dataclass
class _Lane:
    task: RunTask
    process: BaseProcess
    reader: Connection
    started: float
    current: RunTask
    created: float | None = None
    deferred: bool = False
    probing: bool = False
    baseline: int | None = None
    returned: bool = False
    failure: str = ''
    oom: bool = False
    delivery: Delivery | None = None
    prediction: str | None = None
    granted_key: tuple | None = None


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


def _read(lane: _Lane, notify: Callable[..., None], grant: Callable[[_Lane, Request, int | None], bool | str]) -> None:
    while not lane.reader.closed and lane.reader.poll():
        try:
            state, detail = lane.reader.recv()
        except EOFError:
            lane.reader.close()
            return
        if state == 'augmentation_evidence':
            provenance.accept_augmentation(detail)
        elif state == 'grant':
            lane.reader.send(grant(lane, *detail))
        elif state == 'notification':
            if detail[0].run_id != lane.task.run_id:
                raise RuntimeError('notification run does not match evaluator')
            lane.reader.send(bool(lane.delivery and lane.delivery(detail)))
        elif state == 'deferred':
            lane.deferred = True
        elif state == 'returned':
            lane.returned = True
        elif state in ('error', 'oom'):
            lane.failure = detail
            lane.oom = state == 'oom'
        else:
            if state == 'active' and lane.process.pid is not None:
                lane.baseline = observed_private(lane.process.pid, expected_start=lane.created)
            extra = {'identity': detail} if detail else {}
            notify(lane.task.run_id, state, pid=lane.process.pid, **extra)


def _reap(
    active: dict[int, _Lane],
    baseline: dict,
    notify: Callable[..., None],
    grant: Callable[[_Lane, Request, int | None], bool | str],
    retry: dict[int, RunTask],
) -> None:
    """Drain until one lane exits. A clean exit alone cannot attest completion."""
    for run_id, lane in list(active.items()):
        process = lane.process
        _read(lane, notify, grant)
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
        _read(lane, notify, grant)
        code = process.exitcode
        lane.reader.close()
        process.close()
        del active[run_id]
        if code == 0 and lane.deferred:
            retry[run_id] = lane.task
            notify(run_id, 'deferred', pid=pid)
            continue
        if code != 0 or not lane.returned:
            reason = lane.failure or f'worker exited without success (exit code {code})'
            notify(run_id, 'failed', pid=pid, reason=reason)
            error = MemoryError if lane.oom or (evidence and evidence.get('confirmed')) else RuntimeError
            raise error(f'Run {run_id}: {reason}')
        notify(run_id, 'completed', pid=pid)


def _spawn(task: RunTask, evaluate: Callable[[RunTask], None], label: RunContext, delivery: Delivery | None) -> _Lane:
    context = mp.get_context('spawn')
    reader, sender = context.Pipe(duplex=True)
    process = context.Process(
        target=_worker,
        name=f'Stacking-Run-{task.run_id}',
        args=(
            replace(task, phases={}),
            evaluate,
            sender,
            os.getpid(),
            label,
            base_title(),
            delivery is not None,
            provenance.enabled(),
        ),
    )
    try:
        process.start()
        return _Lane(
            task, process, reader, time.monotonic(), task, created=creation_time(process.pid), delivery=delivery
        )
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
    delivery: Delivery | None = None,
    budget: RunBudget | None = None,
    output_dir: str | Path | None = None,
    refine: Callable[[RunTask, tuple, int, int, str], FitDemand] | None = None,
    alternatives: Callable[[RunTask], Iterable[tuple[tuple, RunTask, RunTask]]] | None = None,
    on_drained: Callable[[RunTask], RunTask | None] | None = None,
    on_refusal: Callable[[RunTask, tuple | None, dict], RunTask | None] | None = None,
) -> None:
    """Admit in numeric order. Refresh queued and suspended work before granting a lane."""
    pending = deque(sorted(tasks, key=lambda task: task.run_id))
    if not pending:
        return
    requested = len(pending)
    if len({task.run_id for task in pending}) != requested:
        raise ValueError('duplicate experiment run')
    if requested > 1 and sys.platform not in ('linux', 'darwin'):
        raise RuntimeError('parallel experiment runs require Linux or macOS')
    execution_id = execution_id or uuid.uuid4().hex

    attempts: dict[int, int] = {}
    roles: dict[int, str] = {}
    active: dict[int, _Lane] = {}
    parked: dict[int, RunTask] = {}
    progress = _Progress(config)
    revision = 0
    started: set[int] = set()

    def label(task: RunTask, role: str) -> RunContext:
        return replace(
            current() or RunContext(),
            execution_id=execution_id,
            run_id=task.run_id,
            role=role,
            phase='evaluation',
            identity='',
            attempt=attempts[task.run_id],
        )

    def notify(run_id: int, state: str, **details: Any) -> None:
        nonlocal revision
        if state in ('prediction', 'prediction_shared_input'):
            lane = active.get(run_id)
            if lane is not None:
                current_task = lane.current
                # All fit peaks contain both live inputs and retained model state.
                # Keep distance chunks, votes, metrics and publication workspace reserved.
                duplicate = 0
                if state == 'prediction_shared_input' and current_task.details.get('phase') == 'fit':
                    duplicate = current_task.details.get('retained_input_bytes', 0)
                lane.current = replace(
                    current_task,
                    private_bytes=current_task.private_bytes - duplicate,
                    details={**current_task.details, 'retained_input_bytes': 0},
                )
                lane.prediction = details.get('identity', '')
                progress.update(run_id, ('prediction', lane.prediction), time.monotonic())
                details.update(
                    shared_input_bytes=duplicate, reserved_private_bytes=lane.current.private_bytes + overhead
                )
            state = 'prediction'
        elif state not in ('waiting', 'heartbeat'):
            progress.clear(run_id)
            if run_id in active:
                active[run_id].prediction = None
        if state in ('phase_granted', 'prediction', 'committed', 'completed', 'deferred'):
            revision += 1
        if state == 'waiting':
            # Poll capacity without flooding logs or repeatedly reading queued caches.
            resources = details['resources']
            candidate = resources['details']
            fields = ('feature_set', 'classifier', 'hyperparameters_enabled', 'augmentation_ratio', 'peak_phase')
            signature = (details['reason'], *(candidate.get(key) for key in fields))
            elapsed = progress.update(run_id, signature, time.monotonic())
            if elapsed is None:
                return
            details['elapsed_seconds'] = elapsed
            details.update(
                phase=candidate.get('phase', 'waiting'),
                retry='phase change, worker exit or two seconds',
                resources={
                    key: value for key, value in resources.items() if key not in ('details', 'evidence', 'memory')
                },
            )
            components = (
                'metadata_bytes',
                'synthetic_source_bytes',
                'full_matrix_bytes',
                'selected_matrix_bytes',
                'phase_bytes',
            )
            details['resources']['details'] = {key: candidate.get(key) for key in (*fields, *components)}
            details['resources']['evidence'] = {
                key: resources['evidence'].get(key)
                for key in ('threshold_percent', 'host_headroom_bytes', 'memory_limiter', 'cgroups')
            }
            logging.getLogger(__name__).debug('Run %s admission %s', run_id, details['resources'])
        if state == 'active':
            started.add(run_id)
        elif state in ('completed', 'runnable_finished', 'deferred', 'failed', 'cancelled'):
            started.discard(run_id)
        details.update(attempt=attempts.get(run_id, 1), role=roles.get(run_id, 'Coordinator'))
        if state == 'completed' and run_id in parked:
            state = 'slice_completed'
        emit(execution_id, run_id, state, on_event=on_event, **details)

    for task in pending:
        if requested > 1:
            _check_payload(task.payload)
        notify(task.run_id, 'pending')
    overhead = (budget.interpreter_bytes if budget else _interpreter_bytes()) if requested > 1 else 0
    coordinator_created = creation_time(os.getpid())
    retry: dict[int, RunTask] = {}
    denied_memory: dict[int, tuple[tuple, RunTask]] = {}
    restarted: set[int] = set()

    def admission(
        task: RunTask,
        *,
        inline: bool = False,
        proposed: RunTask | None = None,
        pid: int | None = None,
        baseline: int | None = None,
        accelerator_free: int | None = None,
    ) -> dict:
        def sample(current: RunTask, owner: int | None, initial: int | None) -> Reservation:
            runtime = 0 if inline else overhead
            if owner is None or budget is not None:
                return Reservation(current, runtime)
            expected = coordinator_created if inline else active[current.run_id].created
            usage = observed_private(owner, expected_start=expected)
            # Growth can include unrelated allocations or retained arenas.
            # Only the verified startup floor can offset runtime overhead.
            credit = min(runtime, usage, initial or 0)
            return Reservation(current, runtime, credit, observed_scratch(scratch_dir, current), usage)

        def samples() -> list[Reservation]:
            return [
                sample(lane.current, lane.process.pid, lane.baseline)
                for lane in active.values()
                if lane.task.run_id != task.run_id
            ] + [sample(task, pid, baseline)]

        # Bracket the headroom probe. A disappeared worker, shrinking spill
        # file or failed observation never retains a stale high credit.
        before = samples()
        limits = budget or _budget(config, scratch_dir, output_dir)
        peers = [
            replace(
                a,
                observed=min(a.observed, b.observed),
                scratch_used=min(a.scratch_used, b.scratch_used),
                measured=b.measured,
            )
            for a, b in zip(before, samples(), strict=True)
        ]
        claim = peers.pop()
        if proposed is not None:
            peers.append(Reservation(proposed, overhead))
        if budget is None:
            peers = [replace(r, cpus=cpu_claim(r.task, config, limits.cpus, spawned=True)) for r in peers]
        if budget is None and task.accelerator_bytes:
            limits = replace(limits, accelerator_bytes=accelerator_free)
        result = decide(
            task,
            budget=limits,
            shared_bytes=shared_bytes,
            overhead=claim.overhead,
            cpus=(
                _lane_cpus(config, limits.cpus)
                if budget is not None
                else cpu_claim(task, config, limits.cpus, spawned=not inline)
            ),
            observed=claim.observed,
            scratch_used=claim.scratch_used,
            measured=claim.measured,
            active=peers,
        )
        result.update(
            requested_workers=requested,
            admitted_workers=len(active) + int(inline and result['allowed']),
            projected_workers=len(peers) + 1,
            peer_private_bytes={r.task.run_id: r.task.private_bytes + r.overhead for r in peers},
            active_workers=len(started),
        )
        return result

    def phase(
        original: RunTask,
        request: Request,
        pid: int,
        *,
        initial: int | None,
        inline: bool = False,
        accelerator_free: int | None = None,
    ) -> tuple[RunTask, dict]:
        key, train, test, dtype = request
        demand = original.phases[key]
        if refine is not None and train is not None and test is not None and dtype is not None:
            demand = refine(original, key, train, test, dtype)
        current = replace(
            original,
            private_bytes=demand.private_bytes,
            scratch_bytes=demand.scratch_bytes,
            resident_bytes=demand.resident_bytes,
            accelerator_bytes=demand.accelerator_bytes,
            details=demand.details,
        )
        if inline and budget is None and current.accelerator_bytes:
            accelerator_free = accelerator_available(current.details.get('device', ''))
        result = admission(current, inline=inline, pid=pid, baseline=initial, accelerator_free=accelerator_free)
        # Measure only at the explicit preparation/fit boundary. A proposal
        # has no process. Inline execution uses the coordinator once.
        result['memory'] = owned_snapshot(
            [
                (
                    'Inline' if inline else 'Coordinator',
                    original.run_id if inline else None,
                    os.getpid(),
                    coordinator_created,
                ),
                *(('Evaluator', run_id, lane.process.pid, lane.created) for run_id, lane in active.items()),
            ]
        )
        state = 'phase_granted' if result['allowed'] else 'phase_denied'
        notify(
            original.run_id,
            state,
            pid=pid,
            phase_key=key,
            phase='fit' if train is not None else 'prepare',
            train_rows=train,
            test_rows=test,
            dtype=dtype,
            reason=result['reason'],
            resources=result,
        )
        return current, result

    def grant(lane: _Lane, request: Request, available: int | None) -> bool | str:
        assert lane.process.pid is not None
        demand = lane.task.phases[request[0]]
        if budget is None and demand.accelerator_bytes and not lane.probing:
            lane.probing = True
            return demand.details.get('device', '')
        lane.probing = False
        current, result = phase(lane.task, request, lane.process.pid, initial=lane.baseline, accelerator_free=available)
        if result['allowed']:
            lane.current = current
            lane.granted_key = request[0]
            return True
        if result['reason'] == 'memory capacity' and current.run_id not in restarted and current.run_id not in parked:
            denied_memory[current.run_id] = request[0], current
        # Keep the previous allocation until the worker has unwound and exited.
        return False

    def refreshed(first: RunTask) -> RunTask | None:
        selected = refresh(first)
        if selected is None:
            notify(first.run_id, 'cached')
        elif selected.run_id != first.run_id:
            raise ValueError('invalid refreshed run identity')
        elif requested > 1 and selected.payload is not first.payload:
            _check_payload(selected.payload)
        return selected

    def reserved(task: RunTask, result: dict, inline: bool) -> None:
        roles[task.run_id] = 'Inline' if inline else 'Evaluator'
        attempts[task.run_id] = attempts.get(task.run_id, 0) + 1
        result['admitted_workers'] = len(active) + 1
        notify(
            task.run_id,
            'reserved',
            inline=inline,
            resources=result,
            shared_bytes=shared_bytes,
            private_bytes=task.private_bytes + result['overhead_bytes'],
            scratch_bytes=task.scratch_bytes,
            cpus=result['lane_cpus'],
            requested_workers=requested,
            admitted_workers=result['admitted_workers'],
        )

    def isolated(task: RunTask) -> tuple[tuple | None, dict] | None:
        device = (
            accelerator_available(task.details.get('device', '')) if task.accelerator_bytes and not budget else None
        )
        result = admission(task, inline=True, accelerator_free=device)
        if not result['allowed']:
            if on_refusal is not None:
                return None, result
            notify(task.run_id, 'failed', reason=result['reason'], resources=result)
            raise refusal(task.run_id, result)
        reserved(task, result, True)
        initial = 0 if budget is not None else observed_private(os.getpid(), expected_start=coordinator_created)
        denied: dict = {}
        denied_key: tuple | None = None

        # The coordinator blocks inside inline evaluation. Only this path needs a thread.
        stop = threading.Event()
        reporter: threading.Thread | None = None

        def stop_reporting() -> None:
            nonlocal reporter
            if reporter is not None:
                stop.set()
                reporter.join()
                reporter = None

        def inline_report(state: str, identity: str) -> None:
            nonlocal reporter
            stop_reporting()
            notify(task.run_id, state, **({'identity': identity} if identity else {}))
            if state not in ('prediction', 'prediction_shared_input'):
                return
            start = time.monotonic()
            stop.clear()

            def tick() -> None:
                while not stop.wait(min(progress.interval, threading.TIMEOUT_MAX)):
                    notify(
                        task.run_id,
                        'heartbeat',
                        phase='prediction',
                        identity=identity,
                        elapsed_seconds=time.monotonic() - start,
                    )

            thread = threading.Thread(target=tick, name='Stacking-Inline-Prediction', daemon=True)
            try:
                thread.start()
            except RuntimeError:
                notify(task.run_id, 'warning', reason='Inline prediction heartbeat unavailable')
                return
            reporter = thread

        def inline_grant(request: Request) -> bool:
            nonlocal denied_key
            stop_reporting()
            try:
                _, decision = phase(task, request, os.getpid(), initial=initial, inline=True)
            except Exception as error:
                # A failing probe or estimator is not a recoverable classifier error.
                raise _Deferred from error
            if not decision['allowed']:
                denied_key = request[0]
                denied.update(decision)
                return False
            return True

        try:
            _evaluate(
                task,
                evaluate,
                inline_report,
                inline_grant,
                label(task, 'Inline'),
                base_title(),
                delivery,
            )
        except _Deferred as deferred:
            if deferred.__cause__ is not None:
                notify(task.run_id, 'failed', reason=type(deferred.__cause__).__name__)
                raise deferred.__cause__ from None
            if on_refusal is not None and denied_key is not None:
                # Evaluate again only after all original reservations and model locks unwind.
                started.discard(task.run_id)
                return denied_key, denied
            notify(task.run_id, 'failed', reason=denied['reason'])
            raise refusal(task.run_id, denied) from None
        except BaseException as exc:
            notify(task.run_id, 'cancelled' if isinstance(exc, KeyboardInterrupt) else 'failed', reason=str(exc))
            raise
        finally:
            stop_reporting()
        return None

    def sequential(task: RunTask) -> None:
        retried = False
        while True:
            denial = isolated(task)
            if denial is None:
                started.discard(task.run_id)
                replacement = on_drained(task) if retried and on_drained is not None else None
                if replacement is None:
                    notify(task.run_id, 'runnable_finished' if retried else 'completed')
                    return
            else:
                assert on_refusal is not None
                retried = True
                replacement = on_refusal(task, *denial)
            if replacement is None:
                return
            if replacement.run_id != task.run_id:
                raise RuntimeError('isolated retry changed run identity')
            task = replacement

    def heartbeat(lane: _Lane, elapsed: float) -> None:
        """Observe a long prediction without issuing or extending a grant."""
        try:
            snapshot = admission(lane.current, pid=lane.process.pid, baseline=lane.baseline)
        except (AdmissionError, OSError, ValueError, psutil.Error):
            snapshot = {}
        notify(
            lane.task.run_id,
            'heartbeat',
            phase='prediction',
            elapsed_seconds=elapsed,
            identity=lane.prediction,
            pid=lane.process.pid,
            reserved_private_bytes=lane.current.private_bytes + overhead,
            required_memory_bytes=snapshot.get('required_memory_bytes'),
            available_memory_bytes=snapshot.get('available_memory_bytes'),
            classifier=lane.current.details.get('classifier'),
            feature_set=lane.current.details.get('feature_set'),
            augmentation_ratio=lane.current.details.get('augmentation_ratio'),
        )

    # A short assignment is never the owner of the pending queue. Reconcile
    # the original after its worker exits, even if a later grant was denied.
    bypassed: set[int] = set()
    choices: dict[int, tuple[RunTask, list[tuple[tuple, RunTask, RunTask]]]] = {}

    def backfill(task: RunTask, blocked: RunTask, result: dict) -> RunTask | None:
        """Inspect a bounded list once per queue revision. Never grant from a forecast."""
        run = task.run_id
        if alternatives is None or run in bypassed or result['reason'] != 'memory capacity':
            return None
        if any(
            lane.granted_key and len(lane.granted_key) == 4 and requires_exclusive_fit(lane.granted_key[3], config)
            for lane in active.values()
        ):
            result['backfill_reason'] = 'exclusive fit'
            return None
        if run not in choices or choices[run][0] is not task:
            choices[run] = task, list(alternatives(task))
        # Peers, including shared pages, remain charged. This bound only
        # rejects impossible proposals. Both phases still need fresh checks.
        remaining = result['available_memory_bytes'] - result['unconsumed_private_bytes'] + blocked.private_bytes
        result['backfill_remaining_bytes'] = remaining
        attempts: list[dict] = []
        result['backfill_attempts'] = attempts
        if not choices[run][1]:
            result['backfill_reason'] = 'no independent modeled candidate'
        for key, proposal, fit in choices[run][1]:
            if proposal.run_id != run or fit.run_id != run or key not in proposal.phases:
                raise ValueError('invalid backfill identity')
            attempt = dict(
                key=key,
                prepare_bytes=proposal.private_bytes + proposal.resident_bytes,
                fit_bytes=fit.private_bytes + fit.resident_bytes,
            )
            attempts.append(attempt)
            # An identical combination can share an advisory lock across runs.
            if any(lane.granted_key == key for lane in active.values()):
                attempt['reason'] = 'combination lock'
                continue
            if run in denied_memory and denied_memory[run][0] == key:
                attempt['reason'] = 'previously denied'
                continue
            if max(proposal.private_bytes + proposal.resident_bytes, fit.private_bytes) > remaining:
                attempt['reason'] = 'memory lower bound'
                continue
            decision = admission(proposal)
            attempt['phase'] = 'prepare'
            if decision['allowed']:
                attempt['phase'] = 'fit'
                decision = admission(fit)
            attempt.update(
                reason=decision['reason'],
                required_bytes=decision['required_memory_bytes'],
                available_bytes=decision['available_memory_bytes'],
            )
            if not decision['allowed']:
                continue
            _check_payload(proposal.payload)
            parked[run] = task
            bypassed.add(run)
            del choices[run]
            notify(run, 'backfill', phase_key=key, reason=result['reason'], attempts=attempts)
            return proposal
        return None

    def parallel(first: RunTask) -> None:
        baseline = capture_oom_baseline()
        with _cancellation() as check:
            try:
                selected: RunTask | None = first
                while selected or active:
                    check()
                    while selected is not None:
                        result = admission(selected)
                        if not result['allowed']:
                            original = parked.pop(selected.run_id, selected)
                            if selected.run_id in denied_memory:
                                retry[selected.run_id] = original
                            else:
                                pending.appendleft(original)
                            notify(selected.run_id, 'waiting', reason=result['reason'], resources=result)
                            if not active:
                                retry[selected.run_id] = pending.popleft()
                            break
                        reserved(selected, result, False)
                        check()
                        active[selected.run_id] = _spawn(selected, evaluate, label(selected, 'Evaluator'), delivery)
                        check()
                        selected = next_candidate()
                    if not active:
                        break
                    count = len(active)
                    previous = revision
                    deadline = time.monotonic() + 2.0
                    while len(active) == count:
                        check()
                        readers = [lane.reader for lane in active.values() if not lane.reader.closed]
                        wait([*readers, *(lane.process.sentinel for lane in active.values())], timeout=0.25)
                        _reap(active, baseline, notify, grant, retry)
                        for run in sorted(parked.keys() - active.keys(), reverse=True):
                            if run in denied_memory:
                                retry[run] = parked.pop(run)
                            else:
                                retry.pop(run, None)
                                pending.appendleft(parked.pop(run))
                        for lane in active.values():
                            if lane.prediction is not None:
                                elapsed = progress.update(
                                    lane.task.run_id, ('prediction', lane.prediction), time.monotonic()
                                )
                                if elapsed is not None:
                                    heartbeat(lane, elapsed)
                        if (pending or retry) and (revision != previous or time.monotonic() >= deadline):
                            break
                    check()
                    selected = next_candidate() if active else None
            finally:
                _shutdown(active.values())
                for run_id in active:
                    notify(run_id, 'cancelled')

    def next_candidate() -> RunTask | None:
        # A deferred worker has exited. Allow one concurrent restart only if
        # both the denied peak and startup now fit. Every phase still needs a grant.
        while retry:
            run = min(retry)
            if run not in denied_memory:
                return None
            key, denied = denied_memory[run]
            task = retry[run]
            if alternatives is not None:
                updated = refreshed(task)
                if updated is None:
                    del retry[run], denied_memory[run]
                    continue
                task = retry[run] = updated
            checks = (denied, task) if key in task.phases else (task,)
            for candidate in checks:
                result = admission(candidate)
                if not result['allowed']:
                    if proposal := backfill(task, candidate, result):
                        del retry[run]
                        return proposal
                    notify(run, 'waiting', reason=result['reason'], resources=result)
                    return None
            del denied_memory[run]
            restarted.add(run)
            if selected := refreshed(retry.pop(run)):
                return selected
        while pending:
            task = pending[0]
            result = admission(task)
            if result['allowed']:
                if selected := refreshed(pending.popleft()):
                    return selected
                continue
            if alternatives is not None and result['reason'] == 'memory capacity':
                updated = refreshed(task)
                if updated is None:
                    pending.popleft()
                    continue
                if updated is not task:
                    task = pending[0] = updated
                    result = admission(task)
                    if result['allowed']:
                        return pending.popleft()
                if proposal := backfill(task, task, result):
                    pending.popleft()
                    return proposal
            notify(task.run_id, 'waiting', reason=result['reason'], resources=result)
            break
        return None

    try:
        while pending or retry:
            # Remaining retries run alone. Isolated refusals are terminal unless
            # the owner reconciles durable rows and returns bounded work.
            replay = bool(retry)
            first = retry.pop(min(retry)) if replay else pending.popleft()
            selected = refreshed(first)
            if selected is None:
                continue
            if not replay and pending:
                one = admission(selected)
                pair = admission(pending[0], proposed=selected) if one['allowed'] else one
                if pair['allowed']:
                    parallel(selected)
                    continue
                waiting = pending[0] if one['allowed'] else selected
                notify(waiting.run_id, 'waiting', reason=pair['reason'], resources=pair)
                # A standalone preparation can become a smaller fit. Retain a
                # separate coordinator so grants and capacity stay observable.
                if (
                    one['allowed']
                    and selected.details.get('phase') == 'prepare'
                    and pair['reason'] != 'worker limit'
                    and selected.phases
                ):
                    notify(first.run_id, 'staggered', reason=pair['reason'], inline=False)
                    parallel(selected)
                    continue
                notify(first.run_id, 'fallback', reason=pair['reason'], inline=True)
            elif replay:
                notify(first.run_id, 'fallback', reason='phase retry in isolation', inline=True)
            sequential(selected)
    finally:
        for task in (*retry.values(), *pending):
            notify(task.run_id, 'cancelled')
