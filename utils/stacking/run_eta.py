"""Display-only pending experiment ETA for sequential and spawned Stacking workers."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic
from typing import Any, List, Optional


@dataclass
class ExperimentProgress:
    """Attempt-local timing. Only formatted values cross the worker queue."""

    runtime: Any
    task: dict
    pending: Callable[[], str]
    started: Optional[float]
    fit_started: Optional[float] = None
    periodic: Optional[dict] = None
    worker_state: Optional[dict] = None

    def position(self) -> tuple:
        return (
            self.task.get("eta_position", self.task.get("feature_local_position")),
            self.task.get("eta_total", self.task.get("feature_local_total")),
        )

    def begin_fit(self) -> None:
        self.fit_started = monotonic()

    def snapshot(self, phase: str, status: str) -> dict:
        runtime, task = self.runtime, self.task
        now = monotonic()
        elapsed = (
            runtime.calculate_execution_time(max(0, now - self.started)) if self.started is not None else "unavailable"
        )
        source = "unavailable"
        scope = "remaining experiment"
        seconds: Optional[float] = None
        if status == "Recovered" and phase == "Cache persistence":
            elapsed = "unavailable"
            scope = "cached result"
            seconds, source = 0, "recovered"
        elif (phase == "Explainability" and status in ("Skipped", "Completed")) or (
            phase == "Experiment" and status == "Completed"
        ):
            seconds, source = 0, "completed"
        elif (phase in ("Model preparation", "Training") and status in ("Started", "Completed")) or (
            phase == "Training"
            and status == "Skipped (persisted model)"
            and task.get("experiment_mode") == "legacy_original_training_augmented_testing"
            and not self.worker_state
        ):
            # Historical elapsed_time_s stops at prediction, before metrics and persistence.
            total = runtime.resolve_pending_task_duration(task)
            spent = max(0, now - self.fit_started) if self.fit_started is not None else 0
            seconds = remaining_seconds(total, spent)
            if seconds is not None:
                scope = "remaining experiment (through prediction)"
                source = historical_source(runtime, task)
        label = runtime.calculate_execution_time(seconds) if seconds is not None else "unavailable"
        return {
            "elapsed": elapsed,
            "position": self.position(),
            "eta": "<1s" if label == "0s" and seconds else label,
            "previous_run_duration_label": task.get("previous_run_duration_label", "unavailable"),
            "eta_pending_run_experiments_label": (
                resolve_eta_pending_run_experiments_label(
                    self.worker_state,
                    persisted_id=task["global_id"],
                    format_eta_pending_run_experiments_label=runtime.format_eta_pending_run_experiments_label,
                )
                if self.worker_state is not None and phase == "Cache persistence" and status == "Completed"
                else self.pending()
            ),
            "estimated_finish_time": (
                runtime.format_estimated_finish_time_suffix(seconds) or " | Estimated Finish Time: unavailable"
            ),
            "scope": scope,
            "source": source,
        }


def remaining_seconds(total: Optional[float], elapsed: float) -> Optional[float]:
    """An exhausted historical estimate does not establish completion."""
    return total - elapsed if total is not None and total > elapsed else None


def historical_source(runtime: Any, task: dict) -> str:
    """Follow resolve_pending_task_duration precedence without promoting a fallback."""
    if runtime.resolve_runtime_elapsed_seconds(task.get("previous_run_duration_seconds")) is not None:
        return "previous run"
    if task.get("eta_runtime_estimate_source") == "classifier_average":
        return "classifier average"
    return "historical combination runtime estimate"


progress: ContextVar[Optional[ExperimentProgress]] = ContextVar("experiment_progress", default=None)


@contextmanager
def experiment_progress(runtime: Any, task: dict, pending: Callable[[], str]) -> Iterator[ExperimentProgress]:
    """Restore the enclosing attempt on success, skip, cancellation or failure."""
    value = ExperimentProgress(runtime, task, pending, monotonic())
    token = progress.set(value)
    try:
        yield value
    finally:
        progress.reset(token)


def snapshot(phase: str, status: str) -> dict:
    """Freeze the event before dispatch, independently of future worker activity."""
    active = progress.get()
    return active.snapshot(phase, status) if active else {}


def periodic_snapshot() -> dict:
    """The reporter invokes its notification callback synchronously under the report lock."""
    active = progress.get()
    return (active.periodic or {}) if active else {}


def fields(event: dict, *, initial: bool = False) -> str:
    """Render the same snapshot for detached logs and result notifications."""
    elapsed = f" | Elapsed: {event.get('elapsed', 'unavailable')}"
    return (
        f"{' | Initial' if initial else elapsed + ' |'} ETA: {event.get('eta', 'unavailable')}"
        f" | Previous Run Duration: {event.get('previous_run_duration_label', 'unavailable')}"
        f" | ETA Pending Run Experiments: {event.get('eta_pending_run_experiments_label', 'unavailable')}"
        f"{elapsed if initial else ''}"
        f"{event.get('estimated_finish_time') or ' | Estimated Finish Time: unavailable'}"
        f" | ETA scope: {event.get('scope', 'remaining experiment')} | ETA Source: {event.get('source', 'unavailable')}"
    )


def sequential_pending(runtime: Any, tasks: Optional[list]) -> Callable[[], str]:
    """The cache-filtered list only shrinks. Reuse its label across phases and recovered rows."""
    count = -1
    label = "unavailable"

    def pending() -> str:
        nonlocal count, label
        if tasks is not None and len(tasks) != count:
            label = runtime.build_eta_pending_run_experiments_label(tasks)
            count = len(tasks)
        return label

    return pending


def _pending_work(durations: Iterable[Optional[float]]) -> tuple[float, int]:
    """Accumulate known seconds in task order and count missing durations."""
    total_seconds = 0.0
    unknown_count = 0
    for duration_seconds in durations:
        if duration_seconds is None:
            unknown_count += 1
        else:
            total_seconds += float(duration_seconds)
    return total_seconds, unknown_count


def format_eta_pending_run_experiments_label(
    duration_seconds: Optional[float], unknown_count: int = 0, *, calculate_execution_time: Callable[[int, float], str]
) -> str:
    """
    Format a pending-run historical duration total for progress output.

    :param duration_seconds: Sum of trusted pending experiment durations.
    :param unknown_count: Count of pending experiments without trusted duration.
    :return: Duration label or unavailable.
    """
    if duration_seconds is None or (unknown_count > 0 and duration_seconds <= 0):
        return f"unavailable ({unknown_count} without estimates)" if unknown_count else "unavailable"
    duration = calculate_execution_time(0, duration_seconds)
    if unknown_count > 0:
        return f"{duration} (partial estimated serial work; {unknown_count} without estimates)"
    return f"{duration} (estimated serial work at snapshot)" if duration_seconds > 0 else duration


def build_eta_pending_run_experiments_label(
    tasks: List[dict],
    *,
    resolve_pending_task_duration: Callable[[dict], Optional[float]],
    format_eta_pending_run_experiments_label: Callable[[Optional[float], int], str],
) -> str:
    """
    Build the pending-run duration label from already annotated task descriptors.

    :param tasks: Pending task descriptors still belonging to current logical run.
    :return: Duration label or unavailable.
    """
    total_seconds, unknown_count = _pending_work(resolve_pending_task_duration(task) for task in tasks)
    return format_eta_pending_run_experiments_label(total_seconds, unknown_count)


def remove_eta_pending_run_experiment_task(tasks: Optional[List[dict]], global_id: Any) -> None:
    """
    Remove one terminal task from an in-memory pending-run task list.

    :param tasks: Mutable pending task list, or None.
    :param global_id: Global task identity to remove.
    :return: None.
    """
    if tasks is None or global_id is None:  # Preserve callers without mutable pending state.
        return  # Nothing to update.
    resolved_global_id = int(global_id)  # Normalize task identity for comparison.
    tasks[:] = [
        task for task in tasks if int(task.get("global_id", -1)) != resolved_global_id
    ]  # Remove terminal task in place for later messages.


def create_eta_pending_run_experiments_state(
    process_context: Any, pending_tasks: List[dict], *, resolve_pending_task_duration: Callable[[dict], Optional[float]]
) -> dict:
    """
    Create shared pending-run duration state for persistent feature workers.

    :param process_context: Multiprocessing context used by the feature worker coordinator.
    :param pending_tasks: Cache-filtered pending tasks for the current logical run.
    :return: Spawn-safe pending-run duration state.
    """
    max_global_id = max(
        (int(task["global_id"]) for task in pending_tasks), default=0
    )  # Size compact arrays by real global IDs.
    remaining_flags = process_context.Array(
        "b", [0] * (max_global_id + 1), lock=False
    )  # Store whether each global ID remains pending.
    duration_values = process_context.Array(
        "d", [0.0] * (max_global_id + 1), lock=False
    )  # Store trusted seconds for each global ID.
    unknown_flags = process_context.Array(
        "b", [0] * (max_global_id + 1), lock=False
    )  # Store missing-history flags for each global ID.

    def register_pending_durations() -> Iterator[Optional[float]]:
        """Record each task's contribution for idempotent terminal updates."""
        for task in pending_tasks:
            global_id = int(task["global_id"])
            duration_seconds = resolve_pending_task_duration(task)
            remaining_flags[global_id] = 1
            if duration_seconds is None:
                unknown_flags[global_id] = 1
            else:
                duration_values[global_id] = float(duration_seconds)
            yield duration_seconds

    total_seconds, unknown_count = _pending_work(register_pending_durations())
    return {
        "lock": process_context.RLock(),
        "remaining": remaining_flags,
        "durations": duration_values,
        "unknowns": unknown_flags,
        "total_seconds": process_context.Value("d", total_seconds),
        "unknown_count": process_context.Value("q", unknown_count),
    }  # Return compact shared state.


def resolve_eta_pending_run_experiments_label(
    state: Optional[dict],
    *,
    persisted_id: Optional[int] = None,
    format_eta_pending_run_experiments_label: Callable[[Optional[float], int], str],
) -> str:
    """
    Resolve the current pending-run duration label from shared or absent state.

    :param state: Pending-run duration state, or None.
    :return: Duration label or unavailable.
    """
    if state is None:  # Preserve unavailable when no pending state exists.
        return "unavailable"  # Return required unavailable marker.
    with state["lock"]:  # Read shared counters consistently.
        seconds = float(state["total_seconds"].value)
        unknown = int(state["unknown_count"].value)
        # The result message precedes the worker's terminal transition and retention cleanup.
        if (
            persisted_id is not None
            and 0 <= persisted_id < len(state["remaining"])
            and state["remaining"][persisted_id]
        ):
            seconds = max(0, seconds - state["durations"][persisted_id])
            unknown -= state["unknowns"][persisted_id]
        return format_eta_pending_run_experiments_label(seconds, unknown)


def finish_eta_pending_run_experiment(state: Optional[dict], task: dict) -> None:
    """
    Remove one successfully terminal task from pending-run duration state.

    :param state: Pending-run duration state, or None.
    :param task: Task descriptor that has reached terminal persisted or skipped state.
    :return: None.
    """
    if state is None or task.get("global_id") is None:  # Preserve callers without pending state.
        return  # Nothing to update.
    global_id = int(task["global_id"])  # Resolve real global ID.
    with state["lock"]:  # Serialize updates across feature workers.
        if (
            global_id < 0 or global_id >= len(state["remaining"]) or not state["remaining"][global_id]
        ):  # Ignore duplicate or out-of-range terminal events.
            return  # Preserve idempotent terminal handling.
        state["remaining"][global_id] = 0  # Mark task no longer pending.
        if state["unknowns"][global_id]:  # Remove one missing-history blocker.
            state["unknown_count"].value = max(
                0, int(state["unknown_count"].value) - 1
            )  # Decrement unavailable-duration count.
        else:  # Remove known historical duration.
            state["total_seconds"].value = max(
                0.0, float(state["total_seconds"].value) - float(state["durations"][global_id])
            )  # Subtract trusted duration after terminal success.
