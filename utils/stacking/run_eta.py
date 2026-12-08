"""Display-only pending experiment ETA for sequential and spawned Stacking workers."""

from collections.abc import Callable, Iterable, Iterator
from typing import Any, List, Optional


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
    state: Optional[dict], *, format_eta_pending_run_experiments_label: Callable[[Optional[float], int], str]
) -> str:
    """
    Resolve the current pending-run duration label from shared or absent state.

    :param state: Pending-run duration state, or None.
    :return: Duration label or unavailable.
    """

    if state is None:  # Preserve unavailable when no pending state exists.
        return "unavailable"  # Return required unavailable marker.
    with state["lock"]:  # Read shared counters consistently.
        return format_eta_pending_run_experiments_label(
            float(state["total_seconds"].value), int(state["unknown_count"].value)
        )  # Format shared pending state.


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
