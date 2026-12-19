"""Worker events for Stacking."""

from __future__ import annotations

from utils.stacking import run_eta
from collections.abc import Callable
from typing import Any
from typing import Optional
from utils.stacking.worker_resources import worker_instant_snapshot
import os


def build_feature_process_task_status_fields(task: Optional[dict]) -> dict:
    """
    Copy authoritative task fields for lifecycle events.

    :param task: Small feature-process task descriptor.
    :return: Small scalar combination metadata mapping.
    """
    if not isinstance(task, dict):  # Reject missing task metadata.
        return {}  # Return no copied fields.
    return {
        "classifier_name": task.get("classifier_name"),
        "hyperparameters_enabled": task.get("hyperparameters_enabled"),
        "augmentation_ratio": task.get("augmentation_ratio"),
        "experiment_run": task.get("experiment_run"),
        "feature_local_position": task.get("feature_local_position"),
        "feature_local_total": task.get("feature_local_total"),
        "canonical_total": task.get("canonical_total"),
        "total_combinations": task.get("total_combinations"),
        "previous_run_duration_label": task.get("previous_run_duration_label", "unavailable"),
        "eta_pending_run_experiments_label": task.get("eta_pending_run_experiments_label", "unavailable"),
    }  # Return only scalar active-combination fields.


def publish_feature_process_training_start_event(
    task: dict,
    process_payload: dict,
    status_queue: Any,
    status_state: dict,
    *,
    build_feature_process_active_worker_status: Callable[..., Any],
    build_feature_process_task_status_fields: Callable[..., Any],
    resolve_eta_pending_run_experiments_label: Callable[..., Any],
) -> None:
    """
    Publish one classifier training-start event before expensive fitting begins.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the active feature-set identity.
    :param status_queue: Multiprocessing lifecycle queue.
    :return: None.
    """
    event = run_eta.snapshot("Training", "Started")
    task["eta_pending_run_experiments_label"] = event.get(
        "eta_pending_run_experiments_label"
    ) or resolve_eta_pending_run_experiments_label(
        process_payload.get("eta_pending_run_experiments_state")
    )  # Capture pending-run estimate while current task remains pending.
    status_queue.put(
        {
            "status": "training_start",
            "feature_set": process_payload["feature_set"],
            "global_id": task["global_id"],
            "event": "training_start",
            "initial_eta": event.get("eta", "unavailable"),
            "progress": event,
            "pid": os.getpid(),
            "worker_resource_snapshot": worker_instant_snapshot(),
            **build_feature_process_task_status_fields(task),
            **build_feature_process_active_worker_status(status_state, process_payload),
        }
    )  # Publish factual start metadata after final cache miss and before data loading or fit.


def publish_feature_process_training_eta_event(
    task: dict,
    process_payload: dict,
    status_queue: Any,
    eta_label: str,
    eta_seconds: Optional[float],
    status_state: dict,
    *,
    build_feature_process_active_worker_status: Callable[..., Any],
    build_feature_process_task_status_fields: Callable[..., Any],
    format_estimated_finish_time_suffix: Callable[..., Any],
) -> None:
    """
    Publish one classifier training-ETA event after the progress reporter emits ETA.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the active feature-set identity.
    :param status_queue: Multiprocessing lifecycle queue.
    :param eta_label: Factual ETA label emitted by the training progress reporter.
    :return: None.
    """
    event = run_eta.periodic_snapshot()
    status_queue.put(
        {
            "status": "training_eta",
            "feature_set": process_payload["feature_set"],
            "global_id": task["global_id"],
            "event": "training_eta",
            "eta": eta_label,
            "progress": event,
            "estimated_finish_time": (
                event.get("estimated_finish_time") or format_estimated_finish_time_suffix(eta_seconds)
            ),
            "pid": os.getpid(),
            "worker_resource_snapshot": worker_instant_snapshot(),
            **build_feature_process_task_status_fields(task),
            **build_feature_process_active_worker_status(status_state, process_payload),
        }
    )  # Publish factual ETA metadata after local progress logging emits it.


def await_feature_process_new_best_decision(task: dict, process_payload: dict, *, time: Any) -> bool:
    """
    Wait for the coordinator new-best decision for one persisted worker result.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the shared decision value.
    :return: True when this task established a new best result.
    """
    decision = process_payload.get(
        "new_best_decision"
    )  # Resolve shared signed decision value when production wiring supplies it.
    if decision is None:  # Preserve focused tests and alternate process targets without coordinator decision wiring.
        return False  # Skip artifact publication when no authoritative comparison outcome exists.
    global_id = int(task["global_id"])  # Resolve exact task identity represented by signed shared state.
    while (
        abs(int(decision.value)) != global_id
    ):  # Wait until coordinator processes this exact task despite runtime queue sorting.
        time.sleep(0.01)  # Poll tiny shared state without copying labels or predictions.
    return int(decision.value) == global_id  # Accept only positive exact-task decision as new best.
