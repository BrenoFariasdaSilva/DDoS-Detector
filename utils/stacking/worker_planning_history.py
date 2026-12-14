"""Worker planning history for Stacking."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from utils.stacking import runtime_planning
import os

_history: ContextVar[dict | None] = ContextVar("run_history", default=None)
_estimates: ContextVar[dict | None] = ContextVar("run_estimates", default=None)


@contextmanager
def timing_scope(*, history=None, estimates=None) -> Iterator[None]:
    """Use coordinator evidence in planning and compact per-task estimates in evaluators."""
    history_token = _history.set(history)
    estimates_token = _estimates.set(estimates)
    try:
        yield
    finally:
        _estimates.reset(estimates_token)
        _history.reset(history_token)


def timing_key(task: dict) -> tuple:
    """Identify one grid slot within an already isolated dataset and run."""
    return task["feature_set"], task["hyperparameters_enabled"], task["augmentation_ratio"], task["classifier_name"]


def build_previous_run_duration_seconds_by_task(
    csv_path: str,
    tasks: List[dict],
    config: Optional[dict],
    attack_types_combined: Any,
    history_rows: Optional[List[dict]] = None,
    *,
    CONFIG: dict,
    build_experiment_run_config: Callable[..., Any],
    discover_cache_artifact_run_numbers: Callable[..., Any],
    feature_process_cache_result: Callable[..., Any],
    get_current_experiment_run: Callable[..., Any],
    load_cache_results: Callable[..., Any],
    resolve_previous_run_duration_seconds: Callable[..., Any],
) -> dict:
    """
    Build previous-run duration seconds for planned tasks from authoritative earlier cache runs.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param tasks: Planned task descriptors using production cache identity fields.
    :param config: Runtime configuration dictionary.
    :param attack_types_combined: Combined attack scope, or None.
    :param history_rows: Optional collector of validated earlier cache rows for timing-only estimates.
    :return: Mapping from task global ID to longest previous duration seconds or None.
    """
    active_config = config if config is not None else CONFIG  # Resolve runtime configuration.
    current_run = get_current_experiment_run(active_config)  # Resolve current logical run.
    duration_seconds_by_task: Dict[Any, Optional[float]] = {
        task["global_id"]: None for task in tasks
    }  # Initialize every task with no trusted duration.
    evidence = _history.get()
    known_runs = (
        evidence.keys() if evidence is not None else discover_cache_artifact_run_numbers(csv_path, config=active_config)
    )
    prior_runs = [
        run_number for run_number in known_runs if int(run_number) < current_run
    ]  # Keep only genuinely earlier logical runs.
    if not prior_runs:  # Return defaults when no earlier cache artifact exists.
        return duration_seconds_by_task  # Preserve first-execution semantics.
    for run_number in prior_runs:  # Visit every earlier run so longest matching duration wins.
        if evidence is not None:
            run_cache = evidence[run_number]
        else:
            run_config = build_experiment_run_config(active_config, int(run_number))
            run_cache = load_cache_results(csv_path, config=run_config, notify_discovery=False)
        if not run_cache:  # Ignore empty or unrecoverable earlier runs.
            continue  # Move to next earlier run.
        if history_rows is not None:
            # Retain only timing metadata, not large metrics or prediction payloads.
            timing_fields = (
                "elapsed_time_s",
                "execution_mode",
                "dataset",
                "attack_types_combined",
                "hyperparameter_mode",
                "hyperparameters_enabled",
                "data_source",
                "experiment_mode",
                "augmentation_ratio",
                "feature_set",
                "model_name",
                "features_list",
                "n_features",
                "n_samples_train",
                "n_samples_test",
            )
            history_rows.extend({key: row[key] for key in timing_fields if key in row} for row in run_cache.values())
        for task in tasks:  # Resolve this run's matching row for every planned task.
            previous_result = feature_process_cache_result(
                {**task, "experiment_run": run_number}, run_cache, attack_types_combined
            )  # Reuse production cache identity and compatibility rules.
            if previous_result is None:  # Leave prior label unchanged when this run lacks the task.
                continue  # Move to next task.
            duration_seconds = resolve_previous_run_duration_seconds(
                previous_result
            )  # Resolve trustworthy total duration seconds.
            if duration_seconds is None:  # Ignore missing or invalid historical timings.
                continue  # Move to next task.
            global_id = task["global_id"]  # Reuse existing task identity for label storage.
            previous_duration = duration_seconds_by_task[global_id]
            if previous_duration is None or duration_seconds > float(
                previous_duration
            ):  # Keep longest valid historical duration.
                duration_seconds_by_task[global_id] = (
                    duration_seconds  # Store conservative historical duration reference.
                )
    return duration_seconds_by_task  # Return resolved numeric durations without retaining cache rows.


def build_previous_run_duration_labels(
    csv_path: str,
    tasks: List[dict],
    config: Optional[dict],
    attack_types_combined: Any,
    *,
    build_previous_run_duration_seconds_by_task: Callable[..., Any],
    format_previous_run_duration_label: Callable[..., Any],
) -> dict:
    """
    Build previous-run duration labels for planned tasks from authoritative earlier cache runs.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param tasks: Planned task descriptors using production cache identity fields.
    :param config: Runtime configuration dictionary.
    :param attack_types_combined: Combined attack scope, or None.
    :return: Mapping from task global ID to previous duration label.
    """
    duration_seconds_by_task = build_previous_run_duration_seconds_by_task(
        csv_path, tasks, config, attack_types_combined
    )  # Resolve historical seconds through the shared cache identity path.
    duration_labels = {
        global_id: format_previous_run_duration_label(duration_seconds)
        for global_id, duration_seconds in duration_seconds_by_task.items()
    }  # Format every task label through the established duration formatter.
    return duration_labels  # Return resolved labels without retaining cache rows.


def annotate_previous_run_durations(
    tasks: List[dict],
    csv_path: str,
    config: Optional[dict],
    attack_types_combined: Any,
    cache_dict: Optional[dict] = None,
    *,
    annotate_pending_runtime_estimates: Callable[..., Any],
    build_previous_run_duration_seconds_by_task: Callable[..., Any],
    format_previous_run_duration_label: Callable[..., Any],
) -> None:
    """
    Attach previous-run duration labels to planned tasks before training starts.

    :param tasks: Planned task descriptors to annotate.
    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :param attack_types_combined: Combined attack scope, or None.
    :param cache_dict: Already loaded current-run cache for display-only fallback estimates.
    :return: None.
    """
    if not tasks:
        return
    estimates = _estimates.get()
    if estimates is not None:
        for task in tasks:
            task.update(estimates.get(timing_key(task), {}))
        return
    history_rows: List[dict] = []
    duration_seconds_by_task = build_previous_run_duration_seconds_by_task(
        csv_path,
        tasks,
        config,
        attack_types_combined,
        history_rows=history_rows,
    )
    for task in tasks:  # Attach immutable display value to each task descriptor.
        duration_seconds = duration_seconds_by_task.get(task["global_id"])  # Read the numeric historical duration.
        task["previous_run_duration_seconds"] = duration_seconds  # Store numeric value for pending-run totals.
        task["previous_run_duration_label"] = format_previous_run_duration_label(
            duration_seconds
        )  # Store required progress field value.

    # Keep duplicate identities from different logical runs as independent samples.
    history_rows.extend((cache_dict or {}).values())
    if history_rows:
        payload = {
            "file": csv_path,
            "execution_mode": tasks[0]["execution_mode"],
            "attack_types_combined": attack_types_combined,
        }
        annotate_pending_runtime_estimates(tasks, dict(enumerate(history_rows)), payload)


def build_feature_process_task_runtime_identity(
    task: dict,
    process_payload: dict,
    include_shape: bool,
    *,
    build_resume_cache_key: Callable[..., Any],
    resolve_canonical_dataset_identity: Callable[..., Any],
) -> tuple:
    """
    Build a runtime identity for one pending process task.

    :param task: Matrix-free task descriptor.
    :param process_payload: Small shared process payload.
    :param include_shape: Whether to include feature and sample-shape metadata.
    :return: Hashable runtime identity tuple.
    """
    dataset_identity = (
        resolve_canonical_dataset_identity(str(process_payload["file"]), True)
        if task["execution_mode"] == "combined_files"
        else os.path.relpath(str(process_payload["file"]))
    )  # Match result-row dataset identity semantics.
    resume_identity = build_resume_cache_key(
        task["execution_mode"],
        task["data_source_label"],
        task["experiment_mode"],
        task["augmentation_ratio"],
        process_payload["attack_types_combined"],
        task["feature_set"],
        task["classifier_name"],
        task["hyperparameters_enabled"],
    )  # Reuse existing cache identity dimensions.
    runtime_identity = (dataset_identity,) + resume_identity  # Add dataset identity to the established resume key.
    if not include_shape:  # Return the fallback identity when exact shape is not required.
        return runtime_identity  # Return same classifier and same experiment-group identity.
    return runtime_identity + (
        task["expected_n_features"],
        task["expected_n_samples_train"],
        task["expected_n_samples_test"],
        tuple(str(name) for name in task["expected_feature_names"]),
    )  # Add shape and feature order for exact comparable history.


def build_feature_process_result_runtime_identity(
    result_entry: dict,
    process_payload: dict,
    include_shape: bool,
    *,
    build_resume_cache_key: Callable[..., Any],
    resolve_boolean_value: Callable[..., Any],
    safe_load_json: Callable[..., Any],
) -> Optional[tuple]:
    """
    Build a runtime identity for one recovered cache result.

    :param result_entry: Deserialized cache result entry.
    :param process_payload: Small shared process payload.
    :param include_shape: Whether to include feature and sample-shape metadata.
    :return: Hashable runtime identity tuple, or None when required metadata is unavailable.
    """
    try:  # Read only normalized cache fields already trusted by resume loading.
        execution_mode = str(
            result_entry.get("execution_mode", process_payload["execution_mode"])
        )  # Resolve execution mode.
        dataset_identity = str(result_entry.get("dataset", ""))  # Resolve persisted dataset identity.
        attack_types_raw = result_entry.get("attack_types_combined", None)  # Read serialized attack-scope metadata.
        attack_types_value = (
            safe_load_json(attack_types_raw) if isinstance(attack_types_raw, str) else attack_types_raw
        )  # Decode only serialized attack-scope strings.
        attack_types_list = (
            attack_types_value if isinstance(attack_types_value, list) else None
        )  # Normalize attack scope for resume identity.
        hyperparameter_mode = str(
            result_entry.get("hyperparameter_mode", "Default Hyperparameters")
        )  # Read explicit HP mode.
        hyperparameters_enabled = resolve_boolean_value(
            result_entry.get("hyperparameters_enabled", False), hyperparameter_mode == "Optimized Hyperparameters"
        )  # Resolve HP identity.
        resume_identity = build_resume_cache_key(
            execution_mode,
            str(result_entry.get("data_source", "")),
            str(result_entry.get("experiment_mode", "original_only")),
            result_entry.get("augmentation_ratio", None),
            attack_types_list,
            str(result_entry.get("feature_set", "")),
            str(result_entry.get("model_name", "")),
            hyperparameters_enabled,
        )  # Reuse existing cache identity dimensions.
        runtime_identity = (dataset_identity,) + resume_identity  # Add dataset identity to the established resume key.
        if not include_shape:  # Return the fallback identity when exact shape is not required.
            return runtime_identity  # Return same classifier and same experiment-group identity.
        features_value = result_entry.get("features_list", None)  # Read canonical ordered feature metadata.
        features_list = (
            safe_load_json(features_value) if isinstance(features_value, str) else features_value
        )  # Decode serialized feature lists only.
        if not isinstance(features_list, list):  # Require ordered feature metadata for exact comparable history.
            return None  # Skip exact-shape identity without ordered features.
        return runtime_identity + (
            int(result_entry["n_features"]),
            int(result_entry["n_samples_train"]),
            int(result_entry["n_samples_test"]),
            tuple(str(name) for name in features_list),
        )  # Add shape and feature order for exact comparable history.
    except Exception:  # Treat incomplete cache metadata as unusable for runtime ordering.
        return None  # Return no runtime identity for invalid metadata.


def sort_pending_feature_process_tasks_by_elapsed_time(
    pending_by_feature: dict,
    cache_dict: dict,
    process_payload: dict,
    *,
    build_pending_runtime_estimate_index: Callable[..., Any],
    calculate_execution_time: Callable[..., Any],
    resolve_boolean_value: Callable[..., Any],
    resolve_pending_runtime_estimate: Callable[..., Any],
) -> None:
    """
    Sort pending process queues by historical elapsed time within comparable groups.

    :param pending_by_feature: Pending tasks keyed by feature set.
    :param cache_dict: Validated production resume cache.
    :param process_payload: Small shared process payload.
    :return: None.
    """
    return runtime_planning.sort_pending_feature_process_tasks_by_elapsed_time(
        pending_by_feature,
        cache_dict,
        process_payload,
        build_pending_runtime_estimate_index=build_pending_runtime_estimate_index,
        calculate_execution_time=calculate_execution_time,
        resolve_boolean_value=resolve_boolean_value,
        resolve_pending_runtime_estimate=resolve_pending_runtime_estimate,
    )
