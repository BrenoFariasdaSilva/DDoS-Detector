"""Experiment transaction implementation for stacking.

The structural runtime interface lists only the collaborators used by this
domain. The entry point remains their owner; lookups stay live so callbacks,
mutable process state, and tests retain their existing semantics.
"""

from utils.stacking import run_eta
from collections.abc import Callable
from typing import Any, Protocol
from utils.lstm_sequences import indexed_sequences

from utils.stacking.run_context import at_fit_entry


class ExperimentTransactionRuntime(Protocol):
    """Structural contract for live domain collaborators."""

    ACTIVE_METRIC_COMPARISON_BASELINES: Any
    LSTMSequenceMetadataError: Any
    REGISTRY_SKIPPED: Any
    RUNTIME_COMBINATION_REGISTRY: Any
    RuntimeSkipRequested: Any
    acquire_feature_process_combination_lock: Callable[..., Any]
    acquire_stacking_artifact_lock: Callable[..., Any]
    await_feature_process_new_best_decision: Callable[..., Any]
    await_feature_process_notification_acknowledgement: Callable[..., Any]
    build_feature_process_active_worker_status: Callable[..., Any]
    build_feature_process_artifact_context: Callable[..., Any]
    build_feature_process_notification_result: Callable[..., Any]
    build_feature_process_task_status_fields: Callable[..., Any]
    build_filename_safe_dataset_identity: Callable[..., Any]
    build_lstm_sequence_windows: Any
    build_resume_cache_key: Callable[..., Any]
    cast: Any
    cleanup_feature_process_directory: Callable[..., Any]
    cleanup_feature_process_original_resources: Callable[..., Any]
    cleanup_feature_process_ratio_data: Callable[..., Any]
    clone: Any
    create_feature_process_temp_directory: Callable[..., Any]
    ensure_execution_id: Any
    evaluate_feature_process_augmented_training_task: Callable[..., Any]
    evaluate_feature_process_original_task: Callable[..., Any]
    export_model_and_scaler: Callable[..., Any]
    feature_process_cache_result: Callable[..., Any]
    feature_process_runtime_skip_requested: Callable[..., Any]
    find_metric_comparison_baselines: Callable[..., Any]
    finish_eta_pending_run_experiment: Callable[..., Any]
    fit_classifier_with_progress: Callable[..., Any]
    format_active_workers_suffix: Callable[..., Any]
    format_metric_comparison_suffix: Callable[..., Any]
    gc: Any
    generate_ratio_comparison_report: Callable[..., Any]
    get_cache_file_path: Callable[..., Any]
    hashlib: Any
    is_lstm_classifier_name: Callable[..., Any]
    json: Any
    load_cache_results: Callable[..., Any]
    load_existing_model_if_available: Callable[..., Any]
    load_feature_process_ratio_data: Callable[..., Any]
    log_feature_process_combination: Callable[..., Any]
    log_training_phase: Callable[..., Any]
    np: Any
    os: Any
    pd: Any
    persist_best_result_artifacts_safely: Callable[..., Any]
    persist_per_run_confusion_matrix_artifacts_safely: Callable[..., Any]
    prepare_feature_process_original_resources: Callable[..., Any]
    prepare_lstm_sequence_evaluation_inputs: Any
    publish_feature_process_result_event: Callable[..., Any]
    publish_feature_process_training_eta_event: Callable[..., Any]
    publish_feature_process_training_start_event: Callable[..., Any]
    reload_feature_process_task_cache: Callable[..., Any]
    resolve_canonical_dataset_identity: Callable[..., Any]
    resolve_result_metric_float: Callable[..., Any]
    resolve_stacking_model_artifact_paths: Callable[..., Any]
    select_synthetic_training_indices: Callable[..., Any]
    time: Any
    transition_feature_process_status: Callable[..., Any]


def process_feature_process_task(
    task,
    process_payload,
    model_maps,
    resource_state,
    status_queue,
    status_state,
    *,
    _runtime: ExperimentTransactionRuntime,
):
    """
    Process one feature-set task under final cache and computation serialization.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param model_maps: Process-local estimator prototype mappings.
    :param resource_state: Mutable current original, ratio, and cache resource state.
    :param status_queue: Multiprocessing queue carrying small progress records.
    :param status_state: Shared process-safe global and feature-local counters.
    :return: None.
    """

    combination_lock = None  # Track exact combination reservation for exception-safe release
    task_finished = False  # Prevent duplicate terminal status transitions
    if _runtime.feature_process_runtime_skip_requested(
        task, process_payload
    ):  # Honor Telegram pending skip before any cache, fit, or artifact path
        _runtime.transition_feature_process_status(
            status_state, task, "skipped"
        )  # Count skipped work without marking it successful
        _runtime.finish_eta_pending_run_experiment(
            process_payload.get("eta_pending_run_experiments_state"), task
        )  # Remove skipped work from future pending-run estimates.
        status_queue.put(
            {
                "status": "progress",
                "feature_set": process_payload["feature_set"],
                "global_id": task["global_id"],
                "event": "skipped",
                "pid": _runtime.os.getpid(),
                **_runtime.build_feature_process_task_status_fields(task),
            }
        )  # Publish terminal skip without result metadata
        return  # Move to the next pending task without producing cache, metrics, or artifacts
    _runtime.transition_feature_process_status(
        status_state, task, "started"
    )  # Move this dequeued task atomically from pending to running
    status_queue.put(
        {
            "status": "running",
            "feature_set": process_payload["feature_set"],
            "global_id": task["global_id"],
            "pending_queue_position": task.get("pending_queue_position"),
            "pid": _runtime.os.getpid(),
            **_runtime.build_feature_process_task_status_fields(task),
        }
    )  # Report small current-task identity for abrupt-death accounting
    if _runtime.feature_process_runtime_skip_requested(
        task, process_payload
    ):  # Catch a command accepted while the worker was publishing starting state
        _runtime.transition_feature_process_status(
            status_state, task, "skipped_running"
        )  # Remove worker ownership before expensive work begins
        _runtime.finish_eta_pending_run_experiment(
            process_payload.get("eta_pending_run_experiments_state"), task
        )  # Remove skipped work from future pending-run estimates.
        task_finished = True  # Prevent failure accounting after an intentional skip
        status_queue.put(
            {
                "status": "progress",
                "feature_set": process_payload["feature_set"],
                "global_id": task["global_id"],
                "event": "skipped",
                "pid": _runtime.os.getpid(),
                **_runtime.build_feature_process_task_status_fields(task),
            }
        )  # Publish terminal skip without result metadata
        return  # No cache, metrics, fit, prediction, or artifact persistence for skipped work
    try:  # Keep exact reservation through final cache validation, computation, and durable persistence
        combination_lock = _runtime.acquire_feature_process_combination_lock(
            task, process_payload
        )  # Block only duplicate computation of this exact cache identity
        model_prototype = model_maps[task["hyperparameters_enabled"]][
            task["classifier_name"]
        ]  # Resolve the process-local estimator prototype
        _runtime.log_feature_process_combination(
            task, status_state, "Final cache verification started"
        )  # Announce required last cache read before any data load or fit
        cached_result, resource_state["cache_dict"] = _runtime.reload_feature_process_task_cache(
            task, process_payload, model_prototype
        )  # Prevent duplicate work after concurrent cache updates
        if cached_result is not None:  # Recover a concurrently completed task without loading its combination data
            if (
                task["augmentation_ratio"] is not None and resource_state["original_resources"] is not None
            ):  # Release original matrices at a cached augmented-testing boundary
                _runtime.cleanup_feature_process_original_resources(
                    resource_state["original_resources"]
                )  # Close mappings and delete only worker-owned original feature files
                resource_state["original_resources"] = None  # Clear released original resources
            if (
                resource_state["active_ratio"] is not None
                and resource_state["active_ratio"] != task["augmentation_ratio"]
            ):  # Release a prior ratio when the cached task enters another testing mode
                _runtime.log_feature_process_combination(
                    task, status_state, f"Augmentation ratio {resource_state['active_ratio']} release started"
                )  # Announce prior ratio closure before changing modes
                _runtime.cleanup_feature_process_ratio_data(
                    resource_state["ratio_data"]
                )  # Close prior shared ratio mappings without loading cached data
                resource_state["ratio_data"] = None  # Clear the released ratio mapping
                resource_state["active_ratio"] = None  # Clear the released ratio identity
                _runtime.log_feature_process_combination(
                    task, status_state, "Previous augmentation ratio release completed"
                )  # Confirm previous mappings closed before continuing
            _runtime.transition_feature_process_status(
                status_state, task, "cached"
            )  # Count final cache recovery exactly once and clear running state
            _runtime.finish_eta_pending_run_experiment(
                process_payload.get("eta_pending_run_experiments_state"), task
            )  # Remove recovered work from future pending-run estimates.
            task_finished = True  # Record terminal cache completion before noncritical logging
            _runtime.log_feature_process_combination(
                task, status_state, "Cache recovery completed; fit and data loading skipped"
            )  # Report truthful recovery and skip behavior
            _runtime.publish_feature_process_result_event(
                task, process_payload, cached_result, "cached", status_queue
            )  # Preserve established cache notification semantics before leaving this combination
            return  # Release the reservation and move directly to the next feature-local task
        _runtime.ACTIVE_METRIC_COMPARISON_BASELINES = _runtime.find_metric_comparison_baselines(
            task, resource_state["cache_dict"]
        )  # Snapshot comparison rows before fitting or inference.

        def training_start() -> None:
            if _runtime.feature_process_runtime_skip_requested(task, process_payload):
                raise _runtime.RuntimeSkipRequested(
                    f"Runtime skip requested before fit for active {task['classifier_name']}"
                )
            _runtime.publish_feature_process_training_start_event(task, process_payload, status_queue, status_state)
            _runtime.await_feature_process_notification_acknowledgement(task, process_payload)
            if _runtime.feature_process_runtime_skip_requested(task, process_payload):
                raise _runtime.RuntimeSkipRequested(
                    f"Runtime skip requested before fit for active {task['classifier_name']}"
                )

        if task["augmentation_ratio"] is None:  # Load only original resources required for a pending fit
            if _runtime.feature_process_runtime_skip_requested(
                task, process_payload
            ):  # Honor active skip before data loading
                raise _runtime.RuntimeSkipRequested(
                    f"Runtime skip requested before fit for active {task['classifier_name']}"
                )
            if (
                resource_state["ratio_data"] is not None
            ):  # Release the previous augmentation ratio before returning to original fitting
                _runtime.log_feature_process_combination(
                    task, status_state, f"Augmentation ratio {resource_state['active_ratio']} release started"
                )  # Announce exact previous ratio closure
                _runtime.cleanup_feature_process_ratio_data(
                    resource_state["ratio_data"]
                )  # Drop the previous sampled augmented rows
                resource_state["ratio_data"] = None  # Clear the released ratio mapping
                resource_state["active_ratio"] = None  # Clear the released ratio identity
                _runtime.log_feature_process_combination(
                    task, status_state, "Previous augmentation ratio release completed"
                )  # Confirm no ratio remains open before original data loading
            if (
                resource_state["original_resources"] is None
            ):  # Materialize this feature set once for consecutive original combinations
                _runtime.log_feature_process_combination(
                    task, status_state, "Original memmap data loading started"
                )  # Announce exact required original resource loading
                resource_state["original_resources"] = _runtime.prepare_feature_process_original_resources(
                    process_payload
                )  # Open shared sources and build only this feature set's matrices
                _runtime.log_feature_process_combination(
                    task, status_state, "Original memmap data loading completed"
                )  # Confirm exact required original resources are ready
            with at_fit_entry(training_start):
                evaluation_output = _runtime.evaluate_feature_process_original_task(
                    task,
                    process_payload,
                    resource_state["original_resources"],
                    model_prototype,
                    resource_state["cache_dict"],
                    status_state,
                    status_queue,
                )  # Fit, predict, calculate metrics, and retain exact artifact evidence locally.
        else:  # Fit a distinct model on the exact augmentation ratio and fixed original test partition.
            if _runtime.feature_process_runtime_skip_requested(task, process_payload):
                raise _runtime.RuntimeSkipRequested(
                    f"Runtime skip requested before augmented evaluation for active {task['classifier_name']}"
                )
            if (
                resource_state["original_resources"] is None
            ):  # Retain original split resources for augmented training and fixed test evaluation.
                _runtime.log_feature_process_combination(
                    task, status_state, "Original memmap data loading started"
                )  # Report required original split reopening.
                resource_state["original_resources"] = _runtime.prepare_feature_process_original_resources(
                    process_payload
                )  # Materialize active feature representation from shared original split.
                _runtime.log_feature_process_combination(
                    task, status_state, "Original memmap data loading completed"
                )  # Report original split readiness.
            if (
                resource_state["active_ratio"] != task["augmentation_ratio"]
            ):  # Replace the previous ratio instead of caching multiple ratios
                previous_ratio_active = (
                    resource_state["ratio_data"] is not None
                )  # Record whether a previous ratio requires explicit closure
                if previous_ratio_active:  # Log closure only when a previous ratio is active
                    _runtime.log_feature_process_combination(
                        task, status_state, f"Augmentation ratio {resource_state['active_ratio']} release started"
                    )  # Announce previous ratio closure before opening another
                _runtime.cleanup_feature_process_ratio_data(
                    resource_state["ratio_data"]
                )  # Release any previous sampled ratio before loading another
                resource_state["ratio_data"] = None  # Clear the released ratio mapping
                resource_state["active_ratio"] = None  # Clear prior ratio identity before opening another
                if previous_ratio_active:  # Confirm closure only when actual mappings existed
                    _runtime.log_feature_process_combination(
                        task, status_state, "Previous augmentation ratio release completed"
                    )  # Confirm previous ratio mappings are closed
                _runtime.log_feature_process_combination(
                    task, status_state, "Augmentation ratio data loading started"
                )  # Announce exact current-ratio loading
                resource_state["ratio_data"] = _runtime.load_feature_process_ratio_data(
                    process_payload, float(task["augmentation_ratio"])
                )  # Load and sample only this required ratio
                resource_state["active_ratio"] = task["augmentation_ratio"]  # Record the one active reusable ratio
            original_test_rows = int(
                resource_state["original_resources"]["y_test"].shape[0]
            )  # Resolve invariant held-out original test cardinality.
            task["expected_n_samples_test"] = (
                original_test_rows  # Require cache rows to retain original held-out test count.
            )
            _runtime.log_feature_process_combination(
                task,
                status_state,
                f"Training augmentation source loaded; original held-out test rows={original_test_rows}",
            )  # Report fixed evaluation partition evidence.
            with at_fit_entry(training_start):
                evaluation_output = _runtime.evaluate_feature_process_augmented_training_task(
                    task,
                    process_payload,
                    resource_state["original_resources"],
                    resource_state["ratio_data"],
                    model_prototype,
                    resource_state["cache_dict"],
                    status_state,
                    status_queue,
                )  # Fit fresh ratio model and evaluate only original held-out test rows.
        if (
            isinstance(evaluation_output, tuple) and len(evaluation_output) == 4
        ):  # Accept production evaluator output containing local artifact evidence.
            result_entry, artifact_y_true, artifact_y_pred, artifact_label_classes = (
                evaluation_output  # Unpack without copying large evaluation vectors across processes.
            )
        else:  # Preserve focused tests and alternate evaluator targets returning only a result row.
            result_entry = _runtime.cast(
                dict, evaluation_output
            )  # Retain legacy small result-only behavior outside production evaluation.
            artifact_y_true = artifact_y_pred = artifact_label_classes = (
                None  # Mark exact evaluation evidence unavailable.
            )
        if (
            not task.pop("_retention_matrix_persisted", False)
            and artifact_y_true is not None
            and artifact_y_pred is not None
            and artifact_label_classes is not None
        ):  # Require complete exact worker-local evidence; do not repeat a confirmed publication.
            _runtime.persist_per_run_confusion_matrix_artifacts_safely(
                result_entry,
                artifact_y_true,
                artifact_y_pred,
                artifact_label_classes,
                process_payload["cache_ref_file"],
                process_payload["config"],
            )  # Publish per-run matrices without vector transport or another prediction.
        _runtime.transition_feature_process_status(
            status_state, task, "computed"
        )  # Count durably persisted successful computation exactly once before noncritical cleanup
        _runtime.finish_eta_pending_run_experiment(
            process_payload.get("eta_pending_run_experiments_state"), task
        )  # Remove persisted work from future pending-run estimates.
        task_finished = True  # Preserve completed status if later cleanup or logging fails
        new_best_decision = process_payload.get(
            "new_best_decision"
        )  # Resolve per-worker response state before publishing current completion.
        if (
            new_best_decision is not None
        ):  # Reset stale outcome because elapsed-time sorting may make global IDs nonmonotonic.
            with new_best_decision.get_lock():  # Serialize reset with coordinator decision publication.
                new_best_decision.value = (
                    0  # Mark current task decision pending without transporting evaluation vectors.
                )
        _runtime.publish_feature_process_result_event(
            task, process_payload, result_entry, "computed", status_queue
        )  # Queue one coordinator-owned notification attempt before combination cleanup
        is_new_best = _runtime.await_feature_process_new_best_decision(
            task, process_payload
        )  # Receive authoritative coordinator comparison while exact vectors remain worker-local.
        if (
            is_new_best
            and artifact_y_true is not None
            and artifact_y_pred is not None
            and artifact_label_classes is not None
        ):  # Persist only genuine new-best evidence with complete local inputs.
            _runtime.persist_best_result_artifacts_safely(
                result_entry,
                artifact_y_true,
                artifact_y_pred,
                artifact_label_classes,
                process_payload["cache_ref_file"],
                process_payload["config"],
            )  # Publish bundle without retraining, prediction, or vector transport.
        _runtime.log_feature_process_combination(
            task, status_state, "Combination cleanup started"
        )  # Announce combination-specific release after durable completion
        del (
            result_entry,
            evaluation_output,
            artifact_y_true,
            artifact_y_pred,
            artifact_label_classes,
        )  # Drop result and exact evaluation evidence after optional artifact publication.
        _runtime.gc.collect()  # Reclaim estimator, prediction, probability, metric, and temporary array memory
        _runtime.log_feature_process_combination(
            task, status_state, "Combination cleanup completed"
        )  # Confirm bounded cleanup before next task
    except (
        _runtime.RuntimeSkipRequested
    ) as error:  # Convert cooperative active cancellation into a skipped terminal state
        if not task_finished:  # Prevent completed or cached work from being recounted
            _runtime.transition_feature_process_status(
                status_state, task, "skipped_running"
            )  # Count active cancellation without success or failure
            _runtime.finish_eta_pending_run_experiment(
                process_payload.get("eta_pending_run_experiments_state"), task
            )  # Remove skipped work from future pending-run estimates.
            task_finished = True  # Prevent failure accounting during propagation
            _runtime.log_feature_process_combination(
                task, status_state, f"Combination skipped by Telegram control: {error}"
            )  # Persist exact cancellation reason in logs
            status_queue.put(
                {
                    "status": "progress",
                    "feature_set": process_payload["feature_set"],
                    "global_id": task["global_id"],
                    "event": "skipped",
                    "pid": _runtime.os.getpid(),
                    **_runtime.build_feature_process_task_status_fields(task),
                }
            )  # Publish skipped terminal event without result metadata
        return  # Continue this worker's queue after safe cooperative cancellation
    except BaseException as error:  # Convert one active task exception into an exact failed transition
        if not task_finished:  # Prevent completed or cached work from being counted as failed
            _runtime.transition_feature_process_status(
                status_state, task, "failed"
            )  # Count failure without increasing completed
            task_finished = True  # Prevent duplicate failure transition during propagation
            _runtime.log_feature_process_combination(
                task, status_state, f"Combination failed: {error}"
            )  # Persist exact failure status before worker termination
        raise  # Preserve original task exception and traceback
    finally:  # Release this exact combination for another coordinator after every outcome
        _runtime.ACTIVE_METRIC_COMPARISON_BASELINES = (
            None  # Never leak comparison state into a later feature-local task.
        )
        if combination_lock is not None:  # Close only a successfully acquired reservation descriptor
            combination_lock.close()  # Release exact-combination reservation after every outcome


def reload_feature_process_task_cache(
    task,
    process_payload,
    model_prototype,
    *,
    _runtime: ExperimentTransactionRuntime,
):
    """
    Reload and validate one process task immediately before computation.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param model_prototype: Unfitted estimator prototype for optional artifact validation.
    :return: Tuple of compatible cached result or None and the freshly loaded cache mapping.
    """

    latest_cache = _runtime.load_cache_results(
        process_payload["cache_ref_file"], config=process_payload["config"], notify_discovery=False
    )  # Reload through the process-safe production recovery path
    cached_result = _runtime.feature_process_cache_result(
        task, latest_cache, process_payload["attack_types_combined"]
    )  # Require exact shape and feature identity after concurrent updates
    return cached_result, latest_cache  # Return the final cache decision and current cache snapshot


def acquire_feature_process_combination_lock(
    task,
    process_payload,
    *,
    _runtime: ExperimentTransactionRuntime,
):
    """
    Acquire one process-safe lock for a complete feature-set combination.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :return: Open lock file that releases the lock when closed.
    """

    cache_path = _runtime.get_cache_file_path(
        process_payload["cache_ref_file"], config=process_payload["config"]
    )  # Resolve the authoritative cache destination beside synchronization artifacts
    resume_identity = _runtime.build_resume_cache_key(
        task["execution_mode"],
        task["data_source_label"],
        task["experiment_mode"],
        task["augmentation_ratio"],
        process_payload["attack_types_combined"],
        task["feature_set"],
        task["classifier_name"],
        task["hyperparameters_enabled"],
    )  # Build the unchanged complete combination identity
    identity_digest = _runtime.hashlib.sha256(
        _runtime.json.dumps(resume_identity, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()  # Derive a stable small lock filename without task data
    lock_directory = _runtime.os.path.join(
        _runtime.os.path.dirname(cache_path), ".combination_locks"
    )  # Isolate persistent synchronization files from cache result artifacts
    lock_path = _runtime.os.path.join(
        lock_directory, f"{identity_digest}.lock"
    )  # Resolve one lock shared by independent top-level coordinators
    return _runtime.acquire_stacking_artifact_lock(
        lock_path, exclusive=True
    )  # Hold the combination reservation through final cache verification and durable persistence


def publish_feature_process_result_event(
    task,
    process_payload,
    result_entry,
    event,
    status_queue,
    *,
    _runtime: ExperimentTransactionRuntime,
):
    """
    Publish one small terminal result event for coordinator-owned notification handling.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the active feature-set identity.
    :param result_entry: Persisted result row for this terminal event.
    :param event: Computed or cached terminal event.
    :param status_queue: Multiprocessing lifecycle queue.
    :return: None.
    """

    notification_result = _runtime.build_feature_process_notification_result(
        result_entry
    )  # Copy only scalar persisted fields needed by Telegram
    comparison_suffix = _runtime.format_metric_comparison_suffix(
        _runtime.resolve_result_metric_float(result_entry, "weighted_f1_score"),
        result_entry.get("elapsed_time_s"),
        _runtime.ACTIVE_METRIC_COMPARISON_BASELINES,
    )  # Resolve exact persisted baselines without changing them.
    if comparison_suffix:  # Report the same verified baseline differences in the local log and Telegram.
        print(
            f"[METRIC COMPARISON] Feature Set: {task['feature_set']} | Classifier: {task['classifier_name']} | Run:"
            f" {task['experiment_run']} | Training Augmentation Ratio: {task['augmentation_ratio']}{comparison_suffix}"
        )  # Emit persisted weighted-F1 and elapsed-time differences for the matching configuration.
    status_queue.put(
        {
            "status": "progress",
            "feature_set": process_payload["feature_set"],
            "global_id": task["global_id"],
            "event": event,
            "notification_result": notification_result,
            "progress": (
                run_eta.snapshot("Cache persistence", "Recovered")
                if event == "cached"
                else run_eta.snapshot("Experiment", "Completed")
            ),
            "comparison_suffix": comparison_suffix,
            "pid": _runtime.os.getpid(),
        }
    )  # Publish completion only after persistence and terminal status transition


def ensure_feature_process_original_model_artifact(
    task,
    process_payload,
    model_prototype,
    status_state,
    status_queue,
    *,
    _runtime: ExperimentTransactionRuntime,
):
    """Rebuild only a missing original-trained model for augmented inference; never rewrite cached metrics."""

    original_task = dict(task)  # Reuse the exact original-training identity, not augmented testing ratio metadata.
    original_task["augmentation_ratio"] = None  # An augmented test must not change the original model's provenance.
    artifact_feature_set = (  # Use the original export slot.
        f"{task['feature_set']} -"
        f" {'Optimized Hyperparameters' if task['hyperparameters_enabled'] else 'Default Hyperparameters'}"
    )
    dataset_name = (
        _runtime.build_filename_safe_dataset_identity(
            _runtime.resolve_canonical_dataset_identity(str(process_payload["file"]), True)
        )
        if process_payload["execution_mode"] == "combined_files"
        else _runtime.os.path.basename(_runtime.os.path.dirname(process_payload["file"]))
    )  # Match the ordinary original-data export directory.
    artifact_context = _runtime.build_feature_process_artifact_context(
        original_task, process_payload, model_prototype
    )  # Preserve original-run, feature, and hyperparameter identity.
    artifact_paths = _runtime.resolve_stacking_model_artifact_paths(
        dataset_name,
        process_payload["file"],
        task["classifier_name"],
        artifact_feature_set,
        artifact_context,
        process_payload["config"],
    )  # Resolve canonical model paths.
    with _runtime.acquire_stacking_artifact_lock(
        artifact_paths["lock_path"] + ".rebuild.lock", exclusive=True
    ):  # Prevent multiple ratio workers from retraining the same model concurrently.
        existing_bundle, rejection_reason = _runtime.load_existing_model_if_available(
            task["classifier_name"],
            process_payload["file"],
            dataset_name,
            artifact_feature_set,
            artifact_context,
            config=process_payload["config"],
        )  # Verify the entire loaded model and preprocessing, not only artifact metadata.
        if existing_bundle is not None:  # Reuse only a fully compatible original-trained model.
            del existing_bundle  # Release the temporary validation bundle before returning.
            return  # Avoid retraining when prediction can safely reuse the saved classifier.
        if _runtime.feature_process_runtime_skip_requested(
            task, process_payload
        ):  # Honor cancellation before starting expensive reconstruction.
            raise _runtime.RuntimeSkipRequested(
                f"Runtime skip requested before model reconstruction for {task['classifier_name']}"
            )
        _runtime.log_feature_process_combination(
            task,
            status_state,
            f"Original model artifact rejected ({rejection_reason}); retraining on original data without changing"
            " cached results",
        )  # Report why original model reconstruction is required.
        resources = _runtime.prepare_feature_process_original_resources(
            process_payload
        )  # Reuse coordinator-owned original train/test memmaps and exact fitted preprocessing.
        try:
            model = _runtime.clone(model_prototype)  # Never mutate the model prototype shared with other experiments.
            X_train, y_train = resources["X_train"], resources["y_train"]  # Use only the original training partition.
            if _runtime.is_lstm_classifier_name(
                task["classifier_name"]
            ):  # Preserve original source-local chronological sequence preparation.
                with indexed_sequences():
                    X_train, y_train, _, _, _ = _runtime.prepare_lstm_sequence_evaluation_inputs(
                        model,
                        resources["X_train"],
                        resources["y_train"],
                        resources["X_test"],
                        resources["y_test"],
                        resources.get("train_row_metadata"),
                        resources.get("test_row_metadata"),
                    )

            def cancellation_checker():
                return _runtime.feature_process_runtime_skip_requested(task, process_payload)

            _runtime.log_training_phase(
                artifact_feature_set,
                task["classifier_name"],
                "Artifact reconstruction",
                "Started",
                task["hyperparameters_enabled"],
                None,
            )  # Report a fit without counting a second original experiment.
            _runtime.fit_classifier_with_progress(
                model,
                X_train,
                y_train,
                artifact_feature_set,
                task["classifier_name"],
                config=process_payload["config"],
                hyperparameters_enabled=task["hyperparameters_enabled"],
                augmentation_ratio=None,
                cancellation_checker=cancellation_checker,
                local_combination_index=task.get("feature_local_position"),
                local_combination_total=task.get("feature_local_total"),
                active_workers_callback=lambda: _runtime.format_active_workers_suffix(
                    **_runtime.build_feature_process_active_worker_status(status_state, process_payload)
                ),
                eta_callback=lambda eta_label, eta_seconds: _runtime.publish_feature_process_training_eta_event(
                    task, process_payload, status_queue, eta_label, eta_seconds, status_state
                ),
            )  # Forward the first factual reconstruction-training ETA through the coordinator.
            if cancellation_checker():  # Avoid publishing artifacts after an active skip.
                raise _runtime.RuntimeSkipRequested(
                    f"Runtime skip requested after model reconstruction for {task['classifier_name']}"
                )
            exported_path = _runtime.export_model_and_scaler(
                model,
                resources["scaler"],
                dataset_name,
                task["classifier_name"],
                feature_set=artifact_feature_set,
                dataset_csv_path=process_payload["file"],
                config=process_payload["config"],
                artifact_context=artifact_context,
                label_encoder=resources["label_encoder"],
                transformer=resources["transformer"],
                force_replace_incompatible=True,
            )  # Replace a fully rejected artifact while preserving all historical result CSVs.
            rebuilt_bundle, rebuilt_rejection = (
                _runtime.load_existing_model_if_available(
                    task["classifier_name"],
                    process_payload["file"],
                    dataset_name,
                    artifact_feature_set,
                    artifact_context,
                    config=process_payload["config"],
                )
                if exported_path
                else (None, "model export failed")
            )  # Verify that the saved model is genuinely loadable and compatible for augmented inference.
            if rebuilt_bundle is None:  # Do not evaluate with an unverified or incompatible newly trained model.
                raise RuntimeError(
                    f"Reconstructed model artifact failed verification for {task['feature_set']} -"
                    f" {task['classifier_name']}: {rebuilt_rejection}"
                )
            del rebuilt_bundle  # Release the verification model before opening augmentation data.
            _runtime.log_training_phase(
                artifact_feature_set,
                task["classifier_name"],
                "Artifact reconstruction",
                "Completed",
                task["hyperparameters_enabled"],
                None,
            )  # Report successful reconstruction separately from result recovery.
            _runtime.log_feature_process_combination(
                task,
                status_state,
                "Original model artifact reconstruction completed; historical cached metrics preserved",
            )  # Explain the independent recovery outcome.
        finally:
            _runtime.cleanup_feature_process_original_resources(
                resources
            )  # Always release temporary feature memmaps, even on failed fitting.
            _runtime.gc.collect()  # Release trained model memory before augmented model loading.


def predict_feature_process_augmented_lstm(
    task,
    process_payload,
    ratio_data,
    artifact_bundle,
    y_encoded,
    prediction_rows,
    model_feature_indices,
    *,
    _runtime: ExperimentTransactionRuntime,
):
    """
    Predict source-local chronological augmented windows in bounded batches.

    :param task: Active LSTM combination and runtime cancellation identity.
    :param process_payload: Runtime configuration and original source metadata.
    :param ratio_data: Row-aligned augmented features, labels, file IDs, and original row orders.
    :param artifact_bundle: Validated original-trained model, scaler, and feature transformer.
    :param y_encoded: Encoded augmented labels aligned with ratio rows.
    :param prediction_rows: Maximum transformed source rows retained in a single batch.
    :param model_feature_indices: Ordered selected feature indices, or None for full/PCA features.
    :return: Sequence-aligned labels, predictions, preprocessing seconds, and prediction seconds.
    """

    if "source_codes" not in ratio_data or "row_orders" not in ratio_data:  # Refuse unproven source group identity.
        raise _runtime.LSTMSequenceMetadataError(
            "Augmented LSTM requires source_codes and row_orders aligned with sampled feature rows"
        )
    source_codes = _runtime.np.asarray(
        ratio_data["source_codes"], dtype=_runtime.np.int64
    )  # Read compact source identity vector.
    row_orders = _runtime.np.asarray(
        ratio_data["row_orders"], dtype=_runtime.np.int64
    )  # Read original cleaned-row chronology.
    if len(source_codes) != len(y_encoded) or len(row_orders) != len(y_encoded):  # Reject mismatched sidecar metadata.
        raise _runtime.LSTMSequenceMetadataError("Augmented LSTM source provenance is not row-aligned")
    params = artifact_bundle["model"].get_params(deep=False)  # Match the fitted LSTM's sequence parameters.
    sequence_length = int(params.get("sequence_length", 8))  # Read trained window width.
    sequence_stride = int(params.get("sequence_stride", 1))  # Read trained sliding stride.
    minimum_group_length = int(params.get("minimum_group_length", sequence_length))  # Preserve fitted group policy.
    label_strategy = str(params.get("label_strategy", "final_timestep"))  # Preserve fitted label alignment.
    mixed_policy = str(params.get("mixed_label_window_policy", "keep"))  # Preserve mixed-label handling.
    if prediction_rows < sequence_length:  # Always fit at least one complete window per batch.
        prediction_rows = sequence_length  # Bound only by the configured row cap and minimum sequence width.
    labels_parts = []  # Accumulate only compact sequence labels.
    prediction_parts = []  # Accumulate only compact sequence predictions.
    preprocessing_seconds = 0.0  # Account for sequence-aware feature transformation.
    prediction_seconds = 0.0  # Account for LSTM inference without training time.
    for source_code in _runtime.np.unique(source_codes):  # Never form windows spanning distinct augmented files.
        positions = _runtime.np.flatnonzero(source_codes == source_code)  # Select sampled rows from this exact source.
        positions = positions[
            _runtime.np.argsort(row_orders[positions], kind="mergesort")
        ]  # Restore original sampled source chronology.
        if len(positions) < max(sequence_length, minimum_group_length):  # Match the sequence builder's group threshold.
            continue  # Exclude groups too short to support a verified window.
        total_windows = (
            len(positions) - sequence_length
        ) // sequence_stride + 1  # Compute exact source-local sliding-window count.
        windows_per_batch = max(
            1, (prediction_rows - sequence_length) // sequence_stride + 1
        )  # Bound each batch's transformed rows.
        for window_offset in range(
            0, total_windows, windows_per_batch
        ):  # Anchor all batches to the source's stride origin.
            if _runtime.feature_process_runtime_skip_requested(
                task, process_payload
            ):  # Honor active worker cancellation.
                raise _runtime.RuntimeSkipRequested("Runtime skip requested during augmented LSTM sequence inference")
            count = min(windows_per_batch, total_windows - window_offset)  # Resolve current sequence count.
            first_row = window_offset * sequence_stride  # Include the required overlap with earlier batches.
            last_row = first_row + (count - 1) * sequence_stride + sequence_length  # Include the final complete window.
            batch_positions = positions[first_row:last_row]  # Never create cross-file sequences.
            preprocessing_started = _runtime.time.perf_counter()  # Time scaling, projection, and sequence assembly.
            scaled = _runtime.np.asarray(
                artifact_bundle["scaler"].transform(ratio_data["X_raw"][batch_positions])
            )  # Scale bounded sampled rows.
            if artifact_bundle["transformer"] is not None:  # Apply the fitted PCA projection when present.
                transformed = _runtime.np.asarray(
                    artifact_bundle["transformer"].transform(scaled)
                )  # Preserve the trained model's projected schema.
            elif model_feature_indices is None:  # Full Features uses all original scaled columns.
                transformed = scaled  # Avoid an unnecessary feature copy.
            else:  # GA/RFE/Extra Trees use exactly the fitted feature order.
                transformed = scaled[:, model_feature_indices]  # Select features after scaling.
            metadata = _runtime.pd.DataFrame(
                {
                    "source_file": _runtime.np.full(len(batch_positions), int(source_code), dtype=_runtime.np.int64),
                    "row_order": row_orders[batch_positions],
                }
            )  # Preserve source and chronology per sampled row.
            with indexed_sequences():
                windows, expected, _ = _runtime.build_lstm_sequence_windows(
                    transformed,
                    y_encoded[batch_positions],
                    metadata,
                    sequence_length,
                    sequence_stride,
                    sequence_length,
                    label_strategy,
                    mixed_policy,
                )  # Reuse the trained sequence policy.
            preprocessing_seconds += (
                _runtime.time.perf_counter() - preprocessing_started
            )  # Record preprocessing runtime.
            prediction_started = _runtime.time.perf_counter()  # Time only model prediction.
            predicted = _runtime.np.asarray(artifact_bundle["model"].predict(windows), dtype=_runtime.np.int64).reshape(
                -1
            )  # Predict verified three-dimensional inputs.
            prediction_seconds += _runtime.time.perf_counter() - prediction_started  # Accumulate prediction time.
            if len(predicted) != len(expected):  # Never persist misaligned metrics.
                raise _runtime.LSTMSequenceMetadataError(
                    "Augmented LSTM prediction count differs from sequence label count"
                )
            labels_parts.append(
                _runtime.np.asarray(expected, dtype=_runtime.np.int64)
            )  # Retain only sequence-aligned target labels.
            prediction_parts.append(predicted)  # Retain only sequence-aligned predictions.
            del scaled, transformed, metadata, windows  # Release large batch allocations promptly.
    if not labels_parts:  # Explicitly refuse absent windows rather than fabricate zero-row results.
        raise _runtime.LSTMSequenceMetadataError("Augmented LSTM produced no valid source-local sequences")
    return (
        _runtime.np.concatenate(labels_parts),
        _runtime.np.concatenate(prediction_parts),
        preprocessing_seconds,
        prediction_seconds,
    )  # Return only sequence-level evidence.


def build_feature_process_augmented_training_data(
    task,
    process_payload,
    resources,
    ratio_data,
    *,
    _runtime: ExperimentTransactionRuntime,
):
    """Materialize one feature-worker augmented training partition without modifying original test data.

    :param task: Active train-augmentation task descriptor.
    :param process_payload: Shared worker configuration and feature metadata.
    :param resources: Original split feature resources for one feature worker.
    :param ratio_data: Synthetic source features and encoded labels for one ratio.
    :return: Worker-owned training arrays, LSTM metadata, and cleanup directory.
    """

    selected_positions = _runtime.select_synthetic_training_indices(
        ratio_data["y_encoded"],
        resources["y_train"],
        float(task["augmentation_ratio"]),
        config=process_payload["config"],
        class_labels=process_payload["label_classes"],
    )  # Select class-proportional synthetic rows from original train class counts.
    train_rows = int(resources["X_train"].shape[0])  # Preserve original training row count.
    synthetic_rows = int(len(selected_positions))  # Record selected synthetic training row count.
    feature_count = int(resources["X_train"].shape[1])  # Preserve active feature representation width.
    temp_dir = _runtime.create_feature_process_temp_directory(
        process_payload["file"], config=process_payload["config"]
    )  # Create worker-owned backing for combined training arrays.
    X_path = _runtime.os.path.join(
        temp_dir, "X_train_augmented.dat"
    )  # Resolve worker-owned combined feature backing path.
    y_path = _runtime.os.path.join(
        temp_dir, "y_train_augmented.dat"
    )  # Resolve worker-owned combined label backing path.
    X_output = _runtime.np.memmap(
        X_path,
        dtype=resources["X_train"].dtype,
        mode="w+",
        shape=(train_rows + synthetic_rows, feature_count),
        order="C",
    )  # Allocate disk-backed combined training features.
    y_output = _runtime.np.memmap(
        y_path, dtype=resources["y_train"].dtype, mode="w+", shape=(train_rows + synthetic_rows,), order="C"
    )  # Allocate disk-backed combined training labels.
    chunk_rows = max(
        1,
        int(
            process_payload["config"]
            .get("stacking", {})
            .get("memory_management", {})
            .get("process_memmap_chunk_rows", 100000)
        ),
    )  # Preserve configured bounded copy size.
    try:  # Release partial mappings and backing on any materialization failure.
        for start in range(0, train_rows, chunk_rows):  # Copy original train rows in bounded slices.
            end = min(start + chunk_rows, train_rows)  # Resolve bounded original slice end.
            X_output[start:end] = resources["X_train"][start:end]  # Preserve original feature values and ordering.
            y_output[start:end] = resources["y_train"][start:end]  # Preserve original training labels.
        model_indices = process_payload["feature_metadata"].get(
            "indices"
        )  # Resolve selected original columns when feature mode is not full or PCA.
        from utils.stacking.synthetic_lineage import worker_audit, finish_worker

        audit = worker_audit(resources)
        for output_start in range(
            0, synthetic_rows, chunk_rows
        ):  # Transform selected synthetic rows in bounded slices.
            output_end = min(output_start + chunk_rows, synthetic_rows)  # Resolve bounded synthetic slice end.
            positions = selected_positions[output_start:output_end]  # Resolve current synthetic source positions.
            scaled = _runtime.np.asarray(
                resources["scaler"].transform(ratio_data["X_raw"][positions])
            )  # Apply scaler fitted only on original training data.
            audit.observe(scaled)
            if resources["transformer"] is not None:  # Apply PCA fitted only from permitted training data.
                transformed = _runtime.np.asarray(
                    resources["transformer"].transform(scaled)
                )  # Preserve active PCA feature schema.
            elif model_indices is None:  # Reuse all scaled columns for full features.
                transformed = scaled  # Avoid unnecessary feature copy.
            else:  # Select exact configured feature columns after scaling.
                transformed = scaled[:, model_indices]  # Preserve active selected-feature schema.
            X_output[train_rows + output_start : train_rows + output_end] = (
                transformed  # Persist bounded synthetic training features.
            )
            y_output[train_rows + output_start : train_rows + output_end] = ratio_data["y_encoded"][
                positions
            ]  # Persist aligned synthetic labels.
            del scaled, transformed  # Release bounded transformation arrays before next slice.
        finish_worker(audit, resources, process_payload["config"])
        X_output.flush()  # Publish complete combined training features before fitting.
        y_output.flush()  # Publish complete combined training labels before fitting.
        train_metadata = None  # Preserve LSTM provenance only when classifier needs sequences.
        if _runtime.is_lstm_classifier_name(
            task["classifier_name"]
        ):  # Build source-local chronological metadata for augmented LSTM training.
            source_values = _runtime.np.asarray(
                ratio_data.get("source_codes", _runtime.np.zeros(synthetic_rows, dtype=_runtime.np.int64))
            )[
                selected_positions
            ]  # Preserve synthetic source boundaries.
            order_values = _runtime.np.asarray(
                ratio_data.get("row_orders", _runtime.np.arange(len(ratio_data["y_encoded"]), dtype=_runtime.np.int64))
            )[
                selected_positions
            ]  # Preserve synthetic source chronology.
            synthetic_metadata = _runtime.pd.DataFrame(
                {"source_file": [f"synthetic_{value}" for value in source_values], "row_order": order_values}
            )  # Prevent windows crossing original and synthetic sources.
            train_metadata = _runtime.pd.concat(
                (resources["train_row_metadata"], synthetic_metadata), ignore_index=True
            )  # Align LSTM metadata with combined training rows.
        return {
            "X_train": X_output,
            "y_train": y_output,
            "train_metadata": train_metadata,
            "temp_dir": temp_dir,
            "synthetic_rows": synthetic_rows,
            "synthetic_selection_sha256": (
                _runtime.hashlib.sha256(_runtime.np.ascontiguousarray(selected_positions, dtype="<i8")).hexdigest()
            ),
        }  # Return worker-owned combined training resources.
    except Exception:  # Remove partial worker-owned mappings before propagating failure.
        _runtime.cleanup_feature_process_directory(
            temp_dir, arrays=[X_output, y_output]
        )  # Release exact partial augmented training backing.
        raise  # Preserve materialization failure.


def cleanup_feature_process_augmented_training_data(
    training_data,
    *,
    _runtime: ExperimentTransactionRuntime,
):
    """Release one worker-owned augmented training partition.

    :param training_data: Combined training resources returned by augmentation materialization.
    :return: None.
    """

    if not training_data:  # Treat absent materialization as an idempotent cleanup.
        return  # Avoid filesystem work when no augmented data exists.
    arrays = [training_data.get("X_train"), training_data.get("y_train")]  # Collect only worker-owned mappings.
    temp_dir = training_data.get("temp_dir")  # Resolve exact worker-owned directory.
    training_data.clear()  # Drop metadata and mappings before directory deletion.
    _runtime.cleanup_feature_process_directory(
        temp_dir, arrays=arrays
    )  # Close mappings and delete exact augmented backing.


def collect_feature_process_results(
    tasks,
    process_payload,
    *,
    _runtime: ExperimentTransactionRuntime,
):
    """
    Collect final persistent-process results and augmentation comparisons.

    :param tasks: Complete ordered task descriptor list.
    :param process_payload: Small shared process payload.
    :return: Tuple of globally ordered result rows and comparison rows.
    """

    execution_id = _runtime.ensure_execution_id(
        process_payload["config"]
    )  # Resolve current execution identity for skipped-combination filtering
    skipped_global_ids = {
        global_id
        for (_, global_id), metadata in _runtime.RUNTIME_COMBINATION_REGISTRY.snapshot(execution_id).items()
        if metadata.get("lifecycle_state") == _runtime.REGISTRY_SKIPPED
    }  # Exclude runtime-skipped work from required persisted results
    final_cache = _runtime.load_cache_results(
        process_payload["cache_ref_file"], config=process_payload["config"], notify_discovery=False
    )  # Reload the authoritative cache after all child transactions
    results_by_global_id = {}  # Accumulate exact final rows under original global identities
    results_by_mode: dict[tuple[bool, float | None], dict[tuple[str, str], dict]] = {}  # Group result rows by mode.
    for task in tasks:  # Verify every dynamic plan combination exactly once
        if int(task["global_id"]) in skipped_global_ids:  # Runtime skip intentionally produces no successful row
            continue  # Preserve current-execution-only skip semantics without poisoning cache
        result_entry = _runtime.feature_process_cache_result(
            {**task, "collect_committed": True}, final_cache, process_payload["attack_types_combined"]
        )  # Recover the exact final shape-compatible row
        if result_entry is None:  # Reject a missing or incompatible final combination
            raise RuntimeError(
                f"Final cache is missing Global ID {task['global_id']}: {task['feature_set']} -"
                f" {task['classifier_name']}"
            )  # Surface exact missing identity
        results_by_global_id[task["global_id"]] = result_entry  # Preserve the original global ordering identity
        results_by_mode.setdefault((task["hyperparameters_enabled"], task["augmentation_ratio"]), {})[
            (task["feature_set"], task["classifier_name"])
        ] = result_entry  # Build existing comparison input mappings
    ordered_results = [
        results_by_global_id[task["global_id"]] for task in tasks if int(task["global_id"]) not in skipped_global_ids
    ]  # Restore the authoritative evaluation-plan order for successful work only
    comparison_results = []  # Accumulate existing ratio comparison rows across HP modes
    hp_modes = list(
        dict.fromkeys(task["hyperparameters_enabled"] for task in tasks)
    )  # Preserve default-first hyperparameter mode order
    augmentation_ratios = list(
        dict.fromkeys(task["augmentation_ratio"] for task in tasks if task["augmentation_ratio"] is not None)
    )  # Preserve configured ratio order
    for hyperparameters_enabled in hp_modes:  # Build comparisons within each matching hyperparameter mode
        original_results = results_by_mode.get(
            (hyperparameters_enabled, None), {}
        )  # Resolve this mode's original baseline mapping
        ratio_results = {
            ratio: results_by_mode.get((hyperparameters_enabled, ratio), {})
            for ratio in augmentation_ratios
            if results_by_mode.get((hyperparameters_enabled, ratio), {})
        }  # Resolve only completed ratio mappings
        if not original_results or not ratio_results:  # Skip comparison generation when augmentation is absent
            continue  # Move to the next hyperparameter mode
        mode_comparisons = _runtime.generate_ratio_comparison_report(
            original_results, ratio_results, config=process_payload["config"]
        )  # Reuse unchanged comparison metric calculations and output
        hp_label = (
            "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
        )  # Resolve the comparison export mode label
        for comparison_row in mode_comparisons:  # Annotate every existing comparison row
            comparison_row["hyperparameter_mode"] = hp_label  # Preserve default and optimized comparison separation
        comparison_results.extend(mode_comparisons)  # Append this HP mode's unchanged comparison results
    return ordered_results, comparison_results  # Return exact global results and existing comparison output
