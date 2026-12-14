"""Notification coordinator implementation for stacking.

The structural runtime interface lists only the collaborators used by this
domain. The entry point remains their owner; lookups stay live so callbacks,
mutable process state, and tests retain their existing semantics.
"""

from collections.abc import Callable
from contextlib import nullcontext

from utils.stacking.run_context import current, task_scope
from typing import Any, Protocol


class NotificationCoordinatorRuntime(Protocol):
    """Structural contract for live domain collaborators."""

    BackgroundColors: Any
    CONFIG: Any
    NEW_BEST_RESULTS_BY_DATASET: Any
    NEW_BEST_RESULTS_LOCK: Any
    Path: Any
    Style: Any
    TELEGRAM_BOT: Any
    accept_telegram_message: Any
    build_cached_telegram_result_messages: Callable[..., Any]
    build_feature_process_training_eta_message: Callable[..., Any]
    build_feature_process_training_start_message: Callable[..., Any]
    build_new_best_result_message: Callable[..., Any]
    build_telegram_combination_header: Callable[..., Any]
    calculate_execution_time: Callable[..., Any]
    copy: Any
    deserialize_cache_dataframe: Callable[..., Any]
    format_active_workers_suffix: Callable[..., Any]
    format_training_combination_prefix: Any
    format_training_resource_suffix: Callable[..., Any]
    get_cache_backup_path: Callable[..., Any]
    get_stacking_results_file_path: Callable[..., Any]
    normalize_final_identity_dataframe: Callable[..., Any]
    notify_new_best_result_if_applicable: Callable[..., Any]
    persist_best_result_artifacts_safely: Callable[..., Any]
    read_validated_final_results_file: Callable[..., Any]
    register_known_best_result: Callable[..., Any]
    resolve_persisted_augmentation_ratio: Callable[..., Any]
    resolve_result_dataset_identity: Callable[..., Any]
    resolve_result_metric_float: Callable[..., Any]
    send_feature_process_result_notification: Callable[..., Any]
    send_telegram_message: Any


def register_known_best_result(
    result_entry,
    *,
    _runtime: NotificationCoordinatorRuntime,
):
    """
    Register one known result without sending notifications.

    :param result_entry: Result entry already known to the execution.
    :return: None.
    """

    dataset_identity = _runtime.resolve_result_dataset_identity(
        result_entry
    )  # Resolve exact result-row dataset identity.
    f1_value = _runtime.resolve_result_metric_float(
        result_entry, "weighted_f1_score"
    )  # Resolve comparable weighted F1 value with legacy read fallback.
    if dataset_identity is None or f1_value is None:  # Ignore rows without comparable dataset and F1.
        return  # Leave best state unchanged.
    current_best = _runtime.NEW_BEST_RESULTS_BY_DATASET.get(dataset_identity)  # Read current dataset best state.
    current_f1 = (
        _runtime.resolve_result_metric_float(current_best, "weighted_f1_score")
        if isinstance(current_best, dict)
        else None
    )  # Resolve current best weighted F1.
    if current_f1 is None or f1_value > current_f1:  # Use strict F1 improvement for state updates.
        _runtime.NEW_BEST_RESULTS_BY_DATASET[dataset_identity] = _runtime.copy.deepcopy(
            result_entry
        )  # Store an isolated copy of the authoritative row.


def initialize_new_best_result_state(
    reference_path,
    cache_dict,
    config,
    *,
    _runtime: NotificationCoordinatorRuntime,
):
    """
    Initialize dataset best state from authoritative loaded result sources.

    :param reference_path: Dataset file or directory path used by active result storage.
    :param cache_dict: Cache mapping loaded by the active execution flow.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Preserve established configuration fallback.
        config = _runtime.CONFIG  # Use global configuration.
    with _runtime.NEW_BEST_RESULTS_LOCK:  # Serialize initialization with result completion notifications.
        for known_result in (cache_dict or {}).values():  # Seed from cache rows the active flow loaded.
            if isinstance(known_result, dict):  # Accept only result mappings.
                _runtime.register_known_best_result(known_result)  # Register without notification.
        for final_path in (
            _runtime.get_stacking_results_file_path(reference_path, config=config),
            _runtime.Path(
                _runtime.get_cache_backup_path(
                    str(_runtime.get_stacking_results_file_path(reference_path, config=config))
                )
            ),
        ):  # Include active final result and backup when present.
            if not final_path.is_file():  # Skip absent final sources.
                continue  # Move to the next source.
            try:  # Keep legacy final read failures nonfatal.
                final_df = _runtime.read_validated_final_results_file(
                    str(final_path), config=config
                )  # Read through production final-result validation.
                for final_result in _runtime.deserialize_cache_dataframe(
                    _runtime.normalize_final_identity_dataframe(final_df, config=config)
                ).values():  # Convert final rows into production result entries.
                    _runtime.register_known_best_result(final_result)  # Register without notification.
            except Exception as exc:  # Report unusable final source without blocking experiments.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Warning: New-best initialization skipped final result source"
                    f" {_runtime.BackgroundColors.CYAN}{final_path}{_runtime.BackgroundColors.YELLOW}:"
                    f" {exc}{_runtime.Style.RESET_ALL}"
                )  # Log skipped historical source.


def notify_new_best_result_if_applicable(
    result_entry,
    y_true,
    y_pred,
    label_classes,
    cache_ref_file,
    config,
    *,
    _runtime: NotificationCoordinatorRuntime,
):
    """
    Notify when one new result establishes a dataset-specific best F1.

    :param result_entry: Newly completed and persisted result entry.
    :param y_true: Exact true labels used by metric calculation, when locally available.
    :param y_pred: Exact predictions used by metric calculation, when locally available.
    :param label_classes: Original class names in fitted encoder order, when locally available.
    :param cache_ref_file: Dataset reference used by existing cache placement, when locally available.
    :param config: Active runtime configuration dictionary, when locally available.
    :return: True when a new-best notification was emitted or attempted.
    """

    dataset_identity = _runtime.resolve_result_dataset_identity(
        result_entry
    )  # Resolve exact result-row dataset identity.
    f1_value = _runtime.resolve_result_metric_float(
        result_entry, "weighted_f1_score"
    )  # Resolve comparable weighted F1 value with legacy read fallback.
    if dataset_identity is None or f1_value is None:  # Ignore incomplete or malformed rows.
        return False  # Report no notification.
    with _runtime.NEW_BEST_RESULTS_LOCK:  # Make comparison and update atomic within this process.
        previous_best = _runtime.NEW_BEST_RESULTS_BY_DATASET.get(
            dataset_identity
        )  # Read prior dataset best before current update.
        previous_f1 = (
            _runtime.resolve_result_metric_float(previous_best, "weighted_f1_score")
            if isinstance(previous_best, dict)
            else None
        )  # Resolve prior weighted F1.
        if previous_f1 is not None and f1_value <= previous_f1:  # Enforce strict F1 improvement only.
            return False  # Report no notification for lower or tied F1.
        message = _runtime.build_new_best_result_message(
            result_entry, previous_best if isinstance(previous_best, dict) else None
        )  # Build notification before state mutation.
        _runtime.NEW_BEST_RESULTS_BY_DATASET[dataset_identity] = _runtime.copy.deepcopy(
            result_entry
        )  # Update best state exactly once for this completed row.
    print(
        f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{message}{_runtime.Style.RESET_ALL}"
    )  # Emit clear terminal notification with existing colors.
    try:  # Isolate Telegram transport from experiment execution.
        _runtime.send_telegram_message(_runtime.TELEGRAM_BOT, message)  # Reuse established Telegram mechanism.
    except Exception as telegram_error:  # Preserve existing failure-handling style for notification transport.
        print(
            f"{_runtime.BackgroundColors.YELLOW}New-best Telegram notification failed:"
            f" {telegram_error}{_runtime.Style.RESET_ALL}"
        )  # Log transport failure without corrupting execution.
    if (
        y_true is not None and y_pred is not None and label_classes is not None and cache_ref_file is not None
    ):  # Persist artifacts only when exact local evaluation data accompanies a genuine new best.
        _runtime.persist_best_result_artifacts_safely(
            result_entry,
            y_true,
            y_pred,
            label_classes,
            cache_ref_file,
            config if isinstance(config, dict) else _runtime.CONFIG,
        )  # Preserve evidence after authoritative cache persistence and comparison.
    return True  # Report notification attempt.


def build_feature_process_notification_result(
    result_entry,
    *,
    _runtime: NotificationCoordinatorRuntime,
):
    """
    Build a matrix-free notification result from one persisted cache row.

    :param result_entry: Persisted classifier result entry.
    :return: Small scalar-only notification result mapping.
    """

    fields = (
        "dataset",
        "feature_set",
        "experiment_run",
        "hyperparameter_mode",
        "model_name",
        "execution_mode",
        "experiment_mode",
        "augmentation_ratio",
        "accuracy",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1_score",
        "macro_f1_score",
        "per_class_f1_scores",
        "fpr",
        "fnr",
        "elapsed_time_s",
    )  # List only fields required for identity, completion, and cache notifications.
    notification_result = {
        field: result_entry.get(field) for field in fields
    }  # Exclude estimators, matrices, predictions, probabilities, and feature lists.
    for metric_name in (
        "weighted_precision",
        "weighted_recall",
        "weighted_f1_score",
    ):  # Populate canonical weighted metrics from legacy rows.
        notification_result[metric_name] = _runtime.resolve_result_metric_float(
            result_entry, metric_name
        )  # Apply read-only compatibility aliases.
    return notification_result  # Return canonical scalar notification fields.


def _notification_scope(task: dict, runtime: NotificationCoordinatorRuntime):
    """Recover a child task identity without changing standalone notification callers."""
    if current() is None:
        return nullcontext()
    return task_scope(task, task.get("attack_types_combined"), runtime)


def _counter(task: dict, dynamic_total: int) -> str:
    """Pair the canonical ID with its original total, including exclusions."""
    total = int(task.get("canonical_total") or dynamic_total)
    label = f"{int(task['global_id'])}/{total}"
    if total != dynamic_total:
        return f"{label} (canonical ID, {dynamic_total} eligible)"
    return label


def build_feature_process_training_start_message(
    task,
    dynamic_total,
    eta_label,
    resource_snapshot,
    *,
    _runtime: NotificationCoordinatorRuntime,
):
    """
    Build one persistent-process classifier training-start Telegram message.

    :param task: Authoritative feature-process task descriptor.
    :param dynamic_total: Actual evaluation-plan length.
    :param eta_label: Factual initial ETA label.
    :param resource_snapshot: Already-collected resource snapshot.
    :return: Human-readable Telegram message body.
    """

    combination_header = _runtime.build_telegram_combination_header(
        task["feature_set"],
        task["classifier_name"],
        task["augmentation_ratio"],
        task["hyperparameters_enabled"],
        include_model=False,
        experiment_run=task["experiment_run"],
    )  # Build configuration identity without trailing classifier.
    local_position = task.get("feature_local_position")  # Read feature-local plan position when present.
    local_total = task.get("feature_local_total")  # Read feature-local plan total when present.
    local_label = (
        f"{local_position}/{local_total}" if local_position is not None and local_total is not None else "unavailable"
    )  # Format local position without inventing missing data.
    previous_duration_label = str(
        task.get("previous_run_duration_label", "unavailable") or "unavailable"
    )  # Read resolved historical duration label.
    eta_pending_label = str(
        task.get("eta_pending_run_experiments_label", "unavailable") or "unavailable"
    )  # Read pending-run historical duration label.
    resource_suffix = (  # Format start-time worker and resource suffix.
        f"{_runtime.format_active_workers_suffix(task.get('active_workers'), task.get('runnable_workers'))}{
            _runtime.format_training_resource_suffix(resource_snapshot, allow_worker_cpu=False)
        }"
    )
    return (  # Return compact start notification.
        f"[TRAINING START] Started {task['classifier_name']} classifier training | {combination_header} | Local"
        f" combination: {local_label} | Global combination: {_counter(task, dynamic_total)} | Initial"
        f" ETA: {eta_label} | Previous Run Duration: {previous_duration_label} | ETA Pending Run Experiments:"
        f" {eta_pending_label}{resource_suffix}"
    )


def build_feature_process_training_eta_message(
    task,
    dynamic_total,
    eta_label,
    resource_snapshot,
    *,
    _runtime: NotificationCoordinatorRuntime,
):
    """
    Build one persistent-process classifier training-ETA Telegram message.

    :param task: Authoritative feature-process task descriptor.
    :param dynamic_total: Actual evaluation-plan length.
    :param eta_label: Factual ETA label from the training progress reporter.
    :param resource_snapshot: Already-collected resource snapshot.
    :return: Human-readable Telegram message body.
    """

    combination_prefix = _runtime.format_training_combination_prefix(
        task.get("feature_local_position"), task.get("feature_local_total")
    )  # Reuse the feature-local combination prefix shown in detached training logs.
    combination_header = _runtime.build_telegram_combination_header(
        task["feature_set"],
        task["classifier_name"],
        task["augmentation_ratio"],
        task["hyperparameters_enabled"],
        include_model=False,
        experiment_run=task["experiment_run"],
    )  # Build configuration identity without trailing classifier.
    local_position = task.get("feature_local_position")  # Read feature-local plan position when present.
    local_total = task.get("feature_local_total")  # Read feature-local plan total when present.
    local_label = (
        f"{local_position}/{local_total}" if local_position is not None and local_total is not None else "unavailable"
    )  # Format local position without inventing missing data.
    previous_duration_label = str(
        task.get("previous_run_duration_label", "unavailable") or "unavailable"
    )  # Read resolved historical duration label.
    eta_pending_label = str(
        task.get("eta_pending_run_experiments_label", "unavailable") or "unavailable"
    )  # Read pending-run historical duration label.
    resource_suffix = (  # Format active worker, ETA resource suffix, and finish timestamp from already-collected data.
        f"{_runtime.format_active_workers_suffix(task.get('active_workers'), task.get('runnable_workers'))}{
            _runtime.format_training_resource_suffix(resource_snapshot, allow_worker_cpu=True)
        }{str(task.get('estimated_finish_time') or '')}"
    )
    # Return compact ETA notification.
    return (
        f"{combination_prefix} [TRAINING ETA] {task['classifier_name']} training ETA is now available |"
        f" {combination_header} | Local combination: {local_label} | Global combination:"
        f" {_counter(task, dynamic_total)} | ETA: {eta_label} | Previous Run Duration:"
        f" {previous_duration_label} | ETA Pending Run Experiments: {eta_pending_label}{resource_suffix}"
        if combination_prefix
        else (
            f"[TRAINING ETA] {task['classifier_name']} training ETA is now available | {combination_header} | Local"
            f" combination: {local_label} | Global combination: {_counter(task, dynamic_total)} | ETA:"
            f" {eta_label} | Previous Run Duration: {previous_duration_label} | ETA Pending Run Experiments:"
            f" {eta_pending_label}{resource_suffix}"
        )
    )


def send_feature_process_training_start_notification(
    status,
    tasks_by_global_id,
    dynamic_total,
    notified_training_start_global_ids,
    training_start_unavailable_global_ids,
    notification_acknowledgements,
    *,
    _runtime: NotificationCoordinatorRuntime,
):
    """
    Send one coordinator-owned classifier training-start notification.

    :param status: Worker lifecycle event from the multiprocessing queue.
    :param tasks_by_global_id: Authoritative evaluation-plan task mapping.
    :param dynamic_total: Actual evaluation-plan length.
    :param notified_training_start_global_ids: Coordinator-owned training-start identity set.
    :param training_start_unavailable_global_ids: Coordinator-owned identities whose start ETA was unavailable.
    :param notification_acknowledgements: Per-feature shared acknowledgement values.
    :return: True when a training-start event was handled.
    """

    feature_set_name = status.get("feature_set")  # Resolve reporting feature worker identity.
    global_id = status.get("global_id")  # Resolve original global task identity.
    acknowledgement = notification_acknowledgements.get(
        feature_set_name
    )  # Resolve this feature worker's shared acknowledgement.
    try:  # Guarantee worker release even when Telegram transport is unavailable.
        task = tasks_by_global_id.get(global_id)  # Resolve event through authoritative dynamic plan.
        if task is None or task.get("feature_set") != feature_set_name:  # Reject unknown or cross-feature start events.
            return True  # Treat malformed start event as handled for deterministic worker release.
        if global_id in notified_training_start_global_ids:  # Suppress duplicate start events inside one coordinator.
            return True  # Avoid a second start delivery attempt for one combination.
        eta_label = str(status.get("initial_eta") or "unavailable")  # Use only worker-supplied factual ETA text.
        message_task = {
            **task,
            "active_workers": status.get("active_workers"),
            "runnable_workers": status.get("runnable_workers"),
        }  # Add live worker count without mutating the plan.
        resource_snapshot = (
            status.get("worker_resource_snapshot") or {}
        )  # Read latest already-collected resource snapshot.
        telegram_msg = _runtime.build_feature_process_training_start_message(
            message_task, dynamic_total, eta_label, resource_snapshot
        )  # Build message from authoritative task fields.
        try:  # Isolate Telegram transport from scientific training.
            with _notification_scope(task, _runtime):
                accepted = _runtime.accept_telegram_message(_runtime.TELEGRAM_BOT, telegram_msg)
            if accepted is True:
                notified_training_start_global_ids.add(global_id)  # Suppress only durably accepted duplicates.
                if eta_label == "unavailable":
                    training_start_unavailable_global_ids.add(global_id)
        except Exception:  # Preserve existing Telegram failure isolation under patched senders.
            pass  # Keep training flow valid when notification delivery fails.
        return True  # Report handled start event.
    finally:  # Release exact feature worker after its start notification event is handled.
        if acknowledgement is not None and global_id is not None:  # Update only a production worker acknowledgement.
            with acknowledgement.get_lock():  # Serialize shared integer update across coordinator and child.
                acknowledgement.value = max(
                    int(acknowledgement.value), int(global_id)
                )  # Advance monotonically so stale events cannot block this task.


def send_feature_process_training_eta_notification(
    status,
    tasks_by_global_id,
    dynamic_total,
    notified_training_eta_global_ids,
    training_start_unavailable_global_ids,
    *,
    _runtime: NotificationCoordinatorRuntime,
):
    """
    Send one coordinator-owned classifier training-ETA notification.

    :param status: Worker lifecycle event from the multiprocessing queue.
    :param tasks_by_global_id: Authoritative evaluation-plan task mapping.
    :param dynamic_total: Actual evaluation-plan length.
    :param notified_training_eta_global_ids: Coordinator-owned training-ETA identity set.
    :param training_start_unavailable_global_ids: Coordinator-owned identities whose start ETA was unavailable.
    :return: True when a training-ETA event was handled.
    """

    feature_set_name = status.get("feature_set")  # Resolve reporting feature worker identity.
    global_id = status.get("global_id")  # Resolve original global task identity.
    eta_label = str(status.get("eta") or "")  # Read the worker-supplied formatted ETA label.
    task = tasks_by_global_id.get(global_id)  # Resolve event through authoritative dynamic plan.
    if task is None or task.get("feature_set") != feature_set_name:  # Reject unknown or cross-feature ETA events.
        return True  # Treat malformed ETA event as handled without external notification.
    if (
        global_id not in training_start_unavailable_global_ids
    ):  # Send ETA only after a start notification reported unavailable.
        return True  # Suppress ETA when start already had factual ETA or no start was sent.
    if global_id in notified_training_eta_global_ids:  # Suppress duplicate ETA events inside one coordinator.
        return True  # Avoid a second ETA delivery attempt for one training attempt.
    if (
        not eta_label or eta_label == "unavailable" or eta_label == "0s"
    ):  # Reject unavailable or completion-only ETA labels.
        return True  # Preserve one meaningful follow-up ETA only.
    message_task = {
        **task,
        "active_workers": status.get("active_workers"),
        "runnable_workers": status.get("runnable_workers"),
        "estimated_finish_time": status.get("estimated_finish_time"),
    }  # Add live worker count and ETA finish time without mutating the plan.
    resource_snapshot = status.get("worker_resource_snapshot") or {}  # Read latest already-collected resource snapshot.
    telegram_msg = _runtime.build_feature_process_training_eta_message(
        message_task, dynamic_total, eta_label, resource_snapshot
    )  # Build message from authoritative task fields and factual ETA.
    try:  # Isolate Telegram transport from scientific training.
        with _notification_scope(task, _runtime):
            accepted = _runtime.accept_telegram_message(_runtime.TELEGRAM_BOT, telegram_msg)
        if accepted is True:
            notified_training_eta_global_ids.add(global_id)  # Failed local acceptance remains retryable.
    except Exception:  # Preserve existing Telegram failure isolation under patched senders.
        pass  # Keep training flow valid when notification delivery fails.
    return True  # Report handled ETA event.


def send_feature_process_result_notification(
    task,
    result_entry,
    event,
    dynamic_total,
    notified_global_ids,
    new_best_decision,
    *,
    _runtime: NotificationCoordinatorRuntime,
):
    """
    Send one computed or cached persistent-process result notification.

    :param task: Authoritative evaluation-plan task descriptor.
    :param result_entry: Small fields copied from the persisted result row.
    :param event: Computed or cached terminal event.
    :param dynamic_total: Actual evaluation-plan length.
    :param notified_global_ids: Coordinator-owned notification identity set.
    :param new_best_decision: Optional shared signed global ID receiving the new-best decision.
    :return: True when this result consumed its sole notification attempt.
    """

    global_id = int(task["global_id"])  # Resolve the original global combination identity
    if event not in {"computed", "cached"}:  # Reject nonterminal notification events
        return False  # Leave unrelated lifecycle events untouched
    if global_id in notified_global_ids:  # Suppress a duplicate queue event in the single coordinator
        return False  # Preserve one application-level delivery attempt per combination
    expected_hyperparameter_mode = (
        "Optimized Hyperparameters" if task["hyperparameters_enabled"] else "Default Hyperparameters"
    )  # Resolve the authoritative plan mode
    expected_augmentation_ratio = _runtime.resolve_persisted_augmentation_ratio(
        task["experiment_mode"], task["augmentation_ratio"]
    )  # Resolve the authoritative persisted testing ratio
    actual_augmentation_ratio = _runtime.resolve_persisted_augmentation_ratio(
        result_entry.get("experiment_mode"), result_entry.get("augmentation_ratio")
    )  # Normalize the completed result ratio
    exact_identity_matches = (
        result_entry.get("experiment_run") == task["experiment_run"]
        and result_entry.get("feature_set") == task["feature_set"]
        and result_entry.get("model_name") == task["classifier_name"]
        and result_entry.get("hyperparameter_mode") == expected_hyperparameter_mode
        and result_entry.get("experiment_mode") == task["experiment_mode"]
        and actual_augmentation_ratio == expected_augmentation_ratio
    )  # Verify fresh completion metadata against its persisted result
    legacy_cache_identity_matches = (
        event == "cached"
        and result_entry.get("experiment_run") in {None, task["experiment_run"]}
        and result_entry.get("feature_set") in {None, task["feature_set"]}
        and result_entry.get("model_name") in {None, task["classifier_name"]}
        and result_entry.get("hyperparameter_mode") in {None, expected_hyperparameter_mode}
        and result_entry.get("experiment_mode") in {None, task["experiment_mode"]}
        and (result_entry.get("augmentation_ratio") is None or actual_augmentation_ratio == expected_augmentation_ratio)
    )  # Preserve accepted legacy cache notification semantics
    identity_matches = (exact_identity_matches or legacy_cache_identity_matches) and 1 <= global_id <= int(
        task.get("canonical_total") or dynamic_total
    )  # Require one authoritative dynamic plan identity for every notification
    if not identity_matches:  # Isolate malformed notification metadata from scientific completion
        return False  # Avoid sending stale or cross-feature result data
    if event == "computed":  # Restore the historical fresh-completion wording
        combination_header = _runtime.build_telegram_combination_header(
            task["feature_set"],
            task["classifier_name"],
            task["augmentation_ratio"],
            task["hyperparameters_enabled"],
            include_model=False,
            experiment_run=task["experiment_run"],
        )  # Reuse the established sequential combination formatter without trailing classifier
        telegram_msg = (  # Use authoritative weighted F1 with legacy read fallback.
            f"Finished combination {_counter(task, dynamic_total)}: {task['classifier_name']} - {combination_header}"
            f" with weighted F1: {_runtime.resolve_result_metric_float(result_entry, 'weighted_f1_score')} in"
            f" {_runtime.calculate_execution_time(0, result_entry.get('elapsed_time_s', 0))}"
        )
        telegram_msg += str(
            result_entry.get("comparison_suffix") or ""
        )  # Add measured comparison only when matching cached baselines exist.
    else:  # Preserve the established sequential cache-recovery semantics
        _, telegram_msg = _runtime.build_cached_telegram_result_messages(
            result_entry,
            task["feature_set"],
            task["classifier_name"],
            task["augmentation_ratio"],
            task["hyperparameters_enabled"],
            task["execution_mode"],
        )  # Reuse the existing cache message construction
    accepted = False
    try:  # Isolate Telegram transport from completed scientific work
        with _notification_scope(task, _runtime):
            accepted = _runtime.accept_telegram_message(_runtime.TELEGRAM_BOT, telegram_msg) is True
        if accepted:
            notified_global_ids.add(global_id)  # Reserve only after durable local acceptance.
    except (
        Exception
    ):  # Preserve the utility's existing silent delivery-failure semantics under patched or alternate senders
        pass  # Keep persisted result, status, and future cache recovery valid
    comparison_key = "_coordinator_new_best_decision"
    comparison_already_recorded = comparison_key in task
    if not comparison_already_recorded:
        with _notification_scope(task, _runtime):
            task[comparison_key] = (
                bool(_runtime.notify_new_best_result_if_applicable(result_entry)) if event == "computed" else False
            )  # Scientific comparison is independent from retrying durable notification acceptance.
    is_new_best = task[comparison_key]
    publication_key = "_coordinator_new_best_decision_published"
    if new_best_decision is not None and not task.get(
        publication_key, False
    ):  # A late notification retry must not overwrite the shared decision slot of a later task.
        with new_best_decision.get_lock():  # Serialize decision publication with worker reads.
            new_best_decision.value = (
                global_id if is_new_best else -global_id
            )  # Encode positive new-best and negative non-best outcomes for this task.
        task[publication_key] = True
    return accepted  # Scientific completion and new-best decisions do not depend on notification acceptance.


def handle_feature_process_result_notification(
    status,
    tasks_by_global_id,
    dynamic_total,
    notified_global_ids,
    notification_acknowledgements,
    new_best_decisions,
    *,
    _runtime: NotificationCoordinatorRuntime,
):
    """
    Handle one persisted worker result event and release its feature worker.

    :param status: Worker lifecycle event from the multiprocessing queue.
    :param tasks_by_global_id: Authoritative evaluation-plan task mapping.
    :param dynamic_total: Actual evaluation-plan length.
    :param notified_global_ids: Coordinator-owned notification identity set.
    :param notification_acknowledgements: Per-feature shared acknowledgement values.
    :param new_best_decisions: Optional per-feature shared signed best-result decisions.
    :return: True when a notification result event was handled.
    """

    notification_result = status.get(
        "notification_result"
    )  # Read only the small persisted-result fields from the event
    if not isinstance(notification_result, dict):  # Ignore ordinary lifecycle records and focused probe events
        return False  # Leave events without notification data unchanged
    feature_set_name = status.get("feature_set")  # Resolve the reporting feature worker identity
    global_id = status.get("global_id")  # Resolve the original global task identity
    acknowledgement = notification_acknowledgements.get(
        feature_set_name
    )  # Resolve only this feature worker's shared acknowledgement
    new_best_decision = (new_best_decisions or {}).get(
        feature_set_name
    )  # Resolve this worker's compact best-result response channel.
    try:  # Guarantee worker release even when notification metadata or transport is unavailable
        task = tasks_by_global_id.get(global_id)  # Resolve the event through the authoritative dynamic plan
        if task is None or task.get("feature_set") != feature_set_name:  # Reject unknown or cross-feature result events
            return True  # Mark malformed notification event as deterministically handled
        notification_result["comparison_suffix"] = str(
            status.get("comparison_suffix") or ""
        )  # Attach ephemeral comparison text for Telegram only.
        _runtime.send_feature_process_result_notification(
            task, notification_result, status.get("event"), dynamic_total, notified_global_ids, new_best_decision
        )  # Send result and publish authoritative comparison outcome.
        return True  # Report completion-event handling regardless of Telegram delivery outcome
    finally:  # Release the exact feature worker after its notification event is handled
        if (
            new_best_decision is not None and global_id is not None
        ):  # Ensure malformed notification data cannot leave worker waiting indefinitely.
            with new_best_decision.get_lock():  # Serialize fallback decision publication with worker reads.
                task = tasks_by_global_id.get(global_id) or {}
                if not task.get("_coordinator_new_best_decision_published", False) and abs(
                    int(new_best_decision.value)
                ) != int(
                    global_id
                ):  # Leave later tasks' slots intact when replaying an already-published decision.
                    new_best_decision.value = -int(
                        global_id
                    )  # Release worker with non-best outcome when coordinator could not compare the row.
        if acknowledgement is not None and global_id is not None:  # Update only a production worker acknowledgement
            with acknowledgement.get_lock():  # Serialize the shared integer update across coordinator and child
                acknowledgement.value = max(
                    int(acknowledgement.value), int(global_id)
                )  # Advance monotonically so stale duplicate events cannot release a future task incorrectly
