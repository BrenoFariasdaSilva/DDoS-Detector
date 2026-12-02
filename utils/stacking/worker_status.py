"""Persistent worker status transitions and process identity composition.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""

def read_feature_process_status(status_state, *, FEATURE_PROCESS_STATUS_INDEX):
    """
    Read synchronized feature-process status counters.

    :param status_state: Shared status mapping created by create_feature_process_status.
    :return: Plain dictionary containing consistent global and feature-local counters.
    """

    with status_state["lock"]:  # Serialize snapshot reads with every multi-counter transition
        global_status = {name: int(status_state["global"][index]) for name, index in FEATURE_PROCESS_STATUS_INDEX.items()}  # Copy global counters into process-local metadata
        feature_status = {feature_name: {name: int(values[index]) for name, index in FEATURE_PROCESS_STATUS_INDEX.items()} for feature_name, values in status_state["features"].items()}  # Copy every feature-local counter under the same lock
    return {"global": global_status, "features": feature_status}  # Return only small plain status values


def transition_feature_process_status(
    status_state,
    task,
    event,
    *,
    FEATURE_PROCESS_STATUS_INDEX,
    read_feature_process_status,
):
    """
    Apply one process-safe task status transition.

    :param status_state: Shared status mapping created by create_feature_process_status.
    :param task: Current feature-process task descriptor.
    :param event: One of started, cached, computed, failed, skipped, or skipped_running.
    :return: Status snapshot after the transition.
    """

    with status_state["lock"]:  # Update global and feature-local counters as one indivisible transition
        counter_groups = (status_state["global"], status_state["features"][task["feature_set"]])  # Resolve both scopes affected by this task
        if event not in {"started", "cached", "computed", "failed", "skipped", "skipped_running"}:  # Reject unknown lifecycle events before mutating either scope
            raise ValueError(f"Unsupported feature-process status event: {event}")  # Prevent partial counter mutation
        required_field = "pending" if event in {"started", "skipped"} else "running"  # Resolve source state consumed by this transition
        if any(values[FEATURE_PROCESS_STATUS_INDEX[required_field]] <= 0 for values in counter_groups):  # Validate both scopes before changing either
            raise RuntimeError(f"Cannot apply {event} to feature-process task outside {required_field}: {task.get('global_id')}")  # Surface duplicate or impossible transition atomically
        for values in counter_groups:  # Apply identical lifecycle movement to global and feature-local counters
            if event == "started":  # Move one dequeued task from pending to running
                values[FEATURE_PROCESS_STATUS_INDEX["pending"]] -= 1  # Remove one task from its pending queue
                values[FEATURE_PROCESS_STATUS_INDEX["running"]] += 1  # Register one currently running combination
            elif event == "cached":  # Complete one running task through final cache recovery
                values[FEATURE_PROCESS_STATUS_INDEX["running"]] -= 1  # Remove the task from active execution
                values[FEATURE_PROCESS_STATUS_INDEX["cached"]] += 1  # Count the concurrent cache recovery
                values[FEATURE_PROCESS_STATUS_INDEX["completed"]] += 1  # Count cached work as completed exactly once
            elif event == "computed":  # Complete one running task through successful persistence
                values[FEATURE_PROCESS_STATUS_INDEX["running"]] -= 1  # Remove the task from active execution
                values[FEATURE_PROCESS_STATUS_INDEX["computed"]] += 1  # Count one successfully computed and persisted result
                values[FEATURE_PROCESS_STATUS_INDEX["completed"]] += 1  # Count successful work as completed exactly once
            elif event == "failed":  # Finish one running task without successful completion
                values[FEATURE_PROCESS_STATUS_INDEX["running"]] -= 1  # Remove the failed task from active execution
                values[FEATURE_PROCESS_STATUS_INDEX["failed"]] += 1  # Count failure without increasing completed
            elif event == "skipped":  # Remove one pending task by runtime Telegram control
                values[FEATURE_PROCESS_STATUS_INDEX["pending"]] -= 1  # Remove skipped task from pending execution
                values[FEATURE_PROCESS_STATUS_INDEX["skipped"]] += 1  # Count skip without claiming success
            elif event == "skipped_running":  # Remove one just-started task before cache, fit, or persistence
                values[FEATURE_PROCESS_STATUS_INDEX["running"]] -= 1  # Remove skipped task from active worker ownership
                values[FEATURE_PROCESS_STATUS_INDEX["skipped"]] += 1  # Count skip without claiming success
            total = int(values[FEATURE_PROCESS_STATUS_INDEX["total"]])  # Read fixed plan total for invariant validation
            accounted = sum(int(values[FEATURE_PROCESS_STATUS_INDEX[name]]) for name in ("pending", "running", "completed", "failed", "skipped"))  # Count every terminal and nonterminal task state
            if accounted != total:  # Require every generated task to occupy exactly one lifecycle state
                raise RuntimeError(f"Feature-process status invariant failed: accounted={accounted}, total={total}")  # Surface lost or duplicated state immediately
            if int(values[FEATURE_PROCESS_STATUS_INDEX["completed"]]) != int(values[FEATURE_PROCESS_STATUS_INDEX["cached"]]) + int(values[FEATURE_PROCESS_STATUS_INDEX["computed"]]):  # Require completed to mean cached plus computed
                raise RuntimeError("Feature-process completed counter diverged from cached plus computed")  # Reject incorrect success accounting
        status_state["running_global_ids"][task["feature_set"]].value = int(task["global_id"]) if event == "started" else 0  # Publish or clear exact active identity atomically with lifecycle counters
    return read_feature_process_status(status_state)  # Return current authoritative snapshot after releasing transition lock


def reconcile_feature_process_status_after_failure(
    status_state,
    failing_feature,
    *,
    FEATURE_PROCESS_STATUS_INDEX,
    read_feature_process_status,
):
    """
    Reconcile running counters after a worker failure and sibling termination.

    :param status_state: Shared status mapping created by create_feature_process_status.
    :param failing_feature: Feature set whose worker failed, when known.
    :return: Reconciled status snapshot.
    """

    with status_state["lock"]:  # Reconcile only after coordinator joined every worker
        for feature_name, feature_values in status_state["features"].items():  # Resolve any task interrupted before its terminal transition
            interrupted = int(feature_values[FEATURE_PROCESS_STATUS_INDEX["running"]])  # Count unfinished active tasks for this feature
            status_state["running_global_ids"][feature_name].value = 0  # Clear every reconciled active identity after all workers exit
            if interrupted == 0:  # Skip features already terminally accounted
                continue  # Move to the next feature set
            feature_values[FEATURE_PROCESS_STATUS_INDEX["running"]] = 0  # Clear terminated active work
            destination = "failed" if feature_name == failing_feature else "pending"  # Count failing work as failed and sibling interruption as resumable pending
            feature_values[FEATURE_PROCESS_STATUS_INDEX[destination]] += interrupted  # Preserve every interrupted task without claiming completion
        global_values = status_state["global"]  # Rebuild global mutable counters from reconciled feature scopes
        for field_name in ("cached", "pending", "running", "computed", "failed", "skipped", "completed"):  # Aggregate every nonconstant runtime field
            global_values[FEATURE_PROCESS_STATUS_INDEX[field_name]] = sum(int(values[FEATURE_PROCESS_STATUS_INDEX[field_name]]) for values in status_state["features"].values())  # Restore exact global status from feature-local truth
    return read_feature_process_status(status_state)  # Return reconciled terminal failure status


def build_feature_worker_process_name(
    runtime_process_name,
    feature_set,
    worker_index,
    *,
    sanitize_process_title_fragment,
):
    """
    Build one stable idle feature-worker process title.

    :param runtime_process_name: Top-level runtime process title selected by CLI or config.
    :param feature_set: Worker-owned feature-set identity.
    :param worker_index: Worker slot number for the owned feature set.
    :return: Stable worker process title or None when no runtime title was configured.
    """

    base_name = str(runtime_process_name or "").strip()  # Reuse the exact parent-selected base runtime identity.
    if not base_name:  # Skip worker suffix generation when the runtime title is unavailable.
        return None  # Leave the process title unchanged.
    suffix_parts = [sanitize_process_title_fragment(feature_set), f"W{int(worker_index)}"]  # Keep only the stable worker identity between combinations.
    suffix = "-".join(part for part in suffix_parts if part)  # Drop missing fragments without adding empty separators.
    return f"{base_name}-{suffix}" if suffix else base_name  # Preserve the base name when suffix fragments are unavailable.


def build_feature_task_process_name(runtime_process_name, task, *, sanitize_process_title_fragment):
    """
    Build one active-combination process title for htop.

    :param runtime_process_name: Top-level runtime process title selected by CLI or config.
    :param task: Small active combination descriptor.
    :return: Active-combination process title or the base title when task metadata is unavailable.
    """

    base_name = str(runtime_process_name or "").strip()  # Reuse the exact parent-selected base runtime identity.
    if not base_name or not isinstance(task, dict):  # Reject missing task metadata or absent base runtime names.
        return base_name or None  # Fall back to the unchanged base title when available.
    augmentation_ratio = task.get("augmentation_ratio")  # Resolve original or augmented testing mode for this active combination.
    ratio_label = "Orig" if augmentation_ratio is None else f"Aug{int(round(float(augmentation_ratio) * 100))}"  # Keep the testing mode compact and sortable in htop.
    hyperparameter_label = "Opt" if task.get("hyperparameters_enabled") else "Def"  # Distinguish optimized and default training modes.
    suffix_parts = [
        f"G{int(task['global_id'])}" if task.get("global_id") is not None else "",
        sanitize_process_title_fragment(task.get("feature_set")),
        sanitize_process_title_fragment(task.get("classifier_name")),
        hyperparameter_label,
        ratio_label,
        f"Run{int(task['experiment_run'])}" if task.get("experiment_run") is not None else "",
    ]  # Keep only scalar combination identity fragments already present in worker metadata.
    suffix = "-".join(part for part in suffix_parts if part)  # Drop missing fragments without adding empty separators.
    return f"{base_name}-{suffix}" if suffix else base_name  # Preserve the base name when no suffix fragments survive sanitation.
