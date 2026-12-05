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
        # Copy global counters into process-local metadata
        global_status = {
            name: int(status_state["global"][index]) for name, index in FEATURE_PROCESS_STATUS_INDEX.items()
        }
        # Copy every feature-local counter under the same lock
        feature_status = {
            feature_name: {name: int(values[index]) for name, index in FEATURE_PROCESS_STATUS_INDEX.items()}
            for feature_name, values in status_state["features"].items()
        }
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
        # Resolve both scopes affected by this task
        counter_groups = (status_state["global"], status_state["features"][task["feature_set"]])
        # Reject unknown lifecycle events before mutating either scope
        if event not in {"started", "cached", "computed", "failed", "skipped", "skipped_running"}:
            raise ValueError(f"Unsupported feature-process status event: {event}")  # Prevent partial counter mutation
        # Resolve source state consumed by this transition
        required_field = "pending" if event in {"started", "skipped"} else "running"
        # Validate both scopes before changing either
        if any(values[FEATURE_PROCESS_STATUS_INDEX[required_field]] <= 0 for values in counter_groups):
            # Surface duplicate or impossible transition atomically
            raise RuntimeError(
                f"Cannot apply {event} to feature-process task outside {required_field}: {task.get('global_id')}"
            )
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
                # Count one successfully computed and persisted result
                values[FEATURE_PROCESS_STATUS_INDEX["computed"]] += 1
                # Count successful work as completed exactly once
                values[FEATURE_PROCESS_STATUS_INDEX["completed"]] += 1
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
            # Count every terminal and nonterminal task state
            accounted = sum(
                int(values[FEATURE_PROCESS_STATUS_INDEX[name]])
                for name in ("pending", "running", "completed", "failed", "skipped")
            )
            if accounted != total:  # Require every generated task to occupy exactly one lifecycle state
                # Surface lost or duplicated state immediately
                raise RuntimeError(f"Feature-process status invariant failed: accounted={accounted}, total={total}")
            # Require completed to mean cached plus computed
            if int(values[FEATURE_PROCESS_STATUS_INDEX["completed"]]) != int(
                values[FEATURE_PROCESS_STATUS_INDEX["cached"]]
            ) + int(values[FEATURE_PROCESS_STATUS_INDEX["computed"]]):
                # Reject incorrect success accounting
                raise RuntimeError("Feature-process completed counter diverged from cached plus computed")
        # Publish or clear exact active identity atomically with lifecycle counters
        status_state["running_global_ids"][task["feature_set"]].value = (
            int(task["global_id"]) if event == "started" else 0
        )
    # Return current authoritative snapshot after releasing transition lock
    return read_feature_process_status(status_state)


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
        # Resolve any task interrupted before its terminal transition
        for feature_name, feature_values in status_state["features"].items():
            # Count unfinished active tasks for this feature
            interrupted = int(feature_values[FEATURE_PROCESS_STATUS_INDEX["running"]])
            # Clear every reconciled active identity after all workers exit
            status_state["running_global_ids"][feature_name].value = 0
            if interrupted == 0:  # Skip features already terminally accounted
                continue  # Move to the next feature set
            feature_values[FEATURE_PROCESS_STATUS_INDEX["running"]] = 0  # Clear terminated active work
            # Count failing work as failed and sibling interruption as resumable pending
            destination = "failed" if feature_name == failing_feature else "pending"
            # Preserve every interrupted task without claiming completion
            feature_values[FEATURE_PROCESS_STATUS_INDEX[destination]] += interrupted
        global_values = status_state["global"]  # Rebuild global mutable counters from reconciled feature scopes
        # Aggregate every nonconstant runtime field
        for field_name in ("cached", "pending", "running", "computed", "failed", "skipped", "completed"):
            # Restore exact global status from feature-local truth
            global_values[FEATURE_PROCESS_STATUS_INDEX[field_name]] = sum(
                int(values[FEATURE_PROCESS_STATUS_INDEX[field_name]]) for values in status_state["features"].values()
            )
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
    # Keep only the stable worker identity between combinations.
    suffix_parts = [sanitize_process_title_fragment(feature_set), f"W{int(worker_index)}"]
    suffix = "-".join(part for part in suffix_parts if part)  # Drop missing fragments without adding empty separators.
    # Preserve the base name when suffix fragments are unavailable.
    return f"{base_name}-{suffix}" if suffix else base_name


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
    # Resolve original or augmented testing mode for this active combination.
    augmentation_ratio = task.get("augmentation_ratio")
    # Keep the testing mode compact and sortable in htop.
    ratio_label = "Orig" if augmentation_ratio is None else f"Aug{int(round(float(augmentation_ratio) * 100))}"
    # Distinguish optimized and default training modes.
    hyperparameter_label = "Opt" if task.get("hyperparameters_enabled") else "Def"
    suffix_parts = [
        f"G{int(task['global_id'])}" if task.get("global_id") is not None else "",
        sanitize_process_title_fragment(task.get("feature_set")),
        sanitize_process_title_fragment(task.get("classifier_name")),
        hyperparameter_label,
        ratio_label,
        f"Run{int(task['experiment_run'])}" if task.get("experiment_run") is not None else "",
    ]  # Keep only scalar combination identity fragments already present in worker metadata.
    suffix = "-".join(part for part in suffix_parts if part)  # Drop missing fragments without adding empty separators.
    # Preserve the base name when no suffix fragments survive sanitation.
    return f"{base_name}-{suffix}" if suffix else base_name


def create_feature_process_status(process_context, tasks, pending_by_feature):
    """
    Create process-safe status counters from one authoritative task plan.

    :param process_context: Multiprocessing context used to create workers.
    :param tasks: Complete ordered task descriptors from the evaluation plan.
    :param pending_by_feature: Cache-filtered task queues by feature set.
    :return: Shared status mapping with one lock and compact counter arrays.
    """

    feature_names = list(pending_by_feature)  # Preserve active feature-set order from cache partitioning
    # Derive current global pending count from actual queues
    total_pending = sum(len(queue_tasks) for queue_tasks in pending_by_feature.values())
    # Initialize authoritative global totals after cache classification
    global_values = [len(tasks), len(tasks) - total_pending, total_pending, 0, 0, 0, 0, len(tasks) - total_pending]
    feature_values = {}  # Accumulate one compact shared counter array per active feature set
    running_global_ids = {}  # Track exact active task identities outside queue-feeder timing
    for feature_name in feature_names:  # Build counters from this feature's actual plan and pending queue
        # Derive complete feature-local plan size
        feature_total = sum(task["feature_set"] == feature_name for task in tasks)
        feature_pending = len(pending_by_feature[feature_name])  # Derive current feature-local pending queue size
        # Store synchronized feature-local counters without per-array locks
        feature_values[feature_name] = process_context.Array(
            "q",
            [
                feature_total,
                feature_total - feature_pending,
                feature_pending,
                0,
                0,
                0,
                0,
                feature_total - feature_pending,
            ],
            lock=False,
        )
        # Store one shared active Global ID under the common status lock
        running_global_ids[feature_name] = process_context.Value("q", 0, lock=False)
    # Return one-lock state suitable for spawn
    return {
        "lock": process_context.RLock(),
        "global": process_context.Array("q", global_values, lock=False),
        "features": feature_values,
        "running_global_ids": running_global_ids,
    }


def format_feature_process_progress(task, status_state, pid, *, os, read_feature_process_status):
    """
    Format one persistent feature-set combination progress prefix.

    :param task: Small feature-process task descriptor.
    :param status_state: Shared process-safe global and feature-local counters.
    :param pid: Optional process identity using the current PID when omitted.
    :return: Durable feature-local, global, completed, and PID progress prefix.
    """

    process_id = os.getpid() if pid is None else int(pid)  # Resolve process identity shown in detached logs
    # Read global and feature-local counters under one shared lock
    status_snapshot = read_feature_process_status(status_state)
    global_status = status_snapshot["global"]  # Resolve current global execution status
    feature_status = status_snapshot["features"][task["feature_set"]]  # Resolve current feature-local execution status
    feature_label = task["worker_key"].upper()  # Use concise Full, GA, PCA, or RFE identity
    # Distinguish pending queue order from pre-start cache recovery
    queue_position = (
        f"{task['pending_queue_position']}/{task['pending_queue_total']}"
        if task.get("pending_queue_position") is not None
        else "cached"
    )
    # Resolve original canonical denominator for stable identity display.
    canonical_total = int(task.get("canonical_total", global_status["total"]))
    # Return complete dynamic status without fixed denominators
    return (
        f"[{feature_label} {feature_status['completed']}/{feature_status['total']} | Feature Cached"
        f" {feature_status['cached']} | Feature Pending {feature_status['pending']} | Feature Running"
        f" {feature_status['running']} | Feature Computed {feature_status['computed']} | Feature Failed"
        f" {feature_status['failed']} | Feature Skipped {feature_status['skipped']} | Local ID"
        f" {task['feature_local_position']}/{task['feature_local_total']} | Queue {queue_position} | Global ID"
        f" {task['global_id']}/{canonical_total} | Completed {global_status['completed']}/{global_status['total']} |"
        f" Cached {global_status['cached']} | Pending {global_status['pending']} | Running {global_status['running']} |"
        f" Computed {global_status['computed']} | Failed {global_status['failed']} | Skipped {global_status['skipped']}"
        f" | PID {process_id}]"
    )
