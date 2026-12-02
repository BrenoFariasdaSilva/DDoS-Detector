"""Runtime estimation and cache-aware planning without changing scheduling ownership.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""

from typing import Optional

def resolve_runtime_elapsed_seconds(value, *, math):
    """
    Resolve one cache elapsed-time value for runtime ordering.

    :param value: Raw elapsed_time_s value from a cache row.
    :return: Positive finite elapsed seconds, or None when unavailable.
    """

    try:  # Parse only scalar numeric elapsed-time values.
        elapsed_seconds = float(value)  # Normalize CSV and native numeric values.
    except (TypeError, ValueError):  # Reject missing, textual, and malformed values.
        return None  # Treat invalid elapsed time as unavailable.
    if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:  # Reject NaN, infinities, zero, and negatives.
        return None  # Treat nonpositive or nonfinite elapsed time as unavailable.
    return elapsed_seconds  # Return valid elapsed seconds for ordering.


def summarize_runtime_elapsed_seconds(values):
    """
    Summarize repeated elapsed-time values deterministically.

    :param values: Positive finite elapsed-time values for one runtime identity.
    :return: Median elapsed seconds, or None when no values exist.
    """

    if not values:  # Require at least one valid historical duration.
        return None  # Return no estimate when no valid runtime data exists.
    ordered_values = sorted(values)  # Use deterministic ordering before median selection.
    middle_index = len(ordered_values) // 2  # Locate the median position.
    if len(ordered_values) % 2:  # Odd counts have one middle value.
        return ordered_values[middle_index]  # Return the exact middle value.
    return (ordered_values[middle_index - 1] + ordered_values[middle_index]) / 2.0  # Average the two middle values for even counts.


def sort_pending_feature_process_tasks_by_elapsed_time(
    pending_by_feature,
    cache_dict,
    process_payload,
    *,
    build_pending_runtime_estimate_index,
    calculate_execution_time,
    resolve_boolean_value,
    resolve_pending_runtime_estimate,
):
    """
    Sort pending process queues by historical elapsed time within comparable groups.

    :param pending_by_feature: Pending tasks keyed by feature set.
    :param cache_dict: Validated production resume cache.
    :param process_payload: Small shared process payload.
    :return: None.
    """

    config = process_payload.get("config", {})  # Read runtime configuration from the existing process payload.
    if not resolve_boolean_value(config.get("stacking", {}).get("sort_pending_by_elapsed_time", False), False):  # Preserve default pending order when disabled.
        return  # Leave queues and logs unchanged.

    estimates = build_pending_runtime_estimate_index(cache_dict, process_payload)
    _, _, classifier_average_estimates, classifier_elapsed_values = estimates
    canonical_classifier_order = {
        classifier_name: order
        for order, classifier_name in enumerate(dict.fromkeys(
            task["classifier_name"] for tasks in pending_by_feature.values() for task in tasks
        ))
    }
    estimated_by_task_id = {}  # Store selected estimate per task object without mutating identity fields.
    specific_estimated_count = 0  # Count pending tasks with an exact or same-group estimate.
    classifier_average_estimated_count = 0  # Count pending tasks using classifier-level average fallback.
    missing_count = 0  # Count pending tasks without comparable history.
    grouping_label = "feature_set, execution_mode, data_source, experiment_mode, augmentation_ratio, hyperparameter_mode"  # Describe the preserved sort boundaries.

    for feature_set_name, queue_tasks in pending_by_feature.items():  # Sort each feature-owned queue independently.
        grouped_tasks = {}  # Preserve comparable groups within this feature queue.
        group_order = []  # Preserve first-seen group order before per-group sorting.
        for task in queue_tasks:  # Visit tasks in current deterministic pending order.
            estimate, estimate_source = resolve_pending_runtime_estimate(task, process_payload, estimates)
            estimated_by_task_id[id(task)] = estimate  # Store estimate without altering task identity.
            task["pending_runtime_sort_enabled"] = True  # Mark tasks whose visible pending plan should follow runtime order.
            task["pending_elapsed_time_estimate_s"] = estimate  # Store display-only runtime estimate for plan logging.
            task["pending_elapsed_time_estimate_source"] = estimate_source
            if estimate is None:  # Count unavailable estimates separately.
                missing_count += 1  # Increment missing-estimate count.
            elif estimate_source == "classifier_average":  # Count classifier-average fallback estimates separately.
                classifier_average_estimated_count += 1  # Increment classifier-average estimate count.
            else:  # Count exact or same-group estimates separately.
                specific_estimated_count += 1  # Increment specific estimate count.
            group_key = (task["feature_set"], task["execution_mode"], task["data_source_label"], task["experiment_mode"], task["augmentation_ratio"], task["hyperparameters_enabled"])  # Preserve comparable experiment group boundaries.
            if group_key not in grouped_tasks:  # Record first appearance of this group.
                grouped_tasks[group_key] = []  # Initialize group task list.
                group_order.append(group_key)  # Preserve original group order.
            grouped_tasks[group_key].append(task)  # Add task to its comparable group.
        reordered_tasks = []  # Build the new feature-local queue.
        for group_key in group_order:  # Emit groups in original order.
            group_tasks = grouped_tasks[group_key]  # Resolve tasks for this comparable group.
            sorted_group_tasks = sorted(group_tasks, key=lambda task: (1, 0.0) if estimated_by_task_id[id(task)] is None else (0, float(estimated_by_task_id[id(task)])))  # Stable-sort estimated tasks first by duration.
            reordered_tasks.extend(sorted_group_tasks)  # Append sorted tasks for this comparable group.
        pending_by_feature[feature_set_name] = reordered_tasks  # Replace only this feature-owned pending queue.

    print(f"[PENDING SORT] Runtime-based pending sorting enabled | Specific Estimates={specific_estimated_count} | Classifier Average Estimates={classifier_average_estimated_count} | Without Estimate={missing_count} | Grouping={grouping_label}")  # Log concise runtime-sort summary.
    sorted_classifier_averages = sorted(classifier_average_estimates.items(), key=lambda item: (item[1], canonical_classifier_order.get(item[0], len(canonical_classifier_order)), item[0]))  # Sort classifier averages from fastest to slowest with deterministic ties.
    if sorted_classifier_averages:  # Print one classifier-average summary immediately after the main pending-sort summary.
        classifier_average_parts = [f"{classifier_name}={calculate_execution_time(0, average_seconds)} ({average_seconds:.0f}s, Samples={len(classifier_elapsed_values[classifier_name])})" for classifier_name, average_seconds in sorted_classifier_averages]  # Format every classifier average through the existing duration formatter.
        classifier_average_line = f"[PENDING SORT] Classifier average runtimes from cache, fastest to slowest: {' -> '.join(classifier_average_parts)}"  # Build the concise classifier-average summary.
        if len(classifier_average_line) <= 1000:  # Keep one-line output when it remains readable.
            print(classifier_average_line)  # Emit the complete ordered average summary.
        else:  # Split long summaries into consecutive ordered classifier lines.
            print("[PENDING SORT] Classifier average runtimes from cache, fastest to slowest:")  # Emit the ordered average heading.
            for classifier_name, average_seconds in sorted_classifier_averages:  # Emit one average per classifier in sorted order.
                print(f"[PENDING SORT] {classifier_name}={calculate_execution_time(0, average_seconds)} ({average_seconds:.0f}s, Samples={len(classifier_elapsed_values[classifier_name])})")  # Emit one formatted classifier average.
    else:  # Report absence of valid classifier-average data once.
        print("[PENDING SORT] No valid classifier runtime averages available from cache.")  # Emit factual no-average summary.


def build_cached_rerun_evaluation_plan(
    evaluation_plan,
    source_cache,
    tasks,
    attack_types_combined,
    require_all,
    ordering_cache,
    destination_cache,
    *,
    build_cached_rerun_identity_from_row,
    find_cached_rerun_result,
    resolve_cached_rerun_f1_score,
):
    """
    Build a rerun plan from cached entries ordered by descending cached F1.

    :param evaluation_plan: Current generated runtime combinations.
    :param source_cache: Read-only source cache loaded through production recovery.
    :param tasks: Current generated task descriptors.
    :param attack_types_combined: Combined attack scope, or None.
    :param require_all: Whether every generated combination must exist in the source cache.
    :param ordering_cache: Optional complete prior-run cache used only for F1 scheduling.
    :param destination_cache: Optional destination-run cache used only for completed-identity suppression.
    :return: Tuple of rerun evaluation plan and skip-summary metadata.
    """

    ordering_source_cache = source_cache if ordering_cache is None else ordering_cache  # Select F1 ordering source.
    source_order = {  # Preserve ordering-cache row order for equal F1 scores.
        build_cached_rerun_identity_from_row(result_entry): index  # Map existing rerun identity to row order.
        for index, result_entry in enumerate(ordering_source_cache.values())  # Traverse loaded cache rows in order.
    }  # Finish stable ordering map.
    task_by_combination = {  # Map generated combinations to their task descriptors.
        combination: task  # Store task by its exact runtime combination.
        for combination, task in zip(evaluation_plan, tasks)  # Traverse generated plan and task descriptors.
    }  # Finish generated combination map.
    rerun_records = []  # Accumulate generated combinations that exist in the source cache.
    for combination in evaluation_plan:  # Inspect combinations in generated deterministic order.
        task = task_by_combination[combination]  # Resolve the matching generated task descriptor.
        cached_result = find_cached_rerun_result(task, source_cache)  # Resolve cached source by persisted rerun identity without shape gating.
        if cached_result is None:  # Skip generated combinations absent from the source cache.
            continue  # Move to the next generated combination.
        cached_identity = build_cached_rerun_identity_from_row(cached_result)  # Resolve canonical source identity before destination coverage comparison.
        if any(build_cached_rerun_identity_from_row(result_entry) == cached_identity for result_entry in (destination_cache or {}).values()):  # Omit only destination rows already complete by persisted rerun identity.
            continue  # Move to the next generated combination.
        ordering_result: Optional[dict] = cached_result  # Default F1 metadata to the canonical source row.
        if ordering_cache is not None:  # Prefer complete prior-run F1 metadata when available.
            ordering_result = find_cached_rerun_result(task, ordering_cache)  # Resolve prior row by persisted rerun identity.
        if ordering_result is None:  # Require prior-run ordering to cover every canonical experiment when requested.
            if require_all:  # Stop later generations from using a partial previous run.
                raise ValueError(  # Surface incomplete previous-run ordering data.
                    f"Cached rerun ordering source is missing required experiment: {combination}"  # Describe missing row.
                )  # Abort before advancing to the requested destination run.
            ordering_result = cached_result  # Fall back to canonical source F1 when full coverage is not required.
        cache_identity = build_cached_rerun_identity_from_row(ordering_result)  # Build persisted rerun identity.
        cached_f1 = resolve_cached_rerun_f1_score(ordering_result)  # Resolve sortable F1 metadata.
        stable_order = source_order.get(cache_identity, len(source_order))  # Preserve deterministic tie order.
        rerun_records.append(  # Store combination, cached F1, and source row order.
            (combination, cached_f1, stable_order)  # Add sortable rerun record.
        )  # Finish rerun record append.
    rerun_records = sorted(rerun_records, key=lambda record: (-record[1], record[2]))  # Stable-sort by cached F1 descending with source row order ties.
    rerun_plan = [record[0] for record in rerun_records]  # Extract ordered combinations for execution.
    global_ids = {combination: index for index, combination in enumerate(rerun_plan, start=1)}  # Assign rerun global IDs in actual execution order.
    skip_summary = {"canonical_total": len(rerun_plan), "skipped": 0, "eligible": len(rerun_plan), "global_ids": global_ids, "rule_match_counts": [], "skipped_combinations": [], "source": "Cached rerun", "rules": ()}  # Build cache-driven plan metadata for existing logging.
    return rerun_plan, skip_summary  # Return ordered rerun work and logging metadata.


def resolve_fully_cached_ratios(tasks, cache_dict, attack_types_combined, *, feature_process_cache_result):
    """Use the normal cache policy before skipping synthetic source validation."""

    ratio_tasks = {}
    for task in tasks:
        ratio = task.get("augmentation_ratio")
        if ratio is not None:
            ratio_tasks.setdefault(ratio, []).append(task)
    return {
        ratio
        for ratio, planned_tasks in ratio_tasks.items()
        if planned_tasks
        and all(
            feature_process_cache_result(task, cache_dict, attack_types_combined) is not None
            for task in planned_tasks
        )
    }


def partition_evaluation_plan_by_cache(
    tasks,
    cache_dict,
    feature_mode_names,
    attack_types_combined,
    *,
    feature_process_cache_result,
):
    """
    Partition planned evaluation tasks with the existing cache match rules.

    :param tasks: Complete ordered task descriptor list.
    :param cache_dict: Validated production resume cache.
    :param feature_mode_names: Ordered feature-set names in the active plan.
    :param attack_types_combined: Combined attack scope, or None.
    :return: Tuple of cached result mapping and pending tasks partitioned by feature set.
    """

    cached_results = {}  # Store recoverable cache rows by global combination ID.
    pending_by_feature = {name: [] for name in feature_mode_names}  # Preserve one pending queue per active feature set.
    for task in tasks:  # Preserve authoritative global ordering during cache partitioning.
        cached_result = feature_process_cache_result(task, cache_dict, attack_types_combined)  # Reuse the production cache identity and shape validation.
        if cached_result is not None:  # Record only rows recoverable under existing rules.
            cached_results[task["global_id"]] = cached_result  # Preserve original global ID for logging and progress semantics.
        else:
            pending_by_feature[task["feature_set"]].append(task)  # Preserve feature-local pending execution order.
    return cached_results, pending_by_feature  # Return the cache-aware task split.
