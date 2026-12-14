"""Runtime estimation and cache-aware planning without changing scheduling ownership.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""

from typing import Any

from typing import List, Optional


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
    # Average the two middle values for even counts.
    return (ordered_values[middle_index - 1] + ordered_values[middle_index]) / 2.0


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
    # Preserve default pending order when disabled.
    if not resolve_boolean_value(config.get("stacking", {}).get("sort_pending_by_elapsed_time", False), False):
        return  # Leave queues and logs unchanged.

    estimates = build_pending_runtime_estimate_index(cache_dict, process_payload)
    _, _, classifier_average_estimates, classifier_elapsed_values = estimates
    canonical_classifier_order = {
        classifier_name: order
        for order, classifier_name in enumerate(
            dict.fromkeys(task["classifier_name"] for tasks in pending_by_feature.values() for task in tasks)
        )
    }
    estimated_by_task_id = {}  # Store selected estimate per task object without mutating identity fields.
    specific_estimated_count = 0  # Count pending tasks with an exact or same-group estimate.
    classifier_average_estimated_count = 0  # Count pending tasks using classifier-level average fallback.
    missing_count = 0  # Count pending tasks without comparable history.
    # Describe the preserved sort boundaries.
    grouping_label = (
        "feature_set, execution_mode, data_source, experiment_mode, augmentation_ratio, hyperparameter_mode"
    )

    for feature_set_name, queue_tasks in pending_by_feature.items():  # Sort each feature-owned queue independently.
        grouped_tasks: dict[Any, Any] = {}  # Preserve comparable groups within this feature queue.
        group_order = []  # Preserve first-seen group order before per-group sorting.
        for task in queue_tasks:  # Visit tasks in current deterministic pending order.
            estimate, estimate_source = resolve_pending_runtime_estimate(task, process_payload, estimates)
            estimated_by_task_id[id(task)] = estimate  # Store estimate without altering task identity.
            # Mark tasks whose visible pending plan should follow runtime order.
            task["pending_runtime_sort_enabled"] = True
            task["pending_elapsed_time_estimate_s"] = estimate  # Store display-only runtime estimate for plan logging.
            task["pending_elapsed_time_estimate_source"] = estimate_source
            if estimate is None:  # Count unavailable estimates separately.
                missing_count += 1  # Increment missing-estimate count.
            elif estimate_source == "classifier_average":  # Count classifier-average fallback estimates separately.
                classifier_average_estimated_count += 1  # Increment classifier-average estimate count.
            else:  # Count exact or same-group estimates separately.
                specific_estimated_count += 1  # Increment specific estimate count.
            # Preserve comparable experiment group boundaries.
            group_key = (
                task["feature_set"],
                task["execution_mode"],
                task["data_source_label"],
                task["experiment_mode"],
                task["augmentation_ratio"],
                task["hyperparameters_enabled"],
            )
            if group_key not in grouped_tasks:  # Record first appearance of this group.
                grouped_tasks[group_key] = []  # Initialize group task list.
                group_order.append(group_key)  # Preserve original group order.
            grouped_tasks[group_key].append(task)  # Add task to its comparable group.
        reordered_tasks = []  # Build the new feature-local queue.
        for group_key in group_order:  # Emit groups in original order.
            group_tasks = grouped_tasks[group_key]  # Resolve tasks for this comparable group.
            # Stable-sort estimated tasks first by duration.
            sorted_group_tasks = sorted(
                group_tasks,
                key=lambda task: (
                    (1, 0.0) if estimated_by_task_id[id(task)] is None else (0, float(estimated_by_task_id[id(task)]))
                ),
            )
            reordered_tasks.extend(sorted_group_tasks)  # Append sorted tasks for this comparable group.
        pending_by_feature[feature_set_name] = reordered_tasks  # Replace only this feature-owned pending queue.

    # Log concise runtime-sort summary.
    print(
        f"[PENDING SORT] Runtime-based pending sorting enabled | Specific Estimates={specific_estimated_count} |"
        f" Classifier Average Estimates={classifier_average_estimated_count} | Without Estimate={missing_count} |"
        f" Grouping={grouping_label}"
    )
    # Sort classifier averages from fastest to slowest with deterministic ties.
    sorted_classifier_averages = sorted(
        classifier_average_estimates.items(),
        key=lambda item: (item[1], canonical_classifier_order.get(item[0], len(canonical_classifier_order)), item[0]),
    )
    # Print one classifier-average summary immediately after the main pending-sort summary.
    if sorted_classifier_averages:
        # Format every classifier average through the existing duration formatter.
        classifier_average_parts = [
            f"{classifier_name}={calculate_execution_time(0, average_seconds)} ({average_seconds:.0f}s,"
            f" Samples={len(classifier_elapsed_values[classifier_name])})"
            for classifier_name, average_seconds in sorted_classifier_averages
        ]
        # Build the concise classifier-average summary.
        classifier_average_line = (
            "[PENDING SORT] Classifier average runtimes from cache, fastest to slowest:"
            f" {' -> '.join(classifier_average_parts)}"
        )
        if len(classifier_average_line) <= 1000:  # Keep one-line output when it remains readable.
            print(classifier_average_line)  # Emit the complete ordered average summary.
        else:  # Split long summaries into consecutive ordered classifier lines.
            # Emit the ordered average heading.
            print("[PENDING SORT] Classifier average runtimes from cache, fastest to slowest:")
            # Emit one average per classifier in sorted order.
            for classifier_name, average_seconds in sorted_classifier_averages:
                # Emit one formatted classifier average.
                print(
                    f"[PENDING SORT] {classifier_name}={calculate_execution_time(0, average_seconds)}"
                    f" ({average_seconds:.0f}s, Samples={len(classifier_elapsed_values[classifier_name])})"
                )
    else:  # Report absence of valid classifier-average data once.
        # Emit factual no-average summary.
        print("[PENDING SORT] No valid classifier runtime averages available from cache.")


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
        # Resolve cached source by persisted rerun identity without shape gating.
        cached_result = find_cached_rerun_result(task, source_cache)
        if cached_result is None:  # Skip generated combinations absent from the source cache.
            continue  # Move to the next generated combination.
        # Resolve canonical source identity before destination coverage comparison.
        cached_identity = build_cached_rerun_identity_from_row(cached_result)
        # Omit only destination rows already complete by persisted rerun identity.
        if any(
            build_cached_rerun_identity_from_row(result_entry) == cached_identity
            for result_entry in (destination_cache or {}).values()
        ):
            continue  # Move to the next generated combination.
        ordering_result: Optional[dict] = cached_result  # Default F1 metadata to the canonical source row.
        if ordering_cache is not None:  # Prefer complete prior-run F1 metadata when available.
            # Resolve prior row by persisted rerun identity.
            ordering_result = find_cached_rerun_result(task, ordering_cache)
        if ordering_result is None:  # Require prior-run ordering to cover every canonical experiment when requested.
            if require_all:  # Stop later generations from using a partial previous run.
                raise ValueError(  # Surface incomplete previous-run ordering data.
                    # Describe missing row.
                    f"Cached rerun ordering source is missing required experiment: {combination}"
                )  # Abort before advancing to the requested destination run.
            ordering_result = cached_result  # Fall back to canonical source F1 when full coverage is not required.
        cache_identity = build_cached_rerun_identity_from_row(ordering_result)  # Build persisted rerun identity.
        cached_f1 = resolve_cached_rerun_f1_score(ordering_result)  # Resolve sortable F1 metadata.
        stable_order = source_order.get(cache_identity, len(source_order))  # Preserve deterministic tie order.
        rerun_records.append(  # Store combination, cached F1, and source row order.
            (combination, cached_f1, stable_order)  # Add sortable rerun record.
        )  # Finish rerun record append.
    # Stable-sort by cached F1 descending with source row order ties.
    rerun_records = sorted(rerun_records, key=lambda record: (-record[1], record[2]))
    rerun_plan = [record[0] for record in rerun_records]  # Extract ordered combinations for execution.
    # Assign rerun global IDs in actual execution order.
    global_ids = {combination: index for index, combination in enumerate(rerun_plan, start=1)}
    # Build cache-driven plan metadata for existing logging.
    skip_summary = {
        "canonical_total": len(rerun_plan),
        "skipped": 0,
        "eligible": len(rerun_plan),
        "global_ids": global_ids,
        "rule_match_counts": [],
        "skipped_combinations": [],
        "source": "Cached rerun",
        "rules": (),
    }
    return rerun_plan, skip_summary  # Return ordered rerun work and logging metadata.


def resolve_fully_cached_ratios(tasks, cache_dict, attack_types_combined, *, feature_process_cache_result):
    """Use the normal cache policy before skipping synthetic source validation."""

    ratio_tasks: dict[Any, Any] = {}
    for task in tasks:
        ratio = task.get("augmentation_ratio")
        if ratio is not None:
            ratio_tasks.setdefault(ratio, []).append(task)
    return {
        ratio
        for ratio, planned_tasks in ratio_tasks.items()
        if planned_tasks
        and all(
            feature_process_cache_result(task, cache_dict, attack_types_combined) is not None for task in planned_tasks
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
    pending_by_feature: dict[Any, Any] = {
        name: [] for name in feature_mode_names
    }  # Preserve one pending queue per active feature set.
    for task in tasks:  # Preserve authoritative global ordering during cache partitioning.
        # Reuse the production cache identity and shape validation.
        cached_result = feature_process_cache_result(task, cache_dict, attack_types_combined)
        if cached_result is not None:  # Record only rows recoverable under existing rules.
            # Preserve original global ID for logging and progress semantics.
            cached_results[task["global_id"]] = cached_result
        else:
            pending_by_feature[task["feature_set"]].append(task)  # Preserve feature-local pending execution order.
    return cached_results, pending_by_feature  # Return the cache-aware task split.


def add_explicit_metadata(metadata, modes, features, config, sanitize):
    """Resolve the explicit subset in requested order for both recovery and evaluation."""
    if "Explicit Features" not in modes:
        return
    lookup = {sanitize(name): name for name in features}
    requested = config["stacking"]["feature_sets_config"]["explicit_features"]
    names = list(dict.fromkeys(lookup[sanitize(name)] for name in requested if sanitize(name) in lookup))
    metadata["Explicit Features"] = {"feature_names": names, "feature_count": len(names)}


def build_feature_process_plan(
    evaluation_plan,
    feature_metadata,
    original_sample_count,
    file,
    execution_mode_str,
    experiment_run,
    plan_global_ids,
    canonical_total,
    *,
    generate_experiment_id,
    math,
    resolve_feature_set_worker_key,
    validate_experiment_runs,
):
    """
    Build small persistent-process task descriptors from the authoritative plan.

    :param evaluation_plan: Ordered runtime combinations from build_evaluation_plan.
    :param feature_metadata: Small feature-set metadata descriptors.
    :param original_sample_count: Original cleaned dataset row count.
    :param file: Dataset file or directory identity used for experiment IDs.
    :param execution_mode_str: Separate-files or combined-files execution mode.
    :param experiment_run: One-based repeated experiment run index.
    :param plan_global_ids: Optional mapping from eligible plan tuple to original canonical global ID.
    :param canonical_total: Optional original canonical plan total before skip filtering.
    :return: Ordered small task descriptors preserving every original combination identity.
    """

    # Count dynamic feature-local queue totals
    feature_totals = {
        name: sum(1 for planned_name, _, _, _ in evaluation_plan if planned_name == name) for name in feature_metadata
    }
    feature_positions = {name: 0 for name in feature_metadata}  # Track feature-local positions in original global order
    experiment_ids = {}  # Reuse one experiment ID per hyperparameter and testing mode slice
    # Resolve run metadata for every task descriptor.
    run_index = validate_experiment_runs(experiment_run, "stacking.experiment_run")
    # Mirror the fixed train-test split test cardinality
    expected_original_test_count = int(math.ceil(original_sample_count * 0.2))
    # Mirror the fixed train-test split training cardinality
    expected_train_count = int(original_sample_count - expected_original_test_count)
    # Resolve stable global IDs for eligible combinations.
    stable_global_ids = plan_global_ids or {
        combination: index for index, combination in enumerate(evaluation_plan, start=1)
    }
    # Resolve original canonical denominator for identity display.
    stable_canonical_total = int(canonical_total if canonical_total is not None else len(evaluation_plan))
    tasks = []  # Accumulate enriched descriptors in authoritative global order
    # Preserve every original global combination ID
    for global_index, (feature_set_name, hyperparameters_enabled, augmentation_ratio, classifier_name) in enumerate(
        evaluation_plan, start=1
    ):
        # Preserve original ID when skip filtering supplied it.
        stable_global_index = int(
            stable_global_ids.get(
                (feature_set_name, hyperparameters_enabled, augmentation_ratio, classifier_name), global_index
            )
        )
        feature_positions[feature_set_name] += 1  # Advance this feature set's local ordering
        # Resolve baseline or train-time augmentation semantics.
        experiment_mode = "original_only" if augmentation_ratio is None else "original_training_augmented_training"
        if augmentation_ratio is None:  # Build the established original-data label and sample count
            # Preserve the existing baseline data-source identity
            data_source_label = "Original Combined Files" if execution_mode_str == "combined_files" else "Original"
            expected_test_count = expected_original_test_count  # Use the deterministic original split test count
        else:  # Build the train-augmentation label and fixed original test count.
            # Convert the active ratio to its existing label percentage
            ratio_percent = int(float(augmentation_ratio) * 100)
            # Preserve train-time augmentation identity.
            data_source_label = (
                f"TrainingAugmented@{ratio_percent}%_CombinedFiles"
                if execution_mode_str == "combined_files"
                else f"TrainingAugmented@{ratio_percent}%"
            )
            # Keep exact held-out original test cardinality across ratios.
            expected_test_count = expected_original_test_count
        # Identify one existing HP and testing-mode slice
        experiment_key = (bool(hyperparameters_enabled), augmentation_ratio)
        if experiment_key not in experiment_ids:  # Generate the slice experiment ID once
            # Preserve distinct baseline and train-augmentation experiment identities.
            identity_mode = (
                "combined_files_original_only"
                if execution_mode_str == "combined_files" and augmentation_ratio is None
                else (
                    "combined_files_original_training_augmented_training"
                    if execution_mode_str == "combined_files"
                    else experiment_mode
                )
            )
            # Generate the existing traceability identity
            experiment_ids[experiment_key] = generate_experiment_id(file, identity_mode, augmentation_ratio)
        descriptor = feature_metadata[feature_set_name]  # Resolve small feature metadata for this combination
        # Defer augmented train count until exact per-class selection occurs.
        tasks.append(
            {
                "feature_set": feature_set_name,
                "worker_key": (
                    "explicit"
                    if feature_set_name == "Explicit Features"
                    else resolve_feature_set_worker_key(feature_set_name)
                ),
                "global_id": stable_global_index,
                "canonical_total": stable_canonical_total,
                "total_combinations": len(evaluation_plan),
                "feature_local_position": feature_positions[feature_set_name],
                "feature_local_total": feature_totals[feature_set_name],
                "hyperparameters_enabled": bool(hyperparameters_enabled),
                "augmentation_ratio": augmentation_ratio,
                "classifier_name": classifier_name,
                "experiment_mode": experiment_mode,
                "data_source_label": data_source_label,
                "experiment_id": experiment_ids[experiment_key],
                "experiment_run": run_index,
                "execution_mode": execution_mode_str,
                "dataset": file,
                "expected_n_features": descriptor["feature_count"],
                "expected_feature_names": list(descriptor["feature_names"]),
                "expected_n_samples_train": expected_train_count if augmentation_ratio is None else None,
                "original_train_count": expected_train_count if augmentation_ratio is not None else None,
                "expected_n_samples_test": expected_test_count,
                "requires_model_artifact": False,
            }
        )
    return tasks  # Return the complete authoritative task sequence


def partition_feature_process_tasks(
    tasks,
    cache_dict,
    process_payload,
    model_maps,
    *,
    feature_process_cache_result,
    sort_pending_feature_process_tasks_by_elapsed_time,
):
    """
    Partition process tasks by feature set after complete cache classification.

    :param tasks: Complete ordered task descriptor list.
    :param cache_dict: Validated production resume cache.
    :param process_payload: Small shared worker payload.
    :param model_maps: Coordinator estimator prototypes keyed by hyperparameter mode.
    :return: Tuple of cached result mapping and pending tasks partitioned by feature set.
    """

    # Classify every result row by complete identity and shape
    basic_cached = {
        task["global_id"]: feature_process_cache_result(task, cache_dict, process_payload["attack_types_combined"])
        for task in tasks
    }
    cached_results = {}  # Cache result validity does not depend on retaining a previously fitted model artifact.
    # Create one ordered queue per active feature set.
    pending_by_feature: dict[Any, Any] = {name: [] for name in process_payload["feature_mode_names"]}
    for task in tasks:  # Preserve authoritative global and feature-local ordering during classification.
        # Validate cached measurements independently of model availability.
        cached_result = basic_cached[task["global_id"]]
        task["execution_mode"] = process_payload["execution_mode"]  # Preserve the task's complete cache identity.
        # Reuse valid original and augmented measurements without model-artifact requirements.
        if cached_result is not None:
            cached_results[task["global_id"]] = cached_result  # Retain the original result row without modification.
        else:  # Queue only experiments with missing or incompatible cached result rows.
            pending_by_feature[task["feature_set"]].append(task)  # Preserve feature-local task ordering.
    # Optionally reorder only pending feature queues before queue positions are assigned
    sort_pending_feature_process_tasks_by_elapsed_time(pending_by_feature, cache_dict, process_payload)
    # Annotate each dynamic feature-local pending queue after complete cache classification
    for queue_tasks in pending_by_feature.values():
        for pending_position, task in enumerate(queue_tasks, start=1):  # Preserve exact one-based pending queue order
            # Store current task position within this feature's pending queue
            task["pending_queue_position"] = pending_position
            # Store dynamic initial pending denominator for detached progress logs
            task["pending_queue_total"] = len(queue_tasks)
    return cached_results, pending_by_feature  # Return complete cache state and matrix-free pending queues


def build_pending_runtime_estimate_index(
    cache_dict,
    process_payload,
    *,
    build_feature_process_result_runtime_identity,
    resolve_runtime_elapsed_seconds,
    summarize_runtime_elapsed_seconds,
):
    """Index valid cached durations once for display-only runtime estimates."""

    exact_elapsed_values: dict[tuple, List[float]] = {}  # Collect exact-shape elapsed values by runtime identity.
    fallback_elapsed_values: dict[tuple, List[float]] = {}  # Collect same-group elapsed values by runtime identity.
    # Collect classifier-level elapsed values from the same valid cache rows.
    classifier_elapsed_values: dict[str, List[float]] = {}
    for result_entry in (cache_dict or {}).values():  # Inspect already loaded cache rows only.
        # Parse valid positive finite elapsed time.
        elapsed_seconds = resolve_runtime_elapsed_seconds(result_entry.get("elapsed_time_s", None))
        if elapsed_seconds is None:  # Ignore unavailable or invalid elapsed-time values.
            continue  # Move to the next cache row.
        # Build most specific runtime identity.
        exact_identity = build_feature_process_result_runtime_identity(result_entry, process_payload, True)
        # Build same classifier and experiment-group identity.
        fallback_identity = build_feature_process_result_runtime_identity(result_entry, process_payload, False)
        if exact_identity is not None:  # Store exact-shape history when complete metadata exists.
            # Accumulate exact elapsed seconds for median aggregation.
            exact_elapsed_values.setdefault(exact_identity, []).append(elapsed_seconds)
        if fallback_identity is not None:  # Store same-group history when identity metadata exists.
            # Accumulate fallback elapsed seconds for median aggregation.
            fallback_elapsed_values.setdefault(fallback_identity, []).append(elapsed_seconds)
        # Resolve the canonical classifier name from cache metadata.
        classifier_name = str(result_entry.get("model_name", "")).strip()
        if classifier_name:  # Store classifier averages only for named classifiers.
            # Accumulate valid classifier elapsed seconds for arithmetic mean logging.
            classifier_elapsed_values.setdefault(classifier_name, []).append(elapsed_seconds)

    # Aggregate exact-shape elapsed seconds by median.
    exact_estimates = {
        identity: summarize_runtime_elapsed_seconds(values) for identity, values in exact_elapsed_values.items()
    }
    # Aggregate same-group elapsed seconds by median.
    fallback_estimates = {
        identity: summarize_runtime_elapsed_seconds(values) for identity, values in fallback_elapsed_values.items()
    }
    # Build classifier-level arithmetic means for fallback and logging.
    classifier_average_estimates = {
        classifier_name: sum(values) / len(values)
        for classifier_name, values in classifier_elapsed_values.items()
        if values
    }
    return exact_estimates, fallback_estimates, classifier_average_estimates, classifier_elapsed_values
