"""Combined orchestration implementation for the stacking pipeline.

The entry point supplies its live runtime namespace explicitly. This preserves
late-bound callbacks, shared state and multiprocessing target identity without
importing the entry point here. Each function only accesses its required names.
Ownership cells are single-element lists consumed immediately on entry; they
avoid retaining large inputs in compatibility-wrapper frames.
"""

from typing import Any

from utils.stacking.pending_metric_order import preserve_model_order
from utils.stacking.pending_sort import resolve_policy
from utils.stacking.dashboard_plan import publish_runtime_plan


def process_combined_files_evaluation(
    original_files_list,
    _owned_combined_files_df,
    attack_types_list,
    dataset_name,
    config=None,
    _data_session=None,
    _original_signatures=None,
    *,
    _runtime,
):
    """
    Process evaluation for combined files evaluation mode with optional data augmentation.

    :param original_files_list: List of original file paths used for combined files evaluation
    :param combined_files_df: Combined files evaluation DataFrame with 'attack_type' column
    :param attack_types_list: List of unique attack type labels
    :param dataset_name: Name of the dataset being processed
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    combined_files_df = _owned_combined_files_df.pop()

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        if _data_session is None and _runtime.sequential_combined_reuse_enabled(config):
            reference = _runtime.resolve_combined_files_dataset_identity(original_files_list).rstrip("/")
            directory = _runtime.create_feature_process_temp_directory(reference, config=config)
            session = None
            try:
                session = _runtime.CombinedDatasetSession(
                    combined_files_df,
                    original_files_list,
                    directory,
                    _original_signatures,
                    distribution=_runtime.compute_class_distribution(combined_files_df, "attack_type"),
                )
                combined_files_df = None  # Release the outermost large dataframe before any run starts.
                _runtime.gc.collect()
                print(f"[MEMORY] Execution-local original dataset snapshot: {directory}")
                return _runtime.process_combined_files_evaluation(
                    original_files_list, None, attack_types_list, dataset_name, config=config, _data_session=session
                )
            finally:
                try:
                    if session is not None:
                        session.close()
                finally:
                    try:
                        _runtime.cleanup_feature_process_directory(directory)
                    except OSError as exc:
                        print(f"[MEMORY][WARNING] Execution-local snapshot cleanup failed: {exc}")

        rerun_cached_experiment_count = _runtime.resolve_cached_rerun_count(
            config
        )  # Resolve complete cache-driven rerun count.
        rerun_cached_experiments = rerun_cached_experiment_count > 0  # Resolve cache-driven rerun mode.
        if (
            "experiment_run" not in config.get("stacking", {})
            and rerun_cached_experiments
            and "cached_rerun_iteration" not in config.get("stacking", {})
        ):  # Expand cached reruns only at the outer combined-files boundary.
            max_cached_experiments = _runtime.resolve_max_cached_experiments(
                config
            )  # Resolve optional logical cached-run cap.
            combined_dataset_identity = _runtime.resolve_combined_files_dataset_identity(
                original_files_list
            )  # Resolve cache family.
            combined_dataset_reference = combined_dataset_identity.rstrip("/")  # Use cache path identity.
            target_runs = _runtime.resolve_cached_rerun_target_runs(  # Resolve existing and requested cache runs.
                [combined_dataset_reference],  # Reconcile this combined cache family.
                rerun_cached_experiment_count,  # Include requested rerun generations.
                config=config,  # Preserve runtime cache configuration.
                max_cached_experiments=max_cached_experiments,  # Apply optional logical run cap.
            )  # Finish cache run sequence resolution.
            for rerun_iteration, target_run in enumerate(
                target_runs, start=1
            ):  # Reconcile every relevant run in order.
                rerun_config = _runtime.copy.deepcopy(
                    config
                )  # Isolate rerun iteration metadata without mutating caller config.
                rerun_config.setdefault("stacking", {})[
                    "cached_rerun_iteration"
                ] = rerun_iteration  # Store current rerun iteration for logs.
                rerun_config.setdefault("stacking", {})["cached_rerun_total"] = len(
                    target_runs
                )  # Store reconciliation total for logs.
                rerun_config.setdefault("stacking", {})["cached_rerun_target_run"] = target_run  # Bind stable target.
                print(  # Report rerun iteration progress.
                    f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[RERUN CACHE "
                    f"{rerun_iteration}/{len(target_runs)}] Combined files dataset: {dataset_name} "
                    f"| Destination run: {target_run}{_runtime.Style.RESET_ALL}"
                )  # Finish rerun progress log.
                _runtime.process_combined_files_evaluation(
                    original_files_list, combined_files_df, attack_types_list, dataset_name, config=rerun_config
                )  # Execute one complete destination rerun.
            if max_cached_experiments is not None:  # Evaluate configured cached-run cap.
                cap_reached = len(target_runs) >= max_cached_experiments  # Detect cap.
                if cap_reached:  # Report cap after safe reconciliation.
                    _runtime.emit_cached_rerun_limit_message(
                        len(target_runs), max_cached_experiments
                    )  # Emit completion notice.
            return  # Avoid re-entering the same logical grid after cached rerun expansion.

        if (
            "experiment_run" not in config.get("stacking", {}) and not rerun_cached_experiments
        ):  # Expand logical experiments only at the outer combined-files boundary.
            experiment_runs = _runtime.validate_experiment_runs(
                config.get("stacking", {}).get("experiment_runs", 1)
            )  # Resolve total requested runs.
            for experiment_run in range(1, experiment_runs + 1):  # Execute every requested run independently.
                run_config = _runtime.build_experiment_run_config(
                    config, experiment_run
                )  # Build isolated run-specific seeds and paths.
                print(
                    f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[EXPERIMENT RUN"
                    f" {experiment_run}/{experiment_runs}] Combined files dataset:"
                    f" {dataset_name}{_runtime.Style.RESET_ALL}"
                )  # Report run-specific combined-files progress.
                _runtime.process_combined_files_evaluation(
                    original_files_list,
                    combined_files_df,
                    attack_types_list,
                    dataset_name,
                    config=run_config,
                    _data_session=_data_session,
                )  # Execute one run with run-specific persistence.
            return  # Avoid re-entering the same logical grid after run expansion.

        if _data_session is not None:
            _data_session.assert_original_sources()

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Processing combined files evaluation for dataset:"
            f" {_runtime.BackgroundColors.CYAN}{dataset_name}{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        reference_file = (
            original_files_list[0] if original_files_list else "combined_files_combined"
        )  # Get source file for feature metadata.
        combined_dataset_identity = _runtime.resolve_combined_files_dataset_identity(
            original_files_list
        )  # Resolve canonical combined directory identity.
        combined_dataset_reference = combined_dataset_identity.rstrip(
            "/"
        )  # Use directory path text without trailing separator for path APIs.
        model_recovery_enabled = config.get("stacking", {}).get("model_recovery", False)  # Read recovery state.
        if model_recovery_enabled and not config.get("stacking", {}).get("automl_only", False):  # Gate recovery.
            recovery_runs = (  # Restrict recovery to caches used by this loaded combined population.
                _runtime.discover_cache_artifact_run_numbers(combined_dataset_reference, config=config)
                if rerun_cached_experiments
                else [_runtime.get_current_experiment_run(config)]
            )
            _runtime.recover_loaded_cache_model_metrics(  # Reuse normal data before planning consumes its reference.
                combined_dataset_reference,
                combined_files_df,
                original_files_list,
                attack_types_list,
                config,
                recovery_runs,
            )
        source_rerun_cache = None  # Initialize absent source cache for normal execution.
        ordering_rerun_cache = None  # Initialize absent ordering cache for normal execution.
        destination_rerun_cache = None  # Initialize absent destination cache for normal execution.
        if rerun_cached_experiments:  # Use cache artifacts to select the combined-files rerun workload.
            destination_run = _runtime.resolve_cached_rerun_destination_run(
                combined_dataset_reference, config=config
            )  # Resolve run.
            source_rerun_cache, source_runs = _runtime.load_cached_rerun_source_cache(
                combined_dataset_reference, config=config
            )  # Load canonical union.
            if not source_rerun_cache:  # Require recoverable source rows before destination work.
                raise ValueError(  # Fail before destination writes.
                    "No recoverable cached results found for combined-files rerun source union"  # Report source.
                )  # Abort rerun mode when source cache cannot be recovered.
            if destination_run > 2:  # Use the prior completed generation for later-run F1 scheduling.
                ordering_run = destination_run - 1  # Resolve the immediate prior rerun generation.
                ordering_config = _runtime.build_experiment_run_config(
                    config, ordering_run
                )  # Build ordering-run config.
                prior_rerun_cache = _runtime.load_cache_results(  # Load prior-run F1 metadata.
                    combined_dataset_reference,  # Pass combined-files cache reference.
                    config=ordering_config,  # Use previous-run cache paths.
                    notify_discovery=True,  # Preserve cache discovery logging.
                )  # Finish ordering cache load.
                ordering_rerun_cache = prior_rerun_cache or None  # Use union ordering when prior run is absent.
            config = _runtime.build_experiment_run_config(
                config, destination_run
            )  # Switch execution and persistence to the new destination run.
            destination_rerun_cache = _runtime.load_cache_results(
                combined_dataset_reference, config=config, notify_discovery=True
            )  # Load destination rows for membership suppression.
            rerun_iteration = config.get("stacking", {}).get(
                "cached_rerun_iteration", 1
            )  # Read current rerun iteration for logs.
            rerun_total = config.get("stacking", {}).get(
                "cached_rerun_total", rerun_cached_experiment_count
            )  # Read requested rerun total for logs.
            telegram_message = (  # Finish rerun mode notification text.  # Build cache-driven rerun mode notification.
                f"[COMBINED_FILES][RERUN CACHE {rerun_iteration}/{rerun_total}] "
                f"Source runs {source_runs} -> destination run {destination_run} | Dataset: {dataset_name}"
            )
            print(  # Log cache-driven run selection.
                f"{_runtime.BackgroundColors.GREEN}[RERUN CACHE {rerun_iteration}/{rerun_total}] Combined files source"
                f" runs {_runtime.BackgroundColors.CYAN}{source_runs}{_runtime.BackgroundColors.GREEN} -> destination"
                f" run {_runtime.BackgroundColors.CYAN}{destination_run}{_runtime.BackgroundColors.GREEN} for"
                f" {_runtime.BackgroundColors.CYAN}{dataset_name}{_runtime.Style.RESET_ALL}"
            )  # Finish rerun selection log.
            _runtime.send_telegram_message(  # Notify Telegram about cache-driven rerun mode.
                _runtime.TELEGRAM_BOT, [telegram_message]  # Pass configured bot.  # Send rerun run mapping.
            )  # Finish rerun mode notification.

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{'='*100}{_runtime.Style.RESET_ALL}"
        )  # Print separator line
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}Processing combined files evaluation"
            f" dataset: {_runtime.BackgroundColors.CYAN}{dataset_name}{_runtime.Style.RESET_ALL}"
        )  # Print dataset header
        distribution = (
            _data_session.distribution
            if _data_session is not None
            else _runtime.compute_class_distribution(combined_files_df, 'attack_type')
        )
        print(f"{_runtime.BackgroundColors.GREEN}Attack types:{_runtime.Style.RESET_ALL}")  # Print attack types header
        for label, count, percentage in distribution:  # Iterate over distribution entries sorted by count
            print(
                f"- {_runtime.BackgroundColors.CYAN}{label}{_runtime.BackgroundColors.GREEN}:"
                f" {_runtime.BackgroundColors.CYAN}{count:,}{_runtime.BackgroundColors.GREEN} ({percentage:.2f}% of"
                f" total){_runtime.Style.RESET_ALL}"
            )  # Print each class name, sample count, and percentage
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{'='*100}{_runtime.Style.RESET_ALL}\n"
        )  # Print closing separator
        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT,
            f"Starting combined files evaluation | Dataset: {dataset_name} | Attack types: {len(attack_types_list)}",
        )  # Send only the combined-files stage transition after the startup configuration

        if config.get("stacking", {}).get(
            "automl_only", False
        ):  # Bypass the regular classifier grid in isolated AutoML mode.
            feature_names = _runtime.feature_columns_without_lstm_metadata(
                [column for column in combined_files_df.columns if column != "attack_type"]
            )  # Preserve the combined dataset feature identity for AutoML exports.
            _runtime.run_automl_pipeline(
                combined_dataset_reference,
                combined_files_df,
                feature_names,
                data_source_label="Original Combined Files",
                config=config,
            )  # Execute the sole requested pipeline against the combined dataset.
            return  # Prevent feature artifacts, classifier planning, caches, and regular result exports.

        ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features = (
            _runtime.load_feature_selection_results(reference_file, config=config)
        )  # Load feature selection results

        methods_cfg = config.get("stacking", {}).get("methods", {})  # Retrieve method toggles from config

        if not methods_cfg.get("feature_selection", True):  # Verify if feature selection is disabled via toggle
            ga_selected_features = None  # Suppress GA features when feature selection is disabled
            pca_n_components = None  # Suppress PCA components when feature selection is disabled
            rfe_selected_features = None  # Suppress RFE features when feature selection is disabled
            extra_trees_selected_features = None  # Suppress Extra Trees features when feature selection is disabled

        original_columns = _data_session.columns if _data_session is not None else combined_files_df.columns
        feature_names = _runtime.feature_columns_without_lstm_metadata(
            [column for column in original_columns if column != "attack_type"]
        )  # Exclude reserved sequence metadata from classifier feature identities.
        ga_selected_features, rfe_selected_features, extra_trees_selected_features = (
            _runtime.sanitize_and_verify_feature_selections(
                ga_selected_features, rfe_selected_features, extra_trees_selected_features, feature_names, config=config
            )
        )  # Normalize artifacts before grid counting so the denominator matches assembled feature modes

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Combined files evaluation classifier feature list:"
            f" {_runtime.BackgroundColors.CYAN}{_runtime.json.dumps(feature_names, ensure_ascii=False)}{
                _runtime.Style.RESET_ALL
            }",
            config=config,
        )  # Output all classifier features excluding reserved LSTM metadata
        original_sample_count = _data_session.sample_count if _data_session is not None else int(len(combined_files_df))
        combined_files_df_holder = (
            [] if _data_session is not None else [combined_files_df]
        )  # Transfer the original combined dataframe so later calls can consume it without caller retention.
        combined_files_df = (
            None  # Release this frame's direct original combined dataframe reference before classifier fitting.
        )
        _runtime.gc.collect()  # Reclaim the released direct dataframe reference before the first evaluation slice.

        default_models = _runtime.get_models(config=config)  # Create untouched default/current parameter model objects
        hp_runs: list[Any] = [
            (False, default_models, {})
        ]  # Default hyperparameters always form the first complete grid
        if methods_cfg.get("hyperparameter_optimization", True):  # Add optimized mode only when the method is enabled
            optimized_models, optimized_params = _runtime.build_optimized_hyperparameter_models(
                reference_file, config=config
            )  # Build only classifiers with valid optimized artifacts
            if (
                optimized_models
            ):  # Add optimized mode only when at least one classifier has verified optimized parameters
                hp_runs.append(
                    (True, optimized_models, optimized_params)
                )  # Keep optimized estimators isolated from defaults

        augmentation_enabled = methods_cfg.get("augmentation", True) and config.get("execution", {}).get(
            "test_data_augmentation", False
        )  # Both existing toggles must enable augmentation modes
        augmented_files_list = (
            _runtime.load_augmented_files_for_combined_evaluation(original_files_list, config=config)
            if augmentation_enabled
            else []
        )  # Resolve augmented file paths without loading their dataframes
        augmentation_file_paths = [
            path for path in augmented_files_list if path is not None
        ]  # Filter missing augmented-file placeholders before deferred loading
        augmentation_ratios = (
            config.get("stacking", {}).get("augmentation_ratios", [0.25, 0.50, 0.75, 1.00])
            if augmentation_file_paths
            else []
        )  # Generate ratio modes only when augmentation files exist
        feature_mode_names = _runtime.list_grid_feature_modes(
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            extra_trees_selected_features,
            feature_names,
            config=config,
        )  # Resolve actual feature modes in evaluation order
        canonical_evaluation_plan = _runtime.build_evaluation_plan(
            hp_runs, [None] + list(augmentation_ratios), feature_mode_names, methods_cfg.get("stacking", True)
        )  # Build the exact default-first, original-first full-grid order before runtime filtering.
        canonical_evaluation_plan = _runtime.retain_stacking_classifier_plan(
            canonical_evaluation_plan, config.get("stacking", {}).get("stacking_only", False)
        )  # Remove individual classifiers before scheduling isolated stacking work.
        only_rules = tuple(
            config.get("stacking", {}).get("compiled_only_combinations", ())
        )  # Read compiled allowlist rules for this generated plan.
        only_source = config.get("stacking", {}).get(
            "only_combinations_source", "Default"
        )  # Read resolved allowlist source.
        canonical_evaluation_plan, only_summary = _runtime.apply_only_combination_rules(
            canonical_evaluation_plan, only_rules, only_source
        )  # Retain only explicitly selected combinations before applying exclusions.
        if only_rules:  # Report active allowlist selection without flooding logs with every excluded combination.
            print(_runtime.format_only_summary_line(only_summary))  # Emit generated, selected, and excluded totals.
            for rule_index, count in enumerate(
                only_summary.get("rule_match_counts", []), start=1
            ):  # Warn about allowlist rules that select no generated work.
                if count == 0:  # Surface misspelled or unavailable logical combinations.
                    print(
                        f"{_runtime.BackgroundColors.YELLOW}[WARNING] Only rule matched no generated combinations:"
                        f" {only_rules[rule_index - 1].canonical}{_runtime.Style.RESET_ALL}"
                    )  # Emit the unmatched allowlist rule.
        skip_rules = tuple(
            config.get("stacking", {}).get("compiled_skip_combinations", ())
        )  # Read compiled skip rules for this generated plan.
        skip_source = config.get("stacking", {}).get(
            "skip_combinations_source", "Default"
        )  # Read resolved skip-rule source.
        evaluation_plan, skip_summary = _runtime.apply_skip_combination_rules(
            canonical_evaluation_plan, skip_rules, skip_source, _runtime.get_current_experiment_run(config)
        )  # Apply configured runtime skip rules before cache partitioning.
        feature_mode_names = list(
            dict.fromkeys(item[0] for item in evaluation_plan)
        )  # Keep only feature sets with eligible work.
        feature_metadata_by_name = _runtime.build_feature_process_metadata(
            feature_names, ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features
        )  # Build small feature descriptors for cache-aware plan reporting and rerun filtering.
        if rerun_cached_experiments:  # Replace normal pending work with cache-driven rerun work.
            source_tasks = _runtime.build_feature_process_plan(
                evaluation_plan,
                feature_metadata_by_name,
                original_sample_count,
                combined_dataset_reference,
                "combined_files",
                _runtime.get_current_experiment_run(config),
                skip_summary["global_ids"],
                skip_summary["canonical_total"],
            )  # Build generated task identities for source-cache matching.
            evaluation_plan, skip_summary = _runtime.build_cached_rerun_evaluation_plan(  # Select source-cached work.
                evaluation_plan,  # Pass current generated combinations.
                source_rerun_cache or {},  # Pass source cache rows.
                source_tasks,  # Pass current task identities.
                attack_types_list,  # Pass combined attack scope.
                require_all=False,  # Allow union rows absent from the prior target run.
                ordering_cache=ordering_rerun_cache,  # Pass previous-run ordering rows.
                destination_cache=destination_rerun_cache,  # Pass destination rows already complete.
            )  # Finish cache-driven rerun plan.
            feature_mode_names = list(
                dict.fromkeys(item[0] for item in evaluation_plan)
            )  # Rebuild active feature sets from the cache-driven plan.
            print(
                f"{_runtime.BackgroundColors.GREEN}[RERUN CACHE {rerun_iteration}/{rerun_total}] Destination run"
                f" {_runtime.BackgroundColors.CYAN}{destination_run}{_runtime.BackgroundColors.GREEN} selected"
                f" {_runtime.BackgroundColors.CYAN}{len(evaluation_plan)}{_runtime.BackgroundColors.GREEN} cached"
                f" compatible combined-files combination(s), ordered by descending cached F1.{_runtime.Style.RESET_ALL}"
            )  # Log rerun workload size and ordering.
            _runtime.send_telegram_message(
                _runtime.TELEGRAM_BOT,
                [
                    f"[COMBINED_FILES][RERUN CACHE {rerun_iteration}/{rerun_total}] Destination run {destination_run}"
                    f" selected {len(evaluation_plan)} cached compatible combination(s), ordered by descending"
                    " cached F1"
                ],
            )  # Notify Telegram about rerun workload size.
        for skipped_record in skip_summary.get("skipped_combinations", []):  # Log each unique skipped combination once.
            print(skipped_record["line"])  # Emit skipped-combination details after rule evaluation.
        for match_line in _runtime.format_skip_rule_match_lines(skip_summary):  # Log per-rule aggregate match counts.
            print(match_line)  # Emit deterministic per-rule count line.
        for rule_index, count in enumerate(
            skip_summary.get("rule_match_counts", []), start=1
        ):  # Warn on valid rules with no generated-plan matches.
            if count == 0:  # Report no-match rules without aborting.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Skip rule matched no generated combinations:"
                    f" {skip_rules[rule_index - 1].canonical}{_runtime.Style.RESET_ALL}"
                )  # Emit no-match warning.
        print(_runtime.format_skip_summary_line(skip_summary))  # Log pre-cache aggregate skip summary.
        if not evaluation_plan:  # Exit successfully when every generated combination was intentionally skipped.
            if (
                only_rules and only_summary["selected"] == 0
            ):  # Distinguish an empty allowlist selection from skip-rule exclusions.
                _runtime.send_telegram_message(
                    _runtime.TELEGRAM_BOT,
                    [
                        f"[COMBINED_FILES] No combinations matched only-combination rules | Rules={len(only_rules)} |"
                        " Eligible=0"
                    ],
                )  # Send concise empty-selection summary.
                return  # Avoid cache recovery, matrices, workers, and result writes.
            skip_rule_count = len(
                config.get("stacking", {}).get("compiled_skip_combinations", ())
            )  # Count resolved skip rules for Telegram.
            _runtime.send_telegram_message(
                _runtime.TELEGRAM_BOT,
                [
                    f"[COMBINED_FILES] All combinations skipped | Rules={skip_rule_count} |"
                    f" Skipped={skip_summary['skipped']} | Eligible=0"
                ],
            )  # Send concise all-skipped summary.
            return  # Avoid cache recovery, matrices, workers, and result writes.
        publish_runtime_plan(
            _runtime,
            combined_dataset_reference,
            config,
            evaluation_plan,
            skip_summary,
            "combined_files",
            attack_types_list,
        )
        persistent_workers_enabled = _runtime.persistent_feature_set_processes_enabled(  # Resolve path.
            feature_mode_names, config=config  # Pass active features.  # Pass runtime config.
        )  # Finish worker-path resolution.
        if persistent_workers_enabled:  # Use persistent workers when enabled.
            persistent_results, persistent_comparisons = _runtime.run_persistent_feature_set_grid(
                combined_files_df_holder.pop(),
                combined_dataset_reference,
                original_files_list,
                attack_types_list,
                feature_names,
                ga_selected_features,
                pca_n_components,
                rfe_selected_features,
                hp_runs,
                augmentation_file_paths,
                list(augmentation_ratios),
                evaluation_plan,
                "combined_files",
                "Original Combined Files",
                config,
                extra_trees_selected_features=extra_trees_selected_features,
                plan_global_ids=skip_summary["global_ids"],
                canonical_total=skip_summary["canonical_total"],
                skip_summary=skip_summary,
            )  # Execute one generic Full, GA, PCA, RFE, and Extra Trees worker path without matrix pickling
            feature_analysis_dir = _runtime.save_combined_files_results_to_csv(
                combined_dataset_reference, persistent_results, config=config
            )  # Save every globally ordered result only after complete child success
            if persistent_comparisons:  # Preserve the existing combined augmentation comparison artifact
                _runtime.save_combined_files_augmentation_comparison(
                    None, None, feature_analysis_dir, config=config, comparison_results=persistent_comparisons
                )  # Save unchanged comparison metrics for both HP modes
            if methods_cfg.get(
                "automl", True
            ):  # Preserve optional AutoML behavior after persistent classifier completion
                automl_combined_df, _, _ = _runtime.combine_files_for_combined_evaluation(
                    original_files_list, config=config
                )  # Rebuild original combined data only when AutoML is enabled
                if automl_combined_df is not None:  # Run AutoML only after successful deterministic recombination
                    _runtime.run_automl_pipeline(
                        combined_dataset_reference,
                        automl_combined_df,
                        feature_names,
                        data_source_label="Original Combined Files",
                        config=config,
                    )  # Reuse the existing AutoML pipeline unchanged
                    del automl_combined_df  # Release the optional AutoML DataFrame after completion
                    _runtime.gc.collect()  # Reclaim optional AutoML data before cache cleanup
            try:  # Preserve best-effort final cache cleanup after complete result export
                _runtime.remove_cache_file(
                    combined_dataset_reference, config=config
                )  # Remove resume artifacts only after complete final CSV persistence
            except Exception:  # Keep a cleanup failure from invalidating safely exported results
                pass  # Preserve the established combined-grid cache cleanup behavior
            return  # Skip the established sequential grid after successful persistent execution
        orchestration_cache = _runtime.load_cache_results(
            combined_dataset_reference, config=config, notify_discovery=False
        )  # Recover cache identities before any sequential augmentation load.
        metric_sort_active = not rerun_cached_experiments and resolve_policy(config).enabled
        if metric_sort_active:
            evaluation_plan = _runtime.order_sequential_tasks_by_metrics(
                evaluation_plan,
                feature_metadata_by_name,
                original_sample_count,
                orchestration_cache,
                {
                    "config": config,
                    "file": combined_dataset_reference,
                    "execution_mode": "combined_files",
                    "attack_types_combined": attack_types_list,
                },
                skip_summary,
            )
        elif (
            not rerun_cached_experiments
            and _runtime.resolve_boolean_value(
                config.get("stacking", {}).get("sort_pending_by_elapsed_time", False), False
            )
            and all(name in feature_metadata_by_name for name in feature_mode_names)
        ):
            sort_tasks = _runtime.build_feature_process_plan(
                evaluation_plan,
                feature_metadata_by_name,
                original_sample_count,
                combined_dataset_reference,
                "combined_files",
                _runtime.get_current_experiment_run(config),
                skip_summary["global_ids"],
                skip_summary["canonical_total"],
            )
            evaluation_plan = _runtime.order_sequential_combined_tasks_by_runtime(
                sort_tasks,
                orchestration_cache,
                {
                    "config": config,
                    "file": combined_dataset_reference,
                    "execution_mode": "combined_files",
                    "attack_types_combined": attack_types_list,
                },
            )
        total_steps = len(evaluation_plan)  # Use the ordered runtime plan as the exact full-grid denominator
        grid_progress = _runtime.create_grid_progress(
            total_steps, f"{dataset_name} Combined Grid"
        )  # Share one counter across HP and augmentation modes
        grid_progress["evaluation_plan"] = (
            evaluation_plan  # Reuse the authoritative plan in every evaluation section sharing this progress bar
        )
        all_grid_results = []  # Accumulate every result row for a single consolidated export
        all_comparison_results = []  # Accumulate augmentation comparisons across both HP modes
        cache_tasks = (
            _runtime.build_feature_process_plan(
                evaluation_plan,
                feature_metadata_by_name,
                original_sample_count,
                combined_dataset_reference,
                "combined_files",
                _runtime.get_current_experiment_run(config),
                skip_summary["global_ids"],
                skip_summary["canonical_total"],
            )
            if all(name in feature_metadata_by_name for name in feature_mode_names)
            else []
        )  # Build complete validation descriptors only when every active feature mode is known.
        fully_cached_ratios = _runtime.resolve_fully_cached_ratios(
            cache_tasks, orchestration_cache, attack_types_list
        )  # Skip source loading only when the normal provenance policy accepts every ratio task.
        if cache_tasks:  # Use cache-aware grouping only for feature modes with compact descriptors.
            tasks = cache_tasks  # Reuse the same validated descriptors for plan reporting.
            cached_results, pending_by_feature = _runtime.partition_evaluation_plan_by_cache(
                tasks, orchestration_cache, feature_mode_names, attack_types_list
            )  # Reuse existing cache matching before plan reporting
            pending_header_tasks = [
                task for queue_tasks in pending_by_feature.values() for task in queue_tasks
            ]  # Read only cache-miss tasks for startup ETA.
            if pending_header_tasks:  # Avoid unnecessary historical cache reads for an already completed plan.
                _runtime.annotate_previous_run_durations(
                    pending_header_tasks, combined_dataset_reference, config, attack_types_list, orchestration_cache
                )  # Resolve trusted earlier-run durations before logging the combined plan.
            print(
                _runtime.format_skip_summary_line(
                    skip_summary,
                    len(cached_results),
                    sum(len(queue_tasks) for queue_tasks in pending_by_feature.values()),
                )
            )  # Log cache-aware skip and plan totals.
            _runtime.print_dataset_evaluation_header(
                "Original Combined Files",
                evaluation_plan,
                "combined_files",
                attack_types_list,
                cached_results=cached_results,
                pending_by_feature=pending_by_feature,
                skip_summary=skip_summary,
            )  # Print cache-aware recovered and pending plan blocks
        else:
            _runtime.print_dataset_evaluation_header(
                "Original Combined Files",
                evaluation_plan,
                "combined_files",
                attack_types_list,
                skip_summary=skip_summary,
            )  # Preserve skip-aware plan reporting without compact descriptors.
        grid_progress["plan_printed"] = True  # Prevent nested evaluation calls from reprinting the full grid plan

        prepared_original_splits = None
        try:  # Ensure the shared progress bar is closed after the complete grid
            if _data_session is not None:
                prepared_original_splits = _runtime.CombinedRunSplits(
                    _data_session,
                    _runtime.get_current_experiment_run(config),
                    config.get("evaluation", {}).get("random_state", 42),
                    _runtime.feature_columns_without_lstm_metadata(
                        [str(column) for column in _data_session.numeric_columns]
                    ),
                    any(
                        item[3] == "StackingClassifier" or _runtime.is_lstm_classifier_name(item[3])
                        for item in evaluation_plan
                    ),
                )
            results_original_by_hp: dict[Any, Any] = {}  # Retain each baseline mapping for later ratio comparisons.
            ratio_results_by_hp: dict[Any, Any] = {
                enabled: {} for enabled, _, _ in hp_runs
            }  # Retain ratio mappings by hyperparameter mode.
            active_ratio = (
                None  # Track one sequential augmented ratio across every compatible feature and hyperparameter group.
            )
            df_sampled = None  # Retain only current ratio sample until its final canonical group completes.
            for feature_mode_name, hyperparameters_enabled, augmentation_ratio in dict.fromkeys(
                (item[0], item[1], item[2]) for item in evaluation_plan
            ):  # Execute feature, hyperparameter, and ratio groups in canonical plan order.
                if _data_session is not None:
                    _data_session.assert_original_sources()
                    _data_session.assert_synthetic_sources(augmentation_file_paths)
                _, base_models, hp_params_map = next(
                    run for run in hp_runs if run[0] == hyperparameters_enabled
                )  # Resolve models for current canonical slice.
                base_models = _runtime.models_for_feature(base_models, feature_mode_name)
                hp_params_map = _runtime.models_for_feature(hp_params_map, feature_mode_name)
                group_models, _, planned_classifier_names = _runtime.filter_models_for_plan_group(
                    base_models, evaluation_plan, feature_mode_name, hyperparameters_enabled, augmentation_ratio
                )  # Restrict current group to eligible classifiers.
                if metric_sort_active and "StackingClassifier" in planned_classifier_names:
                    group_models = preserve_model_order(base_models, group_models)
                hp_label = (
                    "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
                )  # Build active HP label
                _runtime.send_telegram_message(
                    _runtime.TELEGRAM_BOT, [f"[COMBINED_FILES] Starting {hp_label} grid | Dataset: {dataset_name}"]
                )  # Announce active HP mode
                if (
                    augmentation_ratio is not None
                ):  # Defer augmented processing until both original hyperparameter slices finish.
                    if (
                        augmentation_ratio in fully_cached_ratios
                    ):  # Recover complete ratio group without loading augmented contents.
                        cached_group_results: dict[Any, Any] = {}  # Accumulate current canonical cached feature group.
                        current_combination = grid_progress[
                            "current_combination"
                        ]  # Read next canonical global progress index.
                        classifiers = [
                            item[3]
                            for item in evaluation_plan
                            if item[0] == feature_mode_name
                            and item[1] == hyperparameters_enabled
                            and item[2] == augmentation_ratio
                        ]  # Preserve classifier order from canonical plan.
                        for (
                            classifier_name
                        ) in classifiers:  # Recover every cached classifier in current canonical group.
                            recovered, current_combination = _runtime.recover_cached_individual_classifier_result(
                                orchestration_cache,
                                "combined_files",
                                f"TrainingAugmented@{int(augmentation_ratio * 100)}%_CombinedFiles",
                                "original_training_augmented_training",
                                augmentation_ratio,
                                attack_types_list,
                                feature_mode_name,
                                classifier_name,
                                cached_group_results,
                                current_combination,
                                total_steps,
                                grid_progress["progress_bar"],
                                hyperparameters_enabled=hyperparameters_enabled,
                            )  # Reuse production cache recovery, progress, and notification flow.
                            if not recovered:  # Reject cache drift after complete-ratio preflight.
                                raise RuntimeError(
                                    f"Fully cached ratio {augmentation_ratio} lost combination {feature_mode_name} /"
                                    f" {classifier_name}"
                                )  # Preserve cache and plan consistency.
                        grid_progress["current_combination"] = (
                            current_combination  # Advance shared progress after cached group recovery.
                        )
                        cached_group_list = list(
                            cached_group_results.values()
                        )  # Preserve canonical classifier insertion order.
                        all_grid_results.extend(cached_group_list)  # Preserve cached results in canonical export order.
                        ratio_results_by_hp[hyperparameters_enabled].setdefault(augmentation_ratio, {}).update(
                            cached_group_results
                        )  # Retain cached group for comparison export.
                        continue  # Advance without opening current ratio data.
                    if (
                        df_sampled is None and active_ratio != augmentation_ratio
                    ):  # Reuse the unchanged candidate population across all ratios, regardless of storage format.
                        if _data_session is not None:
                            memory_cfg = config.get("stacking", {}).get("memory_management", {})
                            pool_already_available = _data_session.synthetic is not None
                            df_sampled = _data_session.get_synthetic(
                                augmentation_file_paths,
                                lambda: _runtime.combine_files_for_combined_evaluation(
                                    augmentation_file_paths, config=config
                                )[0],
                                feature_names,
                                int(memory_cfg.get("spill_min_array_nbytes", 1073741824) or 0),
                                max(1, int(memory_cfg.get("process_memmap_chunk_rows", 100000))),
                            )
                            if df_sampled is not None:
                                storage = (
                                    "Disk-backed"
                                    if isinstance(df_sampled, _runtime.DiskSyntheticSource)
                                    else "In-memory"
                                )
                                action = "reused" if pool_already_available else "created"
                                print(
                                    f"[MEMORY] {storage} synthetic candidate pool {action}: {_data_session.directory}"
                                )
                            active_ratio = augmentation_ratio
                        else:
                            combined_augmented_df, _, _ = _runtime.combine_files_for_combined_evaluation(
                                augmentation_file_paths, config=config
                            )  # Load the unchanged candidate population only when first needed.
                            if combined_augmented_df is None:  # Skip current ratio when augmented recombination fails.
                                active_ratio = (
                                    augmentation_ratio  # Prevent repeated failed reloads inside same ratio group.
                                )
                                continue  # Advance to next canonical group.
                            memory_cfg = config.get("stacking", {}).get("memory_management", {})
                            if memory_cfg.get("spill_full_feature_arrays_after_full_eval", True) and int(
                                combined_augmented_df.memory_usage(deep=False).sum()
                            ) >= int(memory_cfg.get("spill_min_array_nbytes", 1073741824) or 0):
                                source_directory = _runtime.create_feature_process_temp_directory(
                                    combined_dataset_reference, config=config
                                )
                                df_sampled = _runtime.DiskSyntheticSource(
                                    combined_augmented_df,
                                    feature_names,
                                    source_directory,
                                    max(1, int(memory_cfg.get("process_memmap_chunk_rows", 100000))),
                                )
                                print(f"[MEMORY] Disk-backed synthetic candidate pool: {source_directory}")
                            else:
                                df_sampled = combined_augmented_df
                            # Drop the duplicate reference while the selection source remains available.
                            del combined_augmented_df
                            active_ratio = augmentation_ratio  # Record reusable current ratio identity.
                    if df_sampled is None or df_sampled.empty:  # Skip unusable current-ratio samples.
                        continue  # Advance to next canonical slice.
                    if prepared_original_splits is not None:
                        ratio_original_df = None  # The evaluator uses the run-local source/split owner.
                    elif combined_files_df_holder:
                        ratio_original_df = (
                            combined_files_df_holder.pop()
                        )  # Reuse the initial original population when baseline groups are skipped.
                    else:
                        ratio_original_df, _, _ = _runtime.combine_files_for_combined_evaluation(
                            original_files_list, config=config
                        )
                    if (
                        ratio_original_df is None and prepared_original_splits is None
                    ):  # Skip ratio when original reconstruction fails.
                        if _data_session is None and isinstance(df_sampled, _runtime.DiskSyntheticSource):
                            df_sampled.close()
                        # Release current ratio sample while keeping the lifecycle variable defined for later groups.
                        df_sampled = None
                        _runtime.gc.collect()  # Reclaim skipped ratio data.
                        continue  # Advance to next canonical slice.
                    ratio_original_holder = [ratio_original_df]
                    del ratio_original_df
                    results_ratio = _runtime.evaluate_on_dataset(
                        combined_dataset_reference,
                        ratio_original_holder.pop(),
                        feature_names,
                        ga_selected_features,
                        pca_n_components,
                        rfe_selected_features,
                        group_models,
                        data_source_label=f"TrainingAugmented@{int(augmentation_ratio * 100)}%_CombinedFiles",
                        hyperparams_map=hp_params_map,
                        experiment_id=_runtime.generate_experiment_id(
                            combined_dataset_reference,
                            "combined_files_original_training_augmented_training",
                            augmentation_ratio,
                        ),
                        experiment_mode="original_training_augmented_training",
                        augmentation_ratio=augmentation_ratio,
                        execution_mode_str="combined_files",
                        attack_types_combined=attack_types_list,
                        df_augmented_for_training=df_sampled,
                        config=config,
                        hyperparameters_enabled=hyperparameters_enabled,
                        grid_progress=grid_progress,
                        source_files=original_files_list,
                        feature_mode_name=feature_mode_name,
                        extra_trees_selected_features=extra_trees_selected_features,
                        planned_classifier_names=planned_classifier_names,
                        prepared_original_splits=prepared_original_splits,
                    )  # Train current canonical feature group with synthetic rows and fixed original test data.
                    ratio_results_list = list(
                        results_ratio.values()
                    )  # Convert current ratio results for annotation and export.
                    _runtime.annotate_results_with_combination_flags(
                        ratio_results_list, methods_cfg.get("feature_selection", True), hyperparameters_enabled, True
                    )  # Mark active grid dimensions.
                    all_grid_results.extend(ratio_results_list)  # Preserve canonical augmented result order.
                    ratio_results_by_hp[hyperparameters_enabled].setdefault(augmentation_ratio, {}).update(
                        results_ratio
                    )  # Accumulate every feature result under matching ratio and hyperparameter mode.
                    del ratio_original_holder  # The evaluator owned and released the original frame.
                    _runtime.gc.collect()  # Reclaim current group original-data memory while retaining ratio sample.
                    continue  # Advance to next canonical slice.
                if prepared_original_splits is not None:
                    original_df_for_run = None
                elif (
                    combined_files_df_holder
                ):  # Use the initially combined dataframe for the first original-only slice.
                    original_df_for_run = (
                        combined_files_df_holder.pop()
                    )  # Consume the initially combined dataframe exactly once.
                else:  # Rebuild the original combined dataframe only for later HP slices that need it.
                    original_df_for_run, _, _ = _runtime.combine_files_for_combined_evaluation(
                        original_files_list, config=config
                    )
                    if original_df_for_run is None:  # Abort this HP slice when recombination fails.
                        raise RuntimeError(
                            "Failed to rebuild original combined files dataframe for later HP slice"
                        )  # Raise explicit failure instead of fitting on missing data.
                original_df_for_run_holder = [
                    original_df_for_run
                ]  # Transfer this HP slice dataframe into evaluation without retaining a caller reference.
                del original_df_for_run  # Release direct HP slice dataframe reference before model evaluation.
                _runtime.gc.collect()  # Reclaim released direct dataframe references before fitting starts.
                results_original = _runtime.evaluate_on_dataset(
                    combined_dataset_reference,
                    original_df_for_run_holder.pop(),
                    feature_names,
                    ga_selected_features,
                    pca_n_components,  # Use directory identity for original combined evaluation.
                    rfe_selected_features,
                    group_models,
                    data_source_label="Original Combined Files",
                    hyperparams_map=hp_params_map,
                    experiment_id=_runtime.generate_experiment_id(
                        combined_dataset_reference, "combined_files_original_only"
                    ),
                    experiment_mode="original_only",
                    augmentation_ratio=None,  # Build original experiment identity from combined directory.
                    execution_mode_str="combined_files",
                    attack_types_combined=attack_types_list,
                    config=config,
                    hyperparameters_enabled=hyperparameters_enabled,
                    grid_progress=grid_progress,
                    # Preserve the ordered original CSV provenance used to build this combined dataset.
                    source_files=original_files_list,
                    feature_mode_name=feature_mode_name,  # Evaluate only current canonical original feature group.
                    # Preserve Extra Trees feature order for this combined slice.
                    extra_trees_selected_features=extra_trees_selected_features,
                    # Evaluate only eligible classifiers in this group.
                    planned_classifier_names=planned_classifier_names,
                    prepared_original_splits=prepared_original_splits,
                )  # Evaluate the no-augmentation feature/classifier slice
                del original_df_for_run_holder  # Release the empty HP slice transfer holder after evaluation returns.
                # Reclaim any released original-only dataframe references before augmentation handling.
                _runtime.gc.collect()
                original_results_list = list(
                    results_original.values()
                )  # Convert baseline results for annotation and export
                _runtime.annotate_results_with_combination_flags(
                    original_results_list, methods_cfg.get("feature_selection", True), hyperparameters_enabled, False
                )  # Mark active grid dimensions
                all_grid_results.extend(original_results_list)  # Preserve baseline rows beside later grid slices
                results_original_by_hp.setdefault(hyperparameters_enabled, {}).update(
                    results_original
                )  # Accumulate every original feature result for matching comparisons.
            if df_sampled is not None:  # Release final ratio sample after its last canonical group.
                if _data_session is None and isinstance(df_sampled, _runtime.DiskSyntheticSource):
                    df_sampled.close()
                df_sampled = None  # Drop final augmented sample reference.
                _runtime.gc.collect()  # Reclaim final ratio memory before comparison generation.
            for hyperparameters_enabled, _, _ in hp_runs:  # Generate comparisons in established hyperparameter order.
                ratio_results = ratio_results_by_hp[hyperparameters_enabled]  # Resolve current mode ratio results.
                if (
                    ratio_results and hyperparameters_enabled in results_original_by_hp
                ):  # Compare only complete baseline and ratio groups.
                    comparison_results = _runtime.generate_ratio_comparison_report(
                        results_original_by_hp[hyperparameters_enabled], ratio_results, config=config
                    )  # Compare current ratios against matching baseline.
                    hp_label = (
                        "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
                    )  # Resolve comparison hyperparameter label.
                    for comparison_row in comparison_results:  # Annotate comparison rows by hyperparameter mode.
                        comparison_row["hyperparameter_mode"] = hp_label  # Store active hyperparameter mode.
                    all_comparison_results.extend(comparison_results)  # Preserve comparison output order.
        finally:  # Close shared grid progress even if a classifier evaluation fails
            sample_to_close = locals().get("df_sampled")
            if _data_session is None and isinstance(sample_to_close, _runtime.DiskSyntheticSource):
                sample_to_close.close()
            if prepared_original_splits is not None:
                try:
                    prepared_original_splits.close()
                except OSError as exc:
                    print(f"[MEMORY][WARNING] Run-local split cleanup will be retried at session close: {exc}")
            grid_progress["progress_bar"].close()  # Close the one full-grid progress bar

        feature_analysis_dir = _runtime.save_combined_files_results_to_csv(
            combined_dataset_reference, all_grid_results, config=config
        )  # Save the complete grid using directory identity.
        if all_comparison_results:  # Save all HP modes together so optimized comparisons cannot overwrite defaults
            _runtime.save_combined_files_augmentation_comparison(
                None, None, feature_analysis_dir, config=config, comparison_results=all_comparison_results
            )  # Preserve existing combined comparison filename and metrics

        enable_automl = methods_cfg.get("automl", True)  # Resolve AutoML toggle from stacking methods config
        if enable_automl:  # If AutoML pipeline is enabled
            print(
                f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[DEBUG] AutoML pipeline is ENABLED."
                f" Running AutoML for combined files evaluation dataset.{_runtime.Style.RESET_ALL}"
            )  # Log AutoML execution start
            _runtime.send_telegram_message(
                _runtime.TELEGRAM_BOT,
                [f"Running AutoML pipeline for combined files evaluation dataset: {dataset_name}"],
            )  # Notify Telegram about AutoML pipeline execution
            automl_combined_df, _, _ = _runtime.combine_files_for_combined_evaluation(
                original_files_list, config=config
            )  # Rebuild original combined dataframe only when AutoML is enabled.
            if automl_combined_df is None:  # Skip AutoML when original recombination fails.
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[DEBUG] AutoML skipped because the original combined files"
                    f" dataframe could not be rebuilt.{_runtime.Style.RESET_ALL}"
                )  # Log AutoML skip reason.
            else:  # Run AutoML with the rebuilt dataframe.
                _runtime.run_automl_pipeline(
                    combined_dataset_reference,
                    automl_combined_df,
                    feature_names,
                    data_source_label="Original Combined Files",
                    config=config,
                )  # Run AutoML pipeline using directory identity.
                del automl_combined_df  # Release AutoML combined dataframe after AutoML pipeline returns.
                _runtime.gc.collect()  # Reclaim AutoML combined dataframe memory before cache cleanup.
        else:  # AutoML pipeline is disabled via method toggle
            print(
                f"{_runtime.BackgroundColors.YELLOW}[DEBUG] AutoML pipeline is DISABLED"
                " (stacking.methods.automl=false). Skipping AutoML for combined files evaluation. Enable via config or"
                f" --enable-automl flag.{_runtime.Style.RESET_ALL}"
            )  # Log AutoML skip reason

        try:  # Attempt to remove the cache file now that all combined files evaluation results are safely persisted
            _runtime.remove_cache_file(
                combined_dataset_reference, config
            )  # Remove the directory-based cache once the full combined files evaluation is confirmed complete
        except Exception:  # If cache removal fails for any reason
            pass  # Proceed without failing the run since the CSV output is already written
    except Exception as e:
        print(str(e))
        _runtime.report_stacking_execution_failure(
            "Combined files evaluation failure", e, {"dataset": dataset_name, "execution_mode": "combined_files"}
        )  # Notify before re-raising combined-files evaluation failure
        raise


def orchestrate_all_combinations(
    input_path,
    dataset_name=None,
    config=None,
    *,
    _runtime,
):
    """
    Orchestrate the complete feature/HP/augmentation/classifier grid for separate files evaluation.

    :param input_path: Path containing dataset files to process.
    :param dataset_name: Optional dataset name for logging.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: None
    """

    if config is None:  # If no config provided
        config = _runtime.CONFIG  # Use global CONFIG

    rerun_cached_experiment_count = _runtime.resolve_cached_rerun_count(
        config
    )  # Resolve complete cache-driven rerun count.
    rerun_cached_experiments = rerun_cached_experiment_count > 0  # Resolve cache-driven rerun mode.
    if (
        "experiment_run" not in config.get("stacking", {})
        and rerun_cached_experiments
        and "cached_rerun_iteration" not in config.get("stacking", {})
    ):  # Expand cached reruns only at the outer separate-files boundary.
        max_cached_experiments = _runtime.resolve_max_cached_experiments(
            config
        )  # Resolve optional logical cached-run cap.
        files_to_process = _runtime.determine_files_to_process(  # Resolve files.
            config.get("execution", {}).get("csv_file", None),  # Pass optional configured CSV path.
            input_path,  # Pass requested input path.
            config=config,  # Preserve runtime discovery configuration.
        )  # Finish file discovery.
        target_runs = _runtime.resolve_cached_rerun_target_runs(  # Resolve existing and requested cache runs.
            files_to_process,  # Reconcile every separate-file cache family.
            rerun_cached_experiment_count,  # Include requested rerun generations.
            config=config,  # Preserve runtime cache configuration.
            max_cached_experiments=max_cached_experiments,  # Apply optional logical run cap.
        )  # Finish cache run sequence resolution.
        for rerun_iteration, target_run in enumerate(target_runs, start=1):  # Reconcile every relevant run in order.
            rerun_config = _runtime.copy.deepcopy(
                config
            )  # Isolate rerun iteration metadata without mutating caller config.
            rerun_config.setdefault("stacking", {})[
                "cached_rerun_iteration"
            ] = rerun_iteration  # Store current rerun iteration for logs.
            rerun_config.setdefault("stacking", {})["cached_rerun_total"] = len(
                target_runs
            )  # Store reconciliation total for logs.
            rerun_config.setdefault("stacking", {})["cached_rerun_target_run"] = target_run  # Bind stable target.
            print(  # Report rerun iteration progress.
                f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[RERUN CACHE "
                f"{rerun_iteration}/{len(target_runs)}] Separate files input: {input_path} "
                f"| Destination run: {target_run}{_runtime.Style.RESET_ALL}"
            )  # Finish rerun progress log.
            _runtime.orchestrate_all_combinations(
                input_path, dataset_name=dataset_name, config=rerun_config
            )  # Execute one complete destination rerun.
        if max_cached_experiments is not None:  # Evaluate configured cached-run cap.
            cap_reached = len(target_runs) >= max_cached_experiments  # Detect cap.
            if cap_reached:  # Report cap after safe reconciliation.
                _runtime.emit_cached_rerun_limit_message(
                    len(target_runs), max_cached_experiments
                )  # Emit completion notice.
        return  # Avoid re-entering the same logical grid after cached rerun expansion.

    if (
        "experiment_run" not in config.get("stacking", {}) and not rerun_cached_experiments
    ):  # Expand logical experiments only at the outer separate-files boundary.
        experiment_runs = _runtime.validate_experiment_runs(
            config.get("stacking", {}).get("experiment_runs", 1)
        )  # Resolve total requested runs.
        for experiment_run in range(1, experiment_runs + 1):  # Execute every requested run independently.
            run_config = _runtime.build_experiment_run_config(
                config, experiment_run
            )  # Build isolated run-specific seeds and paths.
            print(
                f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[EXPERIMENT RUN"
                f" {experiment_run}/{experiment_runs}] Separate files input: {input_path}{_runtime.Style.RESET_ALL}"
            )  # Report run-specific separate-files progress.
            _runtime.orchestrate_all_combinations(
                input_path, dataset_name=dataset_name, config=run_config
            )  # Execute one run with run-specific persistence.
        return  # Avoid re-entering the same logical grid after run expansion.

    files_to_process = _runtime.determine_files_to_process(
        config.get("execution", {}).get("csv_file", None), input_path, config=config
    )  # Determine files

    methods_cfg = config.get("stacking", {}).get("methods", {})  # Retrieve method toggles from config
    fs_toggle = methods_cfg.get("feature_selection", True)  # Resolve feature selection toggle from config
    hp_toggle = methods_cfg.get(
        "hyperparameter_optimization", True
    )  # Resolve hyperparameter optimization toggle from config
    da_toggle = methods_cfg.get("augmentation", True)  # Resolve data augmentation toggle from config
    stacking_enabled = methods_cfg.get("stacking", True)  # Resolve stacking classifier toggle
    augmentation_requested = da_toggle and config.get("execution", {}).get(
        "test_data_augmentation", False
    )  # Both existing augmentation toggles must permit ratio modes

    total_files = len(files_to_process)  # Compute total number of files for progress reporting
    base_config = config  # Preserve the caller configuration for per-file rerun destination selection.
    for idx, file in enumerate(files_to_process, start=1):  # Evaluate each file independently
        grid_progress = None  # Initialize shared progress state for safe cleanup
        try:  # Protect individual-file orchestration
            config = base_config  # Reset per-file configuration before optional destination run selection.
            hpo_rows = []
            legacy_models, legacy_params = {}, {}
            hpo_policy = config.get("stacking", {}).get("hpo_artifact_policy", _runtime.HPO_DEFAULT_POLICY)
            if hp_toggle and hpo_policy not in _runtime.HPO_POLICIES:
                raise ValueError("stacking.hpo_artifact_policy must be exact_or_single, exact or legacy_single")
            if (
                hp_toggle
                and hpo_policy in _runtime.HPO_SCOPED_POLICIES
                and not config.get("stacking", {}).get("automl_only", False)
            ):
                hpo_rows = _runtime.read_hpo_rows(file, config)
                if (
                    hpo_rows
                    and config.get("evaluation", {}).get("random_state", 42) == 42
                    and config.get("evaluation", {}).get("test_size", 0.2) == 0.2
                ):
                    if rerun_cached_experiments:
                        raise ValueError(
                            "Cache-driven reruns are not supported with feature-aware HPO; use ordinary resume"
                        )
                    context = _runtime.hpo_active_context(file, config, hpo_rows)
                    if context:
                        config = _runtime.copy.deepcopy(config)
                        stack_cfg = config.setdefault("stacking", {})
                        stack_cfg["results_dir"] = str(
                            _runtime.Path(stack_cfg.get("results_dir", "Stacking")) / ("HPO-v1-" + context)
                        )
                        stack_cfg["hpo_context"] = context
                        print(f"Feature-aware HPO stacking namespace: {stack_cfg['results_dir']}")
                elif hpo_rows:
                    print(
                        "HPO optimized mode skipped for a different stacking split seed or test size; default mode"
                        " remains available"
                    )
                    hpo_rows = []
            elif (
                hp_toggle and hpo_policy == "legacy_single" and not config.get("stacking", {}).get("automl_only", False)
            ):
                legacy_config = _runtime.copy.deepcopy(config)
                legacy_models, legacy_params = _runtime.build_optimized_hyperparameter_models(
                    file, config=legacy_config
                )
                if legacy_models:
                    if rerun_cached_experiments:
                        raise ValueError(
                            "Cache-driven reruns are not supported with legacy HPO transfer; use ordinary resume"
                        )
                    config = legacy_config
                    stack_cfg = config["stacking"]
                    context = _runtime.legacy_context(file, config, stack_cfg["legacy_hpo_sources"])
                    stack_cfg["results_dir"] = str(
                        _runtime.Path(stack_cfg.get("results_dir", "Stacking")) / ("HPO-legacy-" + context)
                    )
                    stack_cfg["hpo_legacy_context"] = context
                    print(f"Legacy HPO stacking namespace: {stack_cfg['results_dir']}")

            if config.get("stacking", {}).get(
                "automl_only", False
            ):  # Bypass the regular separate-file grid in isolated AutoML mode.
                df_original, feature_names = _runtime.load_and_preprocess_dataset(
                    file, None, config=config
                )  # Prepare the sole AutoML dataset input.
                if df_original is not None:  # Run only when preprocessing produced a usable dataset.
                    _runtime.run_automl_pipeline(
                        file, df_original, feature_names, config=config
                    )  # Execute the sole requested pipeline.
                continue  # Prevent artifact discovery, classifier planning, caches, and regular result exports.
            source_rerun_cache = None  # Initialize absent source cache for normal execution.
            ordering_rerun_cache = None  # Initialize absent ordering cache for normal execution.
            destination_rerun_cache = None  # Initialize absent destination cache for normal execution.
            if rerun_cached_experiments:  # Use cache artifacts to select the rerun workload.
                destination_run = _runtime.resolve_cached_rerun_destination_run(
                    file, config=config
                )  # Resolve target run.
                source_rerun_cache, source_runs = _runtime.load_cached_rerun_source_cache(
                    file, config=config
                )  # Load canonical union.
                if not source_rerun_cache:  # Require recoverable source rows before destination work.
                    raise ValueError(  # Fail before destination writes.
                        "No recoverable cached results found for separate-files rerun source union"  # Report source.
                    )  # Abort rerun mode when source cache cannot be recovered.
                if destination_run > 2:  # Use the prior completed generation for later-run F1 scheduling.
                    ordering_run = destination_run - 1  # Resolve the immediate prior rerun generation.
                    ordering_config = _runtime.build_experiment_run_config(
                        config, ordering_run
                    )  # Build ordering-run config.
                    prior_rerun_cache = _runtime.load_cache_results(  # Load prior-run F1 metadata.
                        file,  # Pass separate-file cache reference.
                        config=ordering_config,  # Use previous-run cache paths.
                        notify_discovery=True,  # Preserve cache discovery logging.
                    )  # Finish ordering cache load.
                    ordering_rerun_cache = prior_rerun_cache or None  # Use union ordering when prior run is absent.
                config = _runtime.build_experiment_run_config(
                    config, destination_run
                )  # Switch all execution and persistence to the new destination run.
                destination_rerun_cache = _runtime.load_cache_results(
                    file, config=config, notify_discovery=True
                )  # Load destination rows for membership suppression.
                rerun_iteration = config.get("stacking", {}).get(
                    "cached_rerun_iteration", 1
                )  # Read current rerun iteration for logs.
                rerun_total = config.get("stacking", {}).get(
                    "cached_rerun_total", rerun_cached_experiment_count
                )  # Read requested rerun total for logs.
                # Finish rerun mode notification text.  # Build cache-driven rerun mode notification.
                telegram_message = (
                    f"[SEPARATE_FILES][RERUN CACHE {rerun_iteration}/{rerun_total}] Source runs {source_runs} ->"
                    f" destination run {destination_run} | file: {_runtime.os.path.basename(file)}"
                )
                print(  # Log cache-driven run selection.
                    f"{_runtime.BackgroundColors.GREEN}[RERUN CACHE {rerun_iteration}/{rerun_total}] Separate files"
                    f" source runs {_runtime.BackgroundColors.CYAN}{source_runs}{_runtime.BackgroundColors.GREEN} ->"
                    " destination run"
                    f" {_runtime.BackgroundColors.CYAN}{destination_run}{_runtime.BackgroundColors.GREEN} for"
                    f" {_runtime.BackgroundColors.CYAN}{file}{_runtime.Style.RESET_ALL}"
                )  # Finish rerun selection log.
                _runtime.send_telegram_message(  # Notify Telegram about cache-driven rerun mode.
                    _runtime.TELEGRAM_BOT, [telegram_message]  # Pass configured bot.  # Send rerun run mapping.
                )  # Finish rerun mode notification.
            artifacts = _runtime.locate_and_verify_artifacts(
                file, config=config
            )  # Locate feature, HP, and augmentation artifacts
            ga_sel = (
                artifacts.get("ga") if fs_toggle else None
            )  # Use GA artifact only when feature selection is enabled
            pca_n = (
                artifacts.get("pca") if fs_toggle else None
            )  # Use PCA artifact only when feature selection is enabled
            rfe_sel = (
                artifacts.get("rfe") if fs_toggle else None
            )  # Use RFE artifact only when feature selection is enabled
            extra_trees_sel = (
                artifacts.get("extra_trees") if fs_toggle else None
            )  # Use Extra Trees artifact only when feature selection is enabled

            df_original, feature_names = _runtime.load_and_preprocess_dataset(
                file, None, config=config
            )  # Load the original dataset once for every grid slice
            if df_original is None:  # Skip files that cannot be loaded
                continue  # Move to the next file
            model_recovery_enabled = config.get("stacking", {}).get("model_recovery", False)  # Read recovery state.
            if model_recovery_enabled:  # Run historical model recovery only when explicitly enabled.
                recovery_runs = (  # Restrict recovery to caches used by this loaded separate-file population.
                    _runtime.discover_cache_artifact_run_numbers(file, config=config)
                    if rerun_cached_experiments
                    else [_runtime.get_current_experiment_run(config)]
                )
                _runtime.recover_loaded_cache_model_metrics(  # Reuse normal data before grid evaluation.
                    file, df_original, [file], None, config, recovery_runs
                )
            if rerun_cached_experiments and model_recovery_enabled:  # Refresh views after enabled maintenance.
                source_rerun_cache, source_runs = _runtime.load_cached_rerun_source_cache(
                    file, config=config
                )  # Synchronize the source union without another dataset load.
                if destination_run > 2:  # Refresh prior-run ordering metadata when that generation is active.
                    ordering_config = _runtime.build_experiment_run_config(
                        config, destination_run - 1
                    )  # Resolve the established ordering run.
                    ordering_rerun_cache = (
                        _runtime.load_cache_results(file, config=ordering_config, notify_discovery=False) or None
                    )  # Synchronize ordering rows after recovery.
                destination_rerun_cache = _runtime.load_cache_results(
                    file, config=config, notify_discovery=False
                )  # Synchronize destination membership rows after recovery.
            ga_sel, rfe_sel, extra_trees_sel = _runtime.sanitize_and_verify_feature_selections(
                ga_sel, rfe_sel, extra_trees_sel, feature_names, config=config
            )  # Normalize artifacts before grid counting so the denominator matches assembled feature modes

            default_models = _runtime.get_models(
                config=config
            )  # Create an untouched default/current parameter model map
            hp_runs: list[Any] = [(False, default_models, {})]
            # Use the independently audited PCA specification, not the baseline test-ranked PCA reader.
            if (
                hpo_rows
                and config.get("stacking", {}).get("hpo_context")
                and fs_toggle
                and config.get("stacking", {}).get("feature_sets_config", {}).get("use_pca", True)
            ):
                audited_count = _runtime.audited_pca_count(
                    file, df_original, feature_names, hpo_rows, config, default_models
                )
                if audited_count is not None and fs_toggle:
                    pca_n = audited_count
            augmentation_ratios = (
                config.get("stacking", {}).get("augmentation_ratios", [0.25, 0.50, 0.75, 1.00])
                if augmentation_requested and artifacts.get("augmented_file")
                else []
            )
            feature_mode_names = _runtime.list_grid_feature_modes(
                ga_sel, pca_n, rfe_sel, extra_trees_sel, feature_names, config=config
            )
            if (hpo_rows and config.get("stacking", {}).get("hpo_context")) or legacy_models:
                descriptors = _runtime.build_feature_process_metadata(
                    feature_names, ga_sel, pca_n, rfe_sel, extra_trees_sel
                )
                explicit = config.get("stacking", {}).get("feature_sets_config", {}).get("explicit_features", [])
                lookup = {_runtime.sanitize_feature_name(name): name for name in feature_names}
                descriptors["Explicit Features"] = {
                    "feature_names": list(
                        dict.fromkeys(
                            lookup[_runtime.sanitize_feature_name(name)]
                            for name in explicit
                            if _runtime.sanitize_feature_name(name) in lookup
                        )
                    )
                }
                feature_map = {mode: descriptors[mode]["feature_names"] for mode in feature_mode_names}
            if hp_toggle and hpo_rows and config.get("stacking", {}).get("hpo_context"):
                scoped_models, scoped_params, scoped_timing, scoped_ids = _runtime.select_scoped_rows(
                    file, df_original, feature_names, feature_map, hpo_rows, config, default_models
                )
                if scoped_models:
                    config["stacking"]["hpo_runtime_by_feature"] = scoped_timing
                    config["stacking"]["hpo_ids_by_feature"] = scoped_ids
                    config["stacking"]["hpo_sources_by_feature"] = _runtime.parameter_sources(scoped_ids, hpo_rows)
                    hp_runs.append((True, {_runtime.HPO_SCOPED: scoped_models}, {_runtime.HPO_SCOPED: scoped_params}))
                else:
                    print("HPO: no compatible optimized feature/classifier rows; default experiments only")
            elif legacy_models:
                scoped_models, scoped_params, scoped_timing, scoped_sources = _runtime.scope_legacy_models(
                    feature_map, legacy_models, legacy_params, config["stacking"]["legacy_hpo_sources"]
                )
                if scoped_models:
                    config["stacking"]["hpo_runtime_by_feature"] = scoped_timing
                    config["stacking"]["hpo_sources_by_feature"] = scoped_sources
                    hp_runs.append((True, {_runtime.HPO_SCOPED: scoped_models}, {_runtime.HPO_SCOPED: scoped_params}))

            canonical_evaluation_plan = _runtime.build_evaluation_plan(
                hp_runs, [None] + list(augmentation_ratios), feature_mode_names, stacking_enabled
            )  # Build the exact default-first, original-first full-grid order before runtime filtering.
            canonical_evaluation_plan = _runtime.retain_stacking_classifier_plan(
                canonical_evaluation_plan, config.get("stacking", {}).get("stacking_only", False)
            )  # Remove individual classifiers before scheduling isolated stacking work.
            only_rules = tuple(
                config.get("stacking", {}).get("compiled_only_combinations", ())
            )  # Read compiled allowlist rules for this generated plan.
            only_source = config.get("stacking", {}).get(
                "only_combinations_source", "Default"
            )  # Read resolved allowlist source.
            canonical_evaluation_plan, only_summary = _runtime.apply_only_combination_rules(
                canonical_evaluation_plan, only_rules, only_source
            )  # Retain only explicitly selected combinations before applying exclusions.
            if only_rules:  # Report active allowlist selection without flooding logs with every excluded combination.
                print(_runtime.format_only_summary_line(only_summary))  # Emit generated, selected, and excluded totals.
                for rule_index, count in enumerate(
                    only_summary.get("rule_match_counts", []), start=1
                ):  # Warn about allowlist rules that select no generated work.
                    if count == 0:  # Surface misspelled or unavailable logical combinations.
                        print(
                            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Only rule matched no generated combinations:"
                            f" {only_rules[rule_index - 1].canonical}{_runtime.Style.RESET_ALL}"
                        )  # Emit the unmatched allowlist rule.
            skip_rules = tuple(
                config.get("stacking", {}).get("compiled_skip_combinations", ())
            )  # Read compiled skip rules for this generated plan.
            skip_source = config.get("stacking", {}).get(
                "skip_combinations_source", "Default"
            )  # Read resolved skip-rule source.
            evaluation_plan, skip_summary = _runtime.apply_skip_combination_rules(
                canonical_evaluation_plan, skip_rules, skip_source, _runtime.get_current_experiment_run(config)
            )  # Apply configured runtime skip rules before cache partitioning.
            feature_mode_names = list(
                dict.fromkeys(item[0] for item in evaluation_plan)
            )  # Keep only feature sets with eligible work.
            feature_metadata_by_name = _runtime.build_feature_process_metadata(
                feature_names, ga_sel, pca_n, rfe_sel, extra_trees_sel
            )  # Build small feature descriptors for cache-aware plan reporting and rerun filtering.
            if rerun_cached_experiments:  # Replace normal pending work with cache-driven rerun work.
                source_tasks = _runtime.build_feature_process_plan(
                    evaluation_plan,
                    feature_metadata_by_name,
                    len(df_original),
                    file,
                    "separate_files",
                    _runtime.get_current_experiment_run(config),
                    skip_summary["global_ids"],
                    skip_summary["canonical_total"],
                )  # Build generated task identities for source-cache matching.
                evaluation_plan, skip_summary = (
                    _runtime.build_cached_rerun_evaluation_plan(  # Select source-cached work.
                        evaluation_plan,  # Pass current generated combinations.
                        source_rerun_cache or {},  # Pass source cache rows.
                        source_tasks,  # Pass current task identities.
                        None,  # Pass separate-files attack scope.
                        require_all=False,  # Allow union rows absent from the prior target run.
                        ordering_cache=ordering_rerun_cache,  # Pass previous-run ordering rows.
                        destination_cache=destination_rerun_cache,  # Pass destination rows already complete.
                    )
                )  # Finish cache-driven rerun plan.
                feature_mode_names = list(
                    dict.fromkeys(item[0] for item in evaluation_plan)
                )  # Rebuild active feature sets from the cache-driven plan.
                print(
                    f"{_runtime.BackgroundColors.GREEN}[RERUN CACHE {rerun_iteration}/{rerun_total}] Destination run"
                    f" {_runtime.BackgroundColors.CYAN}{destination_run}{_runtime.BackgroundColors.GREEN} selected"
                    f" {_runtime.BackgroundColors.CYAN}{len(evaluation_plan)}{_runtime.BackgroundColors.GREEN} cached"
                    " compatible separate-files combination(s), ordered by descending cached"
                    f" F1.{_runtime.Style.RESET_ALL}"
                )  # Log rerun workload size and ordering.
                _runtime.send_telegram_message(
                    _runtime.TELEGRAM_BOT,
                    [
                        f"[SEPARATE_FILES][RERUN CACHE {rerun_iteration}/{rerun_total}] Destination run"
                        f" {destination_run} selected {len(evaluation_plan)} cached compatible combination(s), ordered"
                        " by descending cached F1"
                    ],
                )  # Notify Telegram about rerun workload size.
            for skipped_record in skip_summary.get(
                "skipped_combinations", []
            ):  # Log each unique skipped combination once.
                print(skipped_record["line"])  # Emit skipped-combination details after rule evaluation.
            for match_line in _runtime.format_skip_rule_match_lines(
                skip_summary
            ):  # Log per-rule aggregate match counts.
                print(match_line)  # Emit deterministic per-rule count line.
            for rule_index, count in enumerate(
                skip_summary.get("rule_match_counts", []), start=1
            ):  # Warn on valid rules with no generated-plan matches.
                if count == 0:  # Report no-match rules without aborting.
                    print(
                        f"{_runtime.BackgroundColors.YELLOW}[WARNING] Skip rule matched no generated combinations:"
                        f" {skip_rules[rule_index - 1].canonical}{_runtime.Style.RESET_ALL}"
                    )  # Emit no-match warning.
            print(_runtime.format_skip_summary_line(skip_summary))  # Log pre-cache aggregate skip summary.
            if (
                not evaluation_plan
            ):  # Exit this file successfully when every generated combination was intentionally skipped.
                if (
                    only_rules and only_summary["selected"] == 0
                ):  # Distinguish an empty allowlist selection from skip-rule exclusions.
                    _runtime.send_telegram_message(
                        _runtime.TELEGRAM_BOT,
                        [
                            f"[SEPARATE_FILES] No combinations matched only-combination rules | Rules={len(only_rules)}"
                            " | Eligible=0"
                        ],
                    )  # Send concise empty-selection summary.
                    del df_original  # Release the loaded dataset before continuing.
                    _runtime.gc.collect()  # Reclaim dataset memory after empty allowlist selection.
                    continue  # Move to the next file without cache or model work.
                skip_rule_count = len(
                    config.get("stacking", {}).get("compiled_skip_combinations", ())
                )  # Count resolved skip rules for Telegram.
                _runtime.send_telegram_message(
                    _runtime.TELEGRAM_BOT,
                    [
                        f"[SEPARATE_FILES] All combinations skipped | Rules={skip_rule_count} |"
                        f" Skipped={skip_summary['skipped']} | Eligible=0"
                    ],
                )  # Send concise all-skipped summary.
                del df_original  # Release already-loaded dataset before continuing to next file.
                _runtime.gc.collect()  # Reclaim dataset memory after intentional all-skipped exit.
                continue  # Move to next file without cache recovery, matrices, workers, or result writes.
            publish_runtime_plan(_runtime, file, config, evaluation_plan, skip_summary, "separate_files", None)
            metric_sort_active = not rerun_cached_experiments and resolve_policy(config).enabled
            if metric_sort_active:
                orchestration_cache = _runtime.load_cache_results(file, config=config, notify_discovery=False)
                evaluation_plan = _runtime.order_sequential_tasks_by_metrics(
                    evaluation_plan,
                    feature_metadata_by_name,
                    len(df_original),
                    orchestration_cache,
                    {"config": config, "file": file, "execution_mode": "separate_files", "attack_types_combined": None},
                    skip_summary,
                )
            total_steps = len(evaluation_plan)  # Use the ordered runtime plan as the exact full-grid denominator
            grid_progress = _runtime.create_grid_progress(
                total_steps, f"{_runtime.os.path.basename(file)} Grid"
            )  # Share one counter across every HP and augmentation mode
            grid_progress["evaluation_plan"] = (
                evaluation_plan  # Reuse the authoritative plan in every evaluation section sharing this progress bar
            )
            all_grid_results = []  # Accumulate every grid result for one consolidated export
            all_comparison_results = []  # Accumulate augmentation comparisons across both HP modes
            if not metric_sort_active:
                orchestration_cache = _runtime.load_cache_results(
                    file, config=config, notify_discovery=False
                )  # Recover cache identities before any sequential augmentation load.
            cache_tasks = (
                _runtime.build_feature_process_plan(
                    evaluation_plan,
                    feature_metadata_by_name,
                    len(df_original),
                    file,
                    "separate_files",
                    _runtime.get_current_experiment_run(config),
                    skip_summary["global_ids"],
                    skip_summary["canonical_total"],
                )
                if all(name in feature_metadata_by_name for name in feature_mode_names)
                else []
            )  # Build complete validation descriptors only when every active feature mode is known.
            fully_cached_ratios = _runtime.resolve_fully_cached_ratios(
                cache_tasks, orchestration_cache, None
            )  # Skip source loading only when the normal provenance policy accepts every ratio task.
            if cache_tasks:  # Use cache-aware grouping only for feature modes with compact descriptors.
                tasks = cache_tasks  # Reuse the same validated descriptors for plan reporting.
                cached_results, pending_by_feature = _runtime.partition_evaluation_plan_by_cache(
                    tasks, orchestration_cache, feature_mode_names, None
                )  # Reuse existing cache matching before plan reporting
                pending_header_tasks = [
                    task for queue_tasks in pending_by_feature.values() for task in queue_tasks
                ]  # Read only cache-miss tasks for startup ETA.
                if pending_header_tasks:  # Avoid unnecessary historical cache reads for an already completed plan.
                    _runtime.annotate_previous_run_durations(
                        pending_header_tasks, file, config, None, orchestration_cache
                    )  # Resolve trusted earlier-run durations before logging the separate-file plan.
                print(
                    _runtime.format_skip_summary_line(
                        skip_summary,
                        len(cached_results),
                        sum(len(queue_tasks) for queue_tasks in pending_by_feature.values()),
                    )
                )  # Log cache-aware skip and plan totals.
                _runtime.print_dataset_evaluation_header(
                    "Original",
                    evaluation_plan,
                    "separate_files",
                    None,
                    cached_results=cached_results,
                    pending_by_feature=pending_by_feature,
                    skip_summary=skip_summary,
                )  # Print cache-aware recovered and pending plan blocks
            else:
                _runtime.print_dataset_evaluation_header(
                    "Original", evaluation_plan, "separate_files", None, skip_summary=skip_summary
                )  # Preserve skip-aware plan reporting without compact descriptors.
            grid_progress["plan_printed"] = True  # Prevent nested evaluation calls from reprinting the full grid plan

            print(
                f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}Orchestrating full grid:"
                f" file=[{idx}/{total_files}] {file}, combinations={total_steps}{_runtime.Style.RESET_ALL}"
            )  # Log exact generated grid size

            results_original_by_hp: dict[Any, Any] = (
                {}
            )  # Retain each baseline result mapping for later ratio comparison.
            ratio_results_by_hp: dict[Any, Any] = {
                enabled: {} for enabled, _, _ in hp_runs
            }  # Retain ratio results by hyperparameter mode for comparison export.
            active_ratio = (
                None  # Track one sequential augmented ratio across every compatible feature and hyperparameter group.
            )
            df_sampled = None  # Retain only current ratio sample until its final canonical group completes.
            for feature_mode_name, hyperparameters_enabled, augmentation_ratio in dict.fromkeys(
                (item[0], item[1], item[2]) for item in evaluation_plan
            ):  # Execute canonical feature, hyperparameter, and ratio groups.
                _, base_models, hp_params_map = next(
                    run for run in hp_runs if run[0] == hyperparameters_enabled
                )  # Resolve models belonging to current canonical slice.
                base_models = _runtime.models_for_feature(base_models, feature_mode_name)
                hp_params_map = _runtime.models_for_feature(hp_params_map, feature_mode_name)
                group_models, _, planned_classifier_names = _runtime.filter_models_for_plan_group(
                    base_models, evaluation_plan, feature_mode_name, hyperparameters_enabled, augmentation_ratio
                )  # Restrict current group to eligible classifiers.
                if metric_sort_active and "StackingClassifier" in planned_classifier_names:
                    group_models = preserve_model_order(base_models, group_models)
                if (
                    hyperparameters_enabled
                    and config.get("stacking", {}).get("hpo_sources_by_feature")
                    and "StackingClassifier" in planned_classifier_names
                ):
                    # The evaluator filters individual tasks itself; preserve all validated ensemble members.
                    group_models = base_models
                hp_label = (
                    "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
                )  # Build explicit active HP label
                _runtime.send_telegram_message(
                    _runtime.TELEGRAM_BOT,
                    [f"[SEPARATE_FILES] Starting {hp_label} grid | file: {_runtime.os.path.basename(file)}"],
                )  # Announce active HP grid
                if augmentation_ratio is None:  # Execute original-data slice without touching augmented contents.
                    results_original = _runtime.evaluate_on_dataset(
                        file,
                        df_original,
                        feature_names,
                        ga_sel,
                        pca_n,
                        rfe_sel,
                        group_models,
                        data_source_label="Original",
                        hyperparams_map=hp_params_map,
                        experiment_id=_runtime.generate_experiment_id(file, "original_only"),
                        experiment_mode="original_only",
                        augmentation_ratio=None,
                        execution_mode_str="separate_files",
                        attack_types_combined=None,
                        config=config,
                        hyperparameters_enabled=hyperparameters_enabled,
                        grid_progress=grid_progress,
                        feature_mode_name=feature_mode_name,
                        extra_trees_selected_features=extra_trees_sel,
                        planned_classifier_names=planned_classifier_names,
                    )  # Evaluate current canonical original feature group.
                    original_list = list(
                        results_original.values()
                    )  # Convert baseline results for annotation and export.
                    _runtime.annotate_results_with_combination_flags(
                        original_list, fs_toggle, hyperparameters_enabled, False
                    )  # Mark baseline grid dimensions.
                    all_grid_results.extend(original_list)  # Preserve canonical baseline row order.
                    results_original_by_hp.setdefault(hyperparameters_enabled, {}).update(
                        results_original
                    )  # Accumulate every feature baseline for comparisons.
                    continue  # Advance to next canonical slice.

                if (
                    augmentation_ratio in fully_cached_ratios
                ):  # Recover complete ratio group without loading augmented contents.
                    cached_group_results: dict[Any, Any] = {}  # Accumulate current canonical cached feature group.
                    current_combination = grid_progress[
                        "current_combination"
                    ]  # Read next canonical global progress index.
                    classifiers = [
                        item[3]
                        for item in evaluation_plan
                        if item[0] == feature_mode_name
                        and item[1] == hyperparameters_enabled
                        and item[2] == augmentation_ratio
                    ]  # Preserve classifier order from canonical plan.
                    for classifier_name in classifiers:  # Recover every cached classifier in current canonical group.
                        recovered, current_combination = _runtime.recover_cached_individual_classifier_result(
                            orchestration_cache,
                            "separate_files",
                            f"TrainingAugmented@{int(augmentation_ratio * 100)}%",
                            "original_training_augmented_training",
                            augmentation_ratio,
                            None,
                            feature_mode_name,
                            classifier_name,
                            cached_group_results,
                            current_combination,
                            total_steps,
                            grid_progress["progress_bar"],
                            hyperparameters_enabled=hyperparameters_enabled,
                        )  # Reuse production cache recovery, progress, and notification flow.
                        if not recovered:  # Reject cache drift after complete-ratio preflight.
                            raise RuntimeError(
                                f"Fully cached ratio {augmentation_ratio} lost combination {feature_mode_name} /"
                                f" {classifier_name}"
                            )  # Preserve cache and plan consistency.
                    grid_progress["current_combination"] = (
                        current_combination  # Advance shared progress after cached group recovery.
                    )
                    cached_group_list = list(
                        cached_group_results.values()
                    )  # Preserve canonical classifier insertion order.
                    all_grid_results.extend(cached_group_list)  # Preserve cached results in canonical export order.
                    ratio_results_by_hp[hyperparameters_enabled].setdefault(augmentation_ratio, {}).update(
                        cached_group_results
                    )  # Retain cached group for comparison export.
                    continue  # Advance without opening current ratio data.

                if (
                    active_ratio != augmentation_ratio
                ):  # Load and sample only when canonical execution enters new ratio.
                    if df_sampled is not None:  # Release completed prior-ratio sample before next ratio load.
                        del df_sampled  # Drop prior-ratio DataFrame reference.
                        _runtime.gc.collect()  # Reclaim prior-ratio memory before loading next source.
                        df_sampled = None  # Restore empty lifecycle state before current ratio construction.
                    df_augmented = _runtime.load_and_validate_augmented_data(
                        file, df_original, config=config
                    )  # Load augmented contents once for current ratio group.
                    if df_augmented is None:  # Skip current ratio when augmented loading or validation fails.
                        active_ratio = augmentation_ratio  # Prevent repeated failed reloads within same ratio group.
                        continue  # Advance without retaining augmented data.
                    # Retain every cleaned synthetic row for class-proportional selection after the original split.
                    df_sampled = df_augmented
                    del df_augmented  # Drop the duplicate reference while the selection source remains available.
                    active_ratio = augmentation_ratio  # Record reusable current ratio identity.
                if df_sampled is None or df_sampled.empty:  # Skip ratios producing no augmented test rows.
                    continue  # Advance to next canonical slice.
                results_ratio = _runtime.evaluate_on_dataset(
                    file,
                    df_original,
                    feature_names,
                    ga_sel,
                    pca_n,
                    rfe_sel,
                    group_models,
                    data_source_label=f"TrainingAugmented@{int(augmentation_ratio * 100)}%",
                    hyperparams_map=hp_params_map,
                    experiment_id=_runtime.generate_experiment_id(
                        file, "original_training_augmented_training", augmentation_ratio
                    ),
                    experiment_mode="original_training_augmented_training",
                    augmentation_ratio=augmentation_ratio,
                    execution_mode_str="separate_files",
                    attack_types_combined=None,
                    df_augmented_for_training=df_sampled,
                    config=config,
                    hyperparameters_enabled=hyperparameters_enabled,
                    grid_progress=grid_progress,
                    feature_mode_name=feature_mode_name,
                    extra_trees_selected_features=extra_trees_sel,
                    planned_classifier_names=planned_classifier_names,
                )  # Train current canonical feature group with synthetic rows and fixed original test data.
                ratio_list = list(results_ratio.values())  # Convert current ratio results for annotation and export.
                _runtime.annotate_results_with_combination_flags(
                    ratio_list, fs_toggle, hyperparameters_enabled, True
                )  # Mark active grid dimensions.
                all_grid_results.extend(ratio_list)  # Preserve canonical augmented row order.
                ratio_results_by_hp[hyperparameters_enabled].setdefault(augmentation_ratio, {}).update(
                    results_ratio
                )  # Accumulate every feature result under matching ratio and hyperparameter mode.

            if df_sampled is not None:  # Release final ratio sample after its last canonical group.
                del df_sampled  # Drop final augmented sample reference.
                _runtime.gc.collect()  # Reclaim final ratio memory before comparison generation.

            for (
                hyperparameters_enabled,
                _,
                _,
            ) in hp_runs:  # Generate comparison rows in established hyperparameter order.
                ratio_results = ratio_results_by_hp[
                    hyperparameters_enabled
                ]  # Resolve ratios belonging to current hyperparameter mode.
                if (
                    ratio_results and hyperparameters_enabled in results_original_by_hp
                ):  # Compare only complete baseline and ratio groups.
                    comparison_results = _runtime.generate_ratio_comparison_report(
                        results_original_by_hp[hyperparameters_enabled], ratio_results, config=config
                    )  # Compare ratios against matching baseline.
                    hp_label = (
                        "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"
                    )  # Resolve comparison hyperparameter label.
                    for comparison_row in comparison_results:  # Annotate comparison rows by hyperparameter mode.
                        comparison_row["hyperparameter_mode"] = hp_label  # Store explicit hyperparameter mode.
                    all_comparison_results.extend(comparison_results)  # Preserve comparison output order.

            _runtime.save_stacking_results(
                file, all_grid_results, config=config
            )  # Save the complete default-first grid once so later modes cannot overwrite earlier rows
            if (
                all_comparison_results
            ):  # Save all HP modes together so optimized comparisons cannot overwrite default comparisons
                _runtime.save_augmentation_comparison_results(
                    file, all_comparison_results, config=config
                )  # Preserve the existing comparison filename and metrics
            _runtime.remove_cache_file(
                file, config=config
            )  # Remove resume cache only after the complete grid is safely exported
            del df_original  # Release original dataset after complete file grid
            _runtime.gc.collect()  # Reclaim dataset memory
        except Exception as e:  # If per-file orchestration fails
            print(
                f"{_runtime.BackgroundColors.RED}Orchestration failed for file {file}: {e}{_runtime.Style.RESET_ALL}"
            )  # Error
            _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception
            continue  # Continue with next file
        finally:  # Always close the shared grid progress bar
            if grid_progress is not None:  # Verify progress state was created
                grid_progress["progress_bar"].close()  # Close the one full-grid progress bar
            config = base_config  # Restore caller configuration before the next file.


def process_combined_files_augmentation_testing(
    reference_file,
    original_files_list,
    combined_files_df,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    base_models,
    hp_params_map,
    attack_types_list,
    results_original,
    augmentation_ratios,
    total_steps,
    feature_analysis_dir,
    dataset_name,
    config=None,
    extra_trees_selected_features=None,
    *,
    _runtime,
):
    """
    Process combined files evaluation augmented data with ratio-based experiments.

    :param reference_file: Reference file path for feature metadata
    :param original_files_list: List of original file paths
    :param combined_files_df: Combined files evaluation DataFrame
    :param feature_names: List of feature column names
    :param ga_selected_features: GA selected features
    :param pca_n_components: Number of PCA components
    :param rfe_selected_features: RFE selected features
    :param extra_trees_selected_features: Extra Trees selected features
    :param base_models: Dictionary of base models
    :param hp_params_map: Hyperparameters mapping
    :param attack_types_list: List of unique attack type labels
    :param results_original: Results from original data evaluation
    :param augmentation_ratios: List of augmentation ratios to evaluate
    :param total_steps: Total number of evaluation steps for progress display
    :param feature_analysis_dir: Path to Feature_Analysis directory
    :param dataset_name: Name of the dataset being processed
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Processing combined files evaluation augmented"
            f" data...{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message
        combined_dataset_identity = _runtime.resolve_combined_files_dataset_identity(
            original_files_list
        )  # Resolve canonical combined directory identity.
        combined_dataset_reference = combined_dataset_identity.rstrip(
            "/"
        )  # Use directory path text without trailing separator for path APIs.

        _runtime.generate_augmentation_tsne_visualization(
            combined_dataset_reference,
            combined_files_df,
            None,
            None,
            "original_only",
            config=config,  # Use directory identity for combined visualization.
        )  # Generate t-SNE visualization for original combined files evaluation data only

        combined_augmented_df = _runtime.load_and_combine_augmented_combined_files(
            original_files_list, config=config
        )  # Load and combine augmented files into a single DataFrame

        if combined_augmented_df is None:  # If loading or combining augmented files failed
            return  # Exit function early as signaled by the loading function

        _runtime.print_combined_files_augmentation_header(
            augmentation_ratios
        )  # Print the section header for ratio-based combined files evaluation augmentation experiments
        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT,
            f"[COMBINED_FILES] Starting ratio-based augmentation experiments | Dataset: {dataset_name} | Ratios:"
            f" {', '.join(f'{int(r * 100)}%' for r in augmentation_ratios)}",
        )  # Send only the augmentation-stage transition after the startup configuration

        all_ratio_results = {}  # Dictionary to store results for each ratio: {ratio: results_dict}

        for ratio_idx, ratio in enumerate(augmentation_ratios, start=1):  # Iterate over each augmentation ratio
            results_ratio = _runtime.run_combined_files_augmentation_ratio_experiment(
                combined_dataset_reference,
                combined_files_df,
                combined_augmented_df,
                feature_names,  # Use directory identity for ratio evaluation.
                ga_selected_features,
                pca_n_components,
                rfe_selected_features,
                extra_trees_selected_features,
                base_models,
                hp_params_map,
                attack_types_list,
                ratio,
                ratio_idx,
                total_steps,
                dataset_name,
                config=config,
            )  # Run evaluation for this ratio and retrieve results or None if sampling failed
            if results_ratio is None:  # If this ratio experiment failed at the sampling stage
                continue  # Skip to the next ratio
            all_ratio_results[ratio] = results_ratio  # Store the results for this ratio

        del combined_augmented_df  # Release combined augmented dataframe to free memory after all ratio experiments
        _runtime.gc.collect()  # Force garbage collection to reclaim memory from augmented data

        _runtime.save_combined_files_augmentation_comparison(
            results_original, all_ratio_results, feature_analysis_dir, config=config
        )  # Generate comparison report and save results to CSV
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_combined_files_augmentation_ratio_experiment(
    reference_file,
    combined_files_df,
    combined_augmented_df,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    extra_trees_selected_features,
    base_models,
    hp_params_map,
    attack_types_list,
    ratio,
    ratio_idx,
    total_steps,
    dataset_name,
    config=None,
    *,
    _runtime,
):
    """
    Runs a single ratio-based augmentation experiment for combined files evaluation and returns the results.

    :param reference_file: Reference file path used for t-SNE visualization and experiment ID generation
    :param combined_files_df: Combined original combined files evaluation DataFrame with all attack types
    :param combined_augmented_df: Combined augmented DataFrame used as the augmentation source
    :param feature_names: List of feature column names for the dataset
    :param ga_selected_features: List of features selected by the genetic algorithm
    :param pca_n_components: Number of PCA components or None if PCA is disabled
    :param rfe_selected_features: List of features selected by RFE or None if disabled
    :param extra_trees_selected_features: List of features selected by Extra Trees or None if disabled
    :param base_models: Dictionary mapping model names to model objects
    :param hp_params_map: Dictionary mapping model names to hyperparameter dicts
    :param attack_types_list: List of unique attack type labels for combined files evaluation
    :param ratio: Augmentation ratio float between 0 and 1
    :param ratio_idx: 1-based index of this ratio in the augmentation schedule
    :param total_steps: Total number of evaluation steps for progress display
    :param dataset_name: Name of the dataset for Telegram notification messages
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Results dictionary from evaluate_on_dataset, or None if sampling failed
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        ratio_pct = int(ratio * 100)  # Convert ratio float to integer percentage for display

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[{ratio_idx + 1}/{total_steps}]"
            f" Evaluating with {ratio_pct}% augmented data (Combined Files Evaluation){_runtime.Style.RESET_ALL}"
        )  # Print experiment step progress for this ratio

        df_sampled = _runtime.sample_augmented_by_ratio(
            combined_augmented_df, combined_files_df, ratio, config=config
        )  # Sample augmented data proportionally to the requested ratio

        if df_sampled is None:  # If sampling failed for this ratio
            print(
                f"{_runtime.BackgroundColors.YELLOW}Failed to sample augmented data at ratio {ratio_pct}%."
                f" Skipping.{_runtime.Style.RESET_ALL}"
            )  # Print warning about sampling failure
            return None  # Signal caller to skip this ratio

        data_source_label = (  # Build data source label for result traceability.
            f"TrainingAugmented@{ratio_pct}%_CombinedFiles"
        )
        experiment_id = _runtime.generate_experiment_id(
            reference_file, "combined_files_original_training_augmented_training", ratio
        )  # Generate unique experiment ID for this run.

        print(  # Report the synthetic training candidate cardinality.
            f"{_runtime.BackgroundColors.GREEN}Sampled synthetic training dataset:"
            f" {_runtime.BackgroundColors.CYAN}{len(df_sampled)} samples at {ratio_pct}%"
            f" ratio{_runtime.Style.RESET_ALL}"
        )  # Print sampled synthetic training candidate size for transparency.

        _runtime.generate_augmentation_tsne_visualization(
            reference_file, combined_files_df, df_sampled, ratio, "original_training_augmented_training", config=config
        )  # Generate t-SNE visualization comparing original and augmented distributions

        results_ratio = _runtime.evaluate_on_dataset(
            reference_file,
            combined_files_df,
            feature_names,
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            base_models,
            data_source_label=data_source_label,
            hyperparams_map=hp_params_map,
            experiment_id=experiment_id,
            experiment_mode="original_training_augmented_training",
            augmentation_ratio=ratio,
            execution_mode_str="combined_files",
            attack_types_combined=attack_types_list,
            df_augmented_for_training=df_sampled,
            config=config,
            extra_trees_selected_features=extra_trees_selected_features,
        )  # Train fresh classifiers with synthetic rows and evaluate fixed original held-out rows.

        return results_ratio  # Return evaluation results for this ratio
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def execute_original_combined_files_evaluation(
    files_to_process,
    ga_sel,
    pca_n,
    rfe_sel,
    extra_trees_sel,
    base_models,
    hp_params_map,
    hyperparameters_enabled,
    feature_selection_enabled,
    suffix,
    config,
    *,
    _runtime,
):
    """
    Combine files for combined files evaluation, evaluate the original-only dataset, annotate results, and persist them
    to disk.

    :param files_to_process: List of dataset CSV file paths to combine.
    :param ga_sel: GA-selected feature list or None when feature selection is disabled.
    :param pca_n: Number of PCA components or None when PCA is disabled.
    :param rfe_sel: RFE-selected feature list or None when feature selection is disabled.
    :param base_models: Dictionary mapping model names to model instances.
    :param hp_params_map: Hyperparameter mapping applied when hyperparameters are enabled.
    :param hyperparameters_enabled: Whether hyperparameter optimization results should be applied.
    :param feature_selection_enabled: Whether feature selection is active for this combination.
    :param suffix: Combination suffix string appended to result filenames.
    :param config: Configuration dictionary used throughout evaluation helpers.
    :return: Tuple of ("ok", (combined_df, attack_types, feature_names)) on success, or ("break", None)/("continue",
        None) on failure.
    """

    try:  # Protect combined files evaluation combine step
        combined_df, attack_types, target_col = _runtime.combine_files_for_combined_evaluation(
            files_to_process, config=config
        )  # Combine files for combined files evaluation
    except Exception as e:  # If combining fails
        print(
            f"{_runtime.BackgroundColors.RED}Failed to combine files for combined files evaluation:"
            f" {e}{_runtime.Style.RESET_ALL}"
        )  # Error message
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception
        return "break", None  # Signal to break out of combination loop

    if combined_df is None:  # If no combined df produced
        print(
            f"{_runtime.BackgroundColors.YELLOW}No combined files evaluation dataset available. Skipping combined files"
            f" evaluation orchestration.{_runtime.Style.RESET_ALL}"
        )  # Warn
        return "break", None  # Signal to break out of combination loop

    feature_names = _runtime.feature_columns_without_lstm_metadata(
        [c for c in combined_df.columns if c != 'attack_type']
    )  # Extract feature names excluding target and reserved LSTM metadata
    combined_dataset_identity = _runtime.resolve_combined_files_dataset_identity(
        files_to_process
    )  # Resolve canonical combined directory identity.
    combined_dataset_reference = combined_dataset_identity.rstrip(
        "/"
    )  # Use directory path text without trailing separator for path APIs.

    try:  # Protect evaluation step
        results = _runtime.evaluate_on_dataset(
            combined_dataset_reference,
            combined_df,
            feature_names,
            ga_sel,
            pca_n,
            rfe_sel,
            base_models,  # Use directory identity for legacy combined evaluation.
            data_source_label="Original Combined Files",  # Normalized data source label for log and CSV output
            hyperparams_map=hp_params_map if hyperparameters_enabled else {},
            experiment_id=_runtime.generate_experiment_id(
                combined_dataset_reference, "combined_files_original_only"
            ),  # Build legacy experiment identity from combined directory.
            experiment_mode="original_only",
            augmentation_ratio=None,
            execution_mode_str="combined_files",
            attack_types_combined=attack_types,
            df_augmented_for_testing=None,
            cache_ref_file=combined_dataset_reference,
            config=config,
            hyperparameters_enabled=hyperparameters_enabled,  # Use directory identity for cache resume.
            source_files=files_to_process,  # Preserve ordered original CSV provenance for legacy combined evaluation.
            # Preserve Extra Trees feature order for legacy combined evaluation.
            extra_trees_selected_features=extra_trees_sel,
            # Evaluate combined files evaluation original dataset with directory cache reference and explicit config
            # propagation
        )
    except Exception as e:  # If evaluation fails
        print(
            f"{_runtime.BackgroundColors.RED}Combined files evaluation failed for combo {suffix}:"
            f" {e}{_runtime.Style.RESET_ALL}"
        )  # Error
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception
        return "continue", None  # Signal to continue with next combination

    results_list = list(results.values())  # Convert results dict to list
    _runtime.annotate_results_with_combination_flags(
        results_list, feature_selection_enabled, hyperparameters_enabled, False
    )  # Annotate results
    _runtime.save_results_with_optional_suffix(
        combined_dataset_reference,
        results_list,
        suffix,
        "combined_files_results_filename",  # Use directory identity for legacy combined export.
        "Stacking_Classifiers_CombinedFiles_Results.csv",
        use_stacking_subdir=False,
        config=config,
    )  # Save combined files evaluation results with optional suffix
    return "ok", (combined_df, attack_types, feature_names)  # Return success with data payload


def execute_combined_files_augmentation(
    files_to_process,
    combined_df,
    attack_types,
    feature_names,
    ga_sel,
    pca_n,
    rfe_sel,
    extra_trees_sel,
    base_models,
    hp_params_map,
    hyperparameters_enabled,
    feature_selection_enabled,
    suffix,
    config,
    *,
    _runtime,
):
    """
    Run augmented data experiments for each configured augmentation ratio using the combined files evaluation dataset.

    :param files_to_process: List of original dataset CSV file paths used to locate augmented counterparts.
    :param combined_df: Combined original combined files evaluation DataFrame used as the test set baseline.
    :param attack_types: List of attack type strings for combined files evaluation metadata.
    :param feature_names: List of feature column names shared across all combined files.
    :param ga_sel: GA-selected feature list or None when feature selection is disabled.
    :param pca_n: Number of PCA components or None when PCA is disabled.
    :param rfe_sel: RFE-selected feature list or None when feature selection is disabled.
    :param base_models: Dictionary mapping model names to model instances.
    :param hp_params_map: Hyperparameter mapping applied when hyperparameters are enabled.
    :param hyperparameters_enabled: Whether hyperparameter optimization results should be applied.
    :param feature_selection_enabled: Whether feature selection is active for this combination.
    :param suffix: Combination suffix string appended to result filenames.
    :param config: Configuration dictionary used throughout evaluation helpers.
    :return: "continue" when augmentation orchestration fails, or None on success.
    """

    try:  # Protect augmentation orchestration
        combined_dataset_identity = _runtime.resolve_combined_files_dataset_identity(
            files_to_process
        )  # Resolve canonical combined directory identity.
        combined_dataset_reference = combined_dataset_identity.rstrip(
            "/"
        )  # Use directory path text without trailing separator for path APIs.
        augmented_files_list = _runtime.load_augmented_files_for_combined_evaluation(
            files_to_process, config=config
        )  # Load augmented files per file
        if not augmented_files_list:  # If none found
            print(
                f"{_runtime.BackgroundColors.YELLOW}No augmented files found for combined files evaluation combo"
                f" {suffix}. Skipping augmentation.{_runtime.Style.RESET_ALL}"
            )  # Warn
        else:  # Have augmented files to process
            combined_aug_df, _, _ = _runtime.combine_files_for_combined_evaluation(
                augmented_files_list, config=config
            )  # Combine augmented testing files after mandatory zero-variance removal.
            if combined_aug_df is None:  # If combine failed
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Failed to combine augmented files for combined files evaluation"
                    f" combo {suffix}. Skipping.{_runtime.Style.RESET_ALL}"
                )  # Warn
            else:  # Proceed with ratio experiments
                for ratio in config.get("stacking", {}).get(
                    "augmentation_ratios", [0.25, 0.50, 0.75, 1.00]
                ):  # For each augmentation ratio
                    df_sampled = _runtime.sample_augmented_by_ratio(
                        combined_aug_df, combined_df, ratio, config=config
                    )  # Sample augmented data
                    if df_sampled is None:  # If sampling failed
                        print(
                            f"{_runtime.BackgroundColors.YELLOW}Sampling failed for ratio {ratio} in combo {suffix}."
                            f" Skipping ratio.{_runtime.Style.RESET_ALL}"
                        )  # Warn
                        continue  # Next ratio
                    try:  # Train one ratio-specific model and evaluate original held-out data.
                        res = _runtime.evaluate_on_dataset(
                            combined_dataset_reference,
                            combined_df,
                            feature_names,
                            ga_sel,
                            pca_n,
                            rfe_sel,
                            base_models,  # Use directory identity for legacy augmented evaluation.
                            data_source_label=f"TrainingAugmented@{int(ratio*100)}%_CombinedFiles",
                            hyperparams_map=hp_params_map if hyperparameters_enabled else {},
                            experiment_id=_runtime.generate_experiment_id(
                                combined_dataset_reference, "combined_files_original_training_augmented_training", ratio
                            ),  # Build train-augmentation experiment identity from combined directory.
                            experiment_mode="original_training_augmented_training",
                            augmentation_ratio=ratio,
                            execution_mode_str="combined_files",
                            attack_types_combined=attack_types,
                            df_augmented_for_training=df_sampled,
                            cache_ref_file=combined_dataset_reference,
                            config=config,
                            hyperparameters_enabled=hyperparameters_enabled,  # Use directory identity for cache resume.
                            source_files=list(files_to_process),  # Preserve only original training-source provenance.
                            # Preserve Extra Trees feature order for legacy augmented evaluation.
                            extra_trees_selected_features=extra_trees_sel,
                        )  # Train fresh models with synthetic rows and fixed original test data.
                    except Exception as e:  # If evaluation failed
                        print(
                            f"{_runtime.BackgroundColors.YELLOW}Augmented evaluation failed for ratio {ratio} combo"
                            f" {suffix}: {e}{_runtime.Style.RESET_ALL}"
                        )  # Warn
                        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception
                        continue  # Next ratio
                    res_list = list(res.values())  # Convert augmented results to list
                    _runtime.annotate_results_with_combination_flags(
                        res_list, feature_selection_enabled, hyperparameters_enabled, True
                    )  # Annotate with da enabled
                    _runtime.save_stacking_results(
                        combined_dataset_reference, res_list, config=config
                    )  # Save augmented results using directory identity
                del combined_aug_df  # Release combined augmented dataframe to free memory after all ratios
                _runtime.gc.collect()  # Force garbage collection to reclaim memory from augmented data
    except Exception as e:  # Catch augmentation orchestration errors
        print(
            f"{_runtime.BackgroundColors.YELLOW}Combined files evaluation augmentation orchestration failed for combo"
            f" {suffix}: {e}{_runtime.Style.RESET_ALL}"
        )  # Warn
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception
        return "continue"  # Signal to continue with next combination
    return None  # Signal success


def execute_both_mode_pipeline(
    files_to_process,
    local_dataset_name,
    config=None,
    *,
    _runtime,
):
    """
    Execute both separate files evaluation and combined files evaluation classification pipelines sequentially.

    :param files_to_process: List of file paths to process
    :param local_dataset_name: Name of the dataset being processed
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}Execution Mode: BOTH (Separate Files +"
            f" Combined Files){_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output execution mode

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{'='*100}{_runtime.Style.RESET_ALL}"
        )  # Print separator line
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}BOTH MODE: Running Separate Files and"
            f" Combined Files pipelines sequentially{_runtime.Style.RESET_ALL}"
        )  # Print mode header
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{'='*100}{_runtime.Style.RESET_ALL}\n"
        )  # Print closing separator

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[STEP 1/2] Executing SEPARATE FILES"
            f" Classification Pipeline{_runtime.Style.RESET_ALL}\n"
        )  # Print separate files evaluation step header

        for file_idx, file in enumerate(
            files_to_process, start=1
        ):  # Iterate each file independently to avoid data leakage between files
            print(
                f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[DEBUG] [SEPARATE_FILES]"
                f" [{file_idx}/{len(files_to_process)}] Evaluating file:"
                f" {_runtime.os.path.basename(file)}{_runtime.Style.RESET_ALL}"
            )  # Log file index and name
            _runtime.send_telegram_message(
                _runtime.TELEGRAM_BOT,
                [
                    f"[SEPARATE_FILES] [{file_idx}/{len(files_to_process)}] Evaluating:"
                    f" {_runtime.os.path.basename(file)}"
                ],
            )  # Notify Telegram about per-file evaluation start
            _runtime.orchestrate_all_combinations(
                file, dataset_name=local_dataset_name, config=config
            )  # Orchestrate all combinations for separate files evaluation mode

        # Force garbage collection to reclaim memory from separate files evaluation phase before combined files
        # evaluation loading
        _runtime.gc.collect()

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}✓ Separate files evaluation pipeline"
            f" complete{_runtime.Style.RESET_ALL}\n"
        )  # Print separate files evaluation completion message

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}[STEP 2/2] Executing COMBINED FILES"
            f" EVALUATION Classification Pipeline{_runtime.Style.RESET_ALL}\n"
        )  # Print combined files evaluation step header

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{'='*100}{_runtime.Style.RESET_ALL}"
        )  # Print separator line
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}COMBINED FILES EVALUATION"
            f" MODE{_runtime.Style.RESET_ALL}"
        )  # Print mode header
        print(
            f"{_runtime.BackgroundColors.GREEN}Combining"
            f" {_runtime.BackgroundColors.CYAN}{len(files_to_process)}{_runtime.BackgroundColors.GREEN} files into"
            f" single combined files evaluation dataset{_runtime.Style.RESET_ALL}"
        )  # Print files count
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{'='*100}{_runtime.Style.RESET_ALL}\n"
        )  # Print closing separator

        original_signatures = (
            _runtime.source_signatures(files_to_process) if _runtime.sequential_combined_reuse_enabled(config) else None
        )
        combined_files_df, attack_types_list, target_col_name = _runtime.combine_files_for_combined_evaluation(
            files_to_process, config=config
        )  # Combine files for combined files evaluation

        if combined_files_df is None:  # If combination failed
            print(
                f"{_runtime.BackgroundColors.RED}Failed to create combined files evaluation dataset. Skipping combined"
                f" files evaluation.{_runtime.Style.RESET_ALL}"
            )  # Print error about combination failure
        else:  # If combination succeeded
            combined_files_df_holder = [
                combined_files_df
            ]  # Transfer the combined dataframe so the caller can release its direct reference.
            combined_files_df = None  # Release caller-side combined dataframe reference before nested model evaluation.
            _runtime.gc.collect()  # Reclaim caller-side dataframe references before combined evaluation starts.
            _runtime.process_combined_files_evaluation(
                files_to_process,
                combined_files_df_holder.pop(),
                attack_types_list,
                local_dataset_name,
                config=config,
                _original_signatures=original_signatures,
            )  # Process combined files evaluation workflow
            del combined_files_df_holder  # Release the empty transfer holder after combined evaluation returns.

            del combined_files_df  # Release combined files evaluation dataframe to free memory after evaluation
            _runtime.gc.collect()  # Force garbage collection to reclaim memory from combined files evaluation

            print(
                f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}✓ Combined files evaluation"
                f" pipeline complete{_runtime.Style.RESET_ALL}\n"
            )  # Print combined files evaluation completion message

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{'='*100}{_runtime.Style.RESET_ALL}"
        )  # Print final separator
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}✓ BOTH MODE COMPLETE: Separate Files and"
            f" Combined Files pipelines finished{_runtime.Style.RESET_ALL}"
        )  # Print both mode completion message
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{'='*100}{_runtime.Style.RESET_ALL}\n"
        )  # Print final separator
    except Exception as e:
        print(str(e))
        _runtime.report_stacking_execution_failure(
            "Both-mode pipeline failure", e, {"dataset": local_dataset_name, "execution_mode": "both"}
        )  # Notify before re-raising both-mode pipeline failure
        raise


def execute_combined_files_mode_pipeline(
    files_to_process,
    local_dataset_name,
    config=None,
    *,
    _runtime,
):
    """
    Execute combined files evaluation classification pipeline only.

    :param files_to_process: List of file paths to process
    :param local_dataset_name: Name of the dataset being processed
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}Execution Mode: COMBINED FILES"
            f" EVALUATION{_runtime.Style.RESET_ALL}",
            config=config,
        )  # Output execution mode

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{'='*100}{_runtime.Style.RESET_ALL}"
        )  # Print separator line
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}COMBINED FILES EVALUATION"
            f" MODE{_runtime.Style.RESET_ALL}"
        )  # Print mode header
        print(
            f"{_runtime.BackgroundColors.GREEN}Combining"
            f" {_runtime.BackgroundColors.CYAN}{len(files_to_process)}{_runtime.BackgroundColors.GREEN} files into"
            f" single combined files evaluation dataset{_runtime.Style.RESET_ALL}"
        )  # Print files count
        print(
            f"{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.GREEN}{'='*100}{_runtime.Style.RESET_ALL}\n"
        )  # Print closing separator

        ordered_files_to_process = _runtime.order_files_by_size_descending(
            files_to_process, config=config
        )  # Order combined files by filesystem size before loading
        _runtime.write_memory_phase_event(
            "after_combined_file_discovery",
            config=config,
            dataset_identity=local_dataset_name,
            source_file_count=len(ordered_files_to_process),
            source_files=[_runtime.os.path.basename(str(path)) for path in ordered_files_to_process],
            event_outcome="ordered_largest_to_smallest",
        )  # Publish ordered combined-file list
        original_signatures = (
            _runtime.source_signatures(ordered_files_to_process)
            if _runtime.sequential_combined_reuse_enabled(config)
            else None
        )
        combined_files_df, attack_types_list, target_col_name = _runtime.combine_files_for_combined_evaluation(
            ordered_files_to_process, config=config
        )  # Combine files for combined files evaluation

        if combined_files_df is None:  # If combination failed
            print(
                f"{_runtime.BackgroundColors.RED}Failed to create combined files evaluation dataset. Skipping combined"
                f" files evaluation.{_runtime.Style.RESET_ALL}"
            )  # Print error about combination failure
            return  # Exit function early

        combined_files_df_holder = [
            combined_files_df
        ]  # Transfer the combined dataframe through a one-item holder so the caller can release its direct reference.
        combined_files_df = None  # Release caller-side combined dataframe reference before entering model evaluation.
        _runtime.gc.collect()  # Reclaim caller-side dataframe references before nested evaluation starts.
        _runtime.process_combined_files_evaluation(
            ordered_files_to_process,
            combined_files_df_holder.pop(),
            attack_types_list,
            local_dataset_name,
            config=config,
            _original_signatures=original_signatures,
        )  # Process combined files evaluation workflow with ordered files preserved.
        del combined_files_df_holder  # Release the empty transfer holder after evaluation returns.

        del combined_files_df  # Release the empty combined dataframe placeholder after evaluation
        _runtime.gc.collect()  # Force garbage collection to reclaim memory from combined files evaluation
    except Exception as e:
        print(str(e))
        _runtime.report_stacking_execution_failure(
            "Combined files mode pipeline failure",
            e,
            {"dataset": local_dataset_name, "execution_mode": "combined_files"},
        )  # Notify before re-raising combined-files pipeline failure
        raise


def orchestrate_binary_combination(
    file,
    ga_sel,
    pca_n,
    rfe_sel,
    extra_trees_sel,
    base_models,
    hp_params_map,
    hyperparameters_enabled,
    feature_selection_enabled,
    data_augmentation_enabled,
    suffix,
    config=None,
    *,
    _runtime,
):
    """
    Orchestrate evaluation for a single separate files evaluation combination of FS/HP/DA flags.

    :param file: Path to the dataset file
    :param ga_sel: GA selected features or None
    :param pca_n: PCA components or None
    :param rfe_sel: RFE selected features or None
    :param base_models: Dictionary of base models
    :param hp_params_map: Hyperparameters mapping
    :param hyperparameters_enabled: Whether hyperparameters were enabled
    :param feature_selection_enabled: Whether feature selection was enabled
    :param data_augmentation_enabled: Whether data augmentation was enabled
    :param suffix: Combination suffix string
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: True if evaluation succeeded, False otherwise
    """

    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        df_original, feature_names = _runtime.load_and_preprocess_dataset(
            file, None, config=config
        )  # Load original dataset independently without combining
        if df_original is None:  # If loading failed
            print(
                f"{_runtime.BackgroundColors.YELLOW}Skipping file {file} (failed to load).{_runtime.Style.RESET_ALL}"
            )  # Warn about load failure
            return False  # Signal failure

        target_col = _runtime.detect_label_column(
            df_original.columns.tolist()
        )  # Detect target column for class distribution logging
        if target_col:  # If target column was found
            distribution = _runtime.compute_class_distribution(
                df_original, target_col
            )  # Compute class distribution for this file
            print(
                f"{_runtime.BackgroundColors.GREEN}[SEPARATE_FILES] Class distribution for"
                f" {_runtime.os.path.basename(file)}:{_runtime.Style.RESET_ALL}"
            )  # Print distribution header
            for label, count, percentage in distribution:  # Iterate over each class, count, and percentage
                print(
                    f"  - {_runtime.BackgroundColors.CYAN}{label}{_runtime.BackgroundColors.GREEN}:"
                    f" {_runtime.BackgroundColors.CYAN}{count:,}{_runtime.BackgroundColors.GREEN} ({percentage:.2f}% of"
                    f" total){_runtime.Style.RESET_ALL}"
                )  # Print class name, sample count, and percentage

        _runtime.send_telegram_message(
            _runtime.TELEGRAM_BOT,
            [
                f"[SEPARATE_FILES] Starting evaluation | file: {_runtime.os.path.basename(file)} | FS:"
                f" {'ON' if feature_selection_enabled else 'OFF'} | HP: {'ON' if hyperparameters_enabled else 'OFF'} |"
                f" DA: {'ON' if data_augmentation_enabled else 'OFF'}"
            ],
        )  # Notify Telegram about separate files evaluation start

        try:  # Protect the evaluation call
            results = _runtime.evaluate_on_dataset(
                file,
                df_original,
                feature_names,
                ga_sel,
                pca_n,
                rfe_sel,
                base_models,
                data_source_label="Original",
                hyperparams_map=hp_params_map if hyperparameters_enabled else {},
                experiment_id=_runtime.generate_experiment_id(file, "original_only"),
                experiment_mode="original_only",
                augmentation_ratio=None,
                execution_mode_str="separate_files",
                attack_types_combined=None,
                df_augmented_for_testing=None,
                config=config,
                hyperparameters_enabled=hyperparameters_enabled,
                # Preserve Extra Trees feature order for legacy separate-files evaluation.
                extra_trees_selected_features=extra_trees_sel,
            )  # Evaluate original-only separate files evaluation with explicit config propagation
        except Exception as e:  # If evaluation fails
            print(
                f"{_runtime.BackgroundColors.RED}Evaluation failed for {file} combo {suffix}:"
                f" {e}{_runtime.Style.RESET_ALL}"
            )  # Log error
            _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception
            return False  # Signal failure

        results_list = list(results.values())  # Convert results dict to list
        _runtime.annotate_results_with_combination_flags(
            results_list, feature_selection_enabled, hyperparameters_enabled, False
        )  # Annotate results with flags
        _runtime.save_results_with_optional_suffix(
            file,
            results_list,
            suffix,
            "results_filename",
            "Stacking_Classifiers_Results.csv",
            use_stacking_subdir=True,
            config=config,
        )  # Save results with optional suffix

        if data_augmentation_enabled:  # If DA requested and available
            try:  # Protect augmentation processing
                _runtime.process_augmented_data_evaluation(
                    file,
                    df_original,
                    feature_names,
                    ga_sel,
                    pca_n,
                    rfe_sel,
                    extra_trees_sel,
                    base_models,
                    hp_params_map if hyperparameters_enabled else {},
                    results,
                    config=config,
                )  # Process augmented evaluations
            except Exception as e:  # If augmentation fails
                print(
                    f"{_runtime.BackgroundColors.YELLOW}Augmentation processing failed for {file} combo {suffix}:"
                    f" {e}{_runtime.Style.RESET_ALL}"
                )  # Warn
                _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception
                return False  # Signal failure

        del (
            df_original,
            results,
        )  # Release evaluation data to free memory after separate files evaluation combination completes
        _runtime.gc.collect()  # Force garbage collection to reclaim memory from evaluation data

        try:  # Attempt to remove the cache file now that all results are safely persisted to CSV
            _runtime.remove_cache_file(
                file, config
            )  # Remove the per-file cache once the full evaluation is confirmed complete
        except Exception:  # If cache removal fails for any reason
            pass  # Proceed without failing the run since the CSV output is already written

        return True  # Signal success
    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
