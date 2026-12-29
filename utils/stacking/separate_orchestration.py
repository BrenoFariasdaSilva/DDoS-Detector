"""Coordinate one separate-files Stacking run across its datasets."""

from utils.stacking.extra_trees_resolution import ranking_scope
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from utils.stacking.augmentation_recovery import restore_cached_ratio_group
from utils.stacking.cache_storage import prepare_cache_order
from utils.stacking.dashboard_plan import publish_runtime_plan
from utils.stacking.pending_metric_order import preserve_model_order
from contextlib import ExitStack
from utils.stacking.run_context import grid_scope
from utils.stacking.run_selection import apply_selection, selected_run_ids
from utils.stacking.pending_sort import resolve_policy
from utils.stacking.cache_identity import matching_grid_cache
from utils.stacking.grid_planning import (
    GridPlan,
    HyperparameterRuns,
    compare_augmented_grid_results,
    load_cached_rerun_grid,
    refresh_rerun_caches,
    log_skipped_grid_combinations,
    report_cache_aware_grid,
    select_configured_grid,
)


@dataclass(frozen=True)
class _FeatureSelectors:
    """Feature artifacts shared between planning and all canonical slices."""

    ga: Any
    pca: Any
    rfe: Any
    extra_trees: Any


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

    if "experiment_run" not in config.get("stacking", {}) and (ids := selected_run_ids(config)):
        apply_selection(dict(config))
        from utils.stacking.run_dispatch import separate_runs

        return separate_runs(input_path, ids, config, _runtime, dataset_name=dataset_name)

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
    for index, file in enumerate(files_to_process, start=1):
        _run_separate_dataset(
            file,
            index,
            total_files,
            config,
            dataset_name=dataset_name,
            feature_selection_enabled=fs_toggle,
            hyperparameters_requested=hp_toggle,
            stacking_enabled=stacking_enabled,
            augmentation_requested=augmentation_requested,
            rerun_count=rerun_cached_experiment_count,
            _runtime=_runtime,
        )


def _run_separate_dataset(
    file: str,
    idx: int,
    total_files: int,
    config: dict,
    *,
    feature_selection_enabled: bool,
    hyperparameters_requested: bool,
    stacking_enabled: bool,
    augmentation_requested: bool,
    rerun_count: int,
    dataset_name=None,
    _planning=None,
    _runtime,
) -> None:
    """Prepare, execute and publish a single dataset grid with its own failure boundary."""
    rerun_cached_experiments = rerun_count > 0
    grid_progress = None  # Initialize shared progress state for safe cleanup
    contexts = ExitStack()
    try:  # Protect individual-file orchestration
        contexts.enter_context(grid_scope(config, _planning is not None, dataset_name or "", "separate_files"))
        config, hpo_rows, legacy_models, legacy_params = _resolve_file_hpo(
            file, config, hyperparameters_requested, rerun_cached_experiments, _runtime=_runtime
        )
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
            return  # Prevent artifact discovery, classifier planning, caches, and regular result exports.
        source_rerun_cache = None  # Initialize absent source cache for normal execution.
        ordering_rerun_cache = None  # Initialize absent ordering cache for normal execution.
        destination_rerun_cache = None  # Initialize absent destination cache for normal execution.
        if rerun_cached_experiments:  # Use cache artifacts to select the rerun workload.
            rerun = load_cached_rerun_grid(
                file,
                config,
                "No recoverable cached results found for separate-files rerun source union",
                resolve_destination=_runtime.resolve_cached_rerun_destination_run,
                load_source=_runtime.load_cached_rerun_source_cache,
                build_run_config=_runtime.build_experiment_run_config,
                load_results=_runtime.load_cache_results,
            )
            config = rerun.config
            destination_run = rerun.destination_run
            source_rerun_cache, source_runs = rerun.source_cache, rerun.source_runs
            ordering_rerun_cache, destination_rerun_cache = rerun.ordering_cache, rerun.destination_cache
            del rerun
            rerun_iteration = config.get("stacking", {}).get(
                "cached_rerun_iteration", 1
            )  # Read current rerun iteration for logs.
            rerun_total = config.get("stacking", {}).get(
                "cached_rerun_total", rerun_count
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
        with ranking_scope("separate_files") as imports:
            artifacts = _runtime.locate_and_verify_artifacts(
                file, config=config
            )  # Locate feature, HP, and augmentation artifacts
        ga_sel = (
            artifacts.get("ga") if feature_selection_enabled else None
        )  # Use GA artifact only when feature selection is enabled
        pca_n = (
            artifacts.get("pca") if feature_selection_enabled else None
        )  # Use PCA artifact only when feature selection is enabled
        rfe_sel = (
            artifacts.get("rfe") if feature_selection_enabled else None
        )  # Use RFE artifact only when feature selection is enabled
        extra_trees_sel = (
            artifacts.get("extra_trees") if feature_selection_enabled else None
        )  # Use Extra Trees artifact only when feature selection is enabled

        if _planning is None:
            df_original, feature_names = _runtime.load_and_preprocess_dataset(file, None, config=config)
        else:
            df_original, feature_names = _planning.owner.load_original(), _planning.feature_names
        if df_original is None:  # Skip files that cannot be loaded
            return  # Move to the next file
        imports.validate(df_original, config)
        ga_sel, rfe_sel, extra_trees_sel = _runtime.sanitize_and_verify_feature_selections(
            ga_sel, rfe_sel, extra_trees_sel, feature_names, config=config
        )  # Normalize artifacts before grid counting so the denominator matches assembled feature modes

        hp_runs, augmentation_ratios, feature_mode_names, selectors = _plan_model_grid(
            file,
            df_original,
            feature_names,
            _FeatureSelectors(ga_sel, pca_n, rfe_sel, extra_trees_sel),
            hpo_rows,
            legacy_models,
            legacy_params,
            config,
            fs_toggle=feature_selection_enabled,
            hp_toggle=hyperparameters_requested,
            augmentation_available=lambda: augmentation_requested and artifacts.get("augmented_file"),
            _runtime=_runtime,
        )
        ga_sel, pca_n, rfe_sel, extra_trees_sel = selectors.ga, selectors.pca, selectors.rfe, selectors.extra_trees
        selection = select_configured_grid(
            hp_runs,
            augmentation_ratios,
            feature_mode_names,
            stacking_enabled,
            config,
            build_plan=_runtime.build_evaluation_plan,
            retain_ensemble=_runtime.retain_stacking_classifier_plan,
            apply_only=_runtime.apply_only_combination_rules,
            format_only_summary=_runtime.format_only_summary_line,
            apply_skip=_runtime.apply_skip_combination_rules,
            get_run=_runtime.get_current_experiment_run,
            warn=lambda message: print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] {message}{_runtime.Style.RESET_ALL}"
            ),
        )
        historical_modes = feature_mode_names
        evaluation_plan, skip_summary = selection.plan, selection.skip_summary
        from utils.stacking.synthetic_cache import bind

        config = bind(config, [file], [artifacts.get("augmented_file")])
        if evaluation_plan:
            prepare_cache_order(file, selection.full_plan, "separate_files", None, config, _runtime)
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
            if rerun_cached_experiments and model_recovery_enabled:
                source_rerun_cache, ordering_rerun_cache, destination_rerun_cache = refresh_rerun_caches(
                    file, config, destination_run, _runtime
                )
        only_rules, only_summary = selection.only_rules, selection.only_summary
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
            evaluation_plan, skip_summary = _runtime.build_cached_rerun_evaluation_plan(  # Select source-cached work.
                evaluation_plan,  # Pass current generated combinations.
                source_rerun_cache or {},  # Pass source cache rows.
                source_tasks,  # Pass current task identities.
                None,  # Pass separate-files attack scope.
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
        log_skipped_grid_combinations(
            skip_summary,
            selection.skip_rules,
            format_matches=_runtime.format_skip_rule_match_lines,
            format_summary=_runtime.format_skip_summary_line,
            warn=lambda message: print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] {message}{_runtime.Style.RESET_ALL}"
            ),
        )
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
                return  # Move to the next file without cache or model work.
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
            return  # Move to next file without cache recovery, matrices, workers, or result writes.
        if _planning is not None:
            _planning.add(
                config,
                feature_names,
                selectors,
                hp_runs,
                selection,
                feature_metadata_by_name,
                historical_modes,
                [artifacts["augmented_file"]] if augmentation_ratios else [],
                augmentation_ratios,
            )
            return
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
        orchestration_cache = matching_grid_cache(
            cache_tasks, orchestration_cache, None, {enabled: models for enabled, models, _ in hp_runs}, _runtime
        )
        fully_cached_ratios = _runtime.resolve_fully_cached_ratios(
            cache_tasks, orchestration_cache, None
        )  # Skip source loading only when the normal provenance policy accepts every ratio task.
        report_cache_aware_grid(
            evaluation_plan,
            cache_tasks,
            orchestration_cache,
            feature_mode_names,
            file,
            config,
            "separate_files",
            None,
            "Original",
            skip_summary,
            partition=_runtime.partition_evaluation_plan_by_cache,
            annotate=_runtime.annotate_previous_run_durations,
            format_skip_summary=_runtime.format_skip_summary_line,
            print_header=_runtime.print_dataset_evaluation_header,
        )
        grid_progress["plan_printed"] = True  # Prevent nested evaluation calls from reprinting the full grid plan

        print(
            f"\n{_runtime.BackgroundColors.BOLD}{_runtime.BackgroundColors.CYAN}Orchestrating full grid:"
            f" file=[{idx}/{total_files}] {file}, combinations={total_steps}{_runtime.Style.RESET_ALL}"
        )  # Log exact generated grid size

        all_grid_results, all_comparison_results = _execute_separate_grid(
            file,
            df_original,
            feature_names,
            selectors,
            hp_runs,
            evaluation_plan,
            grid_progress,
            orchestration_cache,
            fully_cached_ratios,
            config,
            metric_sort_active=metric_sort_active,
            fs_toggle=feature_selection_enabled,
            _runtime=_runtime,
        )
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
        if _planning is not None:
            raise
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception
        return  # Continue with next file
    finally:  # Always close the shared grid progress bar
        contexts.close()
        if grid_progress is not None:  # Verify progress state was created
            grid_progress["progress_bar"].close()  # Close the one full-grid progress bar


def _resolve_file_hpo(
    file: str, config: dict, hp_toggle: bool, rerun_cached_experiments: bool, *, _runtime
) -> tuple[dict, list[dict], dict, dict]:
    """Resolve the file-specific HPO sources and provenance namespace."""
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
                raise ValueError("Cache-driven reruns are not supported with feature-aware HPO; use ordinary resume")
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
    elif hp_toggle and hpo_policy == "legacy_single" and not config.get("stacking", {}).get("automl_only", False):
        legacy_config = _runtime.copy.deepcopy(config)
        legacy_models, legacy_params = _runtime.build_optimized_hyperparameter_models(file, config=legacy_config)
        if legacy_models:
            if rerun_cached_experiments:
                raise ValueError("Cache-driven reruns are not supported with legacy HPO transfer; use ordinary resume")
            config = legacy_config
            stack_cfg = config["stacking"]
            context = _runtime.legacy_context(file, config, stack_cfg["legacy_hpo_sources"])
            stack_cfg["results_dir"] = str(
                _runtime.Path(stack_cfg.get("results_dir", "Stacking")) / ("HPO-legacy-" + context)
            )
            stack_cfg["hpo_legacy_context"] = context
            print(f"Legacy HPO stacking namespace: {stack_cfg['results_dir']}")
    return config, hpo_rows, legacy_models, legacy_params


def _plan_model_grid(
    file: str,
    df_original,
    feature_names: list,
    selectors: _FeatureSelectors,
    hpo_rows: list[dict],
    legacy_models: dict,
    legacy_params: dict,
    config: dict,
    *,
    fs_toggle: bool,
    hp_toggle: bool,
    augmentation_available: Callable[[], Any],
    _runtime,
) -> tuple[HyperparameterRuns, list[float], list[str], _FeatureSelectors]:
    """Resolve runnable models, ratios, and feature descriptors before applying rules."""
    ga_sel, pca_n, rfe_sel, extra_trees_sel = selectors.ga, selectors.pca, selectors.rfe, selectors.extra_trees
    from utils.stacking.hpo_destination import record_sources

    default_models = _runtime.get_models(config=config)  # Create an untouched default/current parameter model map
    hp_runs: HyperparameterRuns = [(False, default_models, {})]
    # Use the independently audited PCA specification, not the baseline test-ranked PCA reader.
    if (
        hpo_rows
        and config.get("stacking", {}).get("hpo_context")
        and fs_toggle
        and config.get("stacking", {}).get("feature_sets_config", {}).get("use_pca", True)
    ):
        audited_count = _runtime.audited_pca_count(file, df_original, feature_names, hpo_rows, config, default_models)
        if audited_count is not None and fs_toggle:
            pca_n = audited_count
    augmentation_ratios = (
        config.get("stacking", {}).get("augmentation_ratios", [0.25, 0.50, 0.75, 1.00])
        if augmentation_available()
        else []
    )
    feature_mode_names = _runtime.list_grid_feature_modes(
        ga_sel, pca_n, rfe_sel, extra_trees_sel, feature_names, config=config
    )
    if (hpo_rows and config.get("stacking", {}).get("hpo_context")) or legacy_models:
        descriptors = _runtime.build_feature_process_metadata(feature_names, ga_sel, pca_n, rfe_sel, extra_trees_sel)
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
            record_sources(config["stacking"]["hpo_sources_by_feature"], scoped_params, config)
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
            record_sources(config["stacking"]["hpo_sources_by_feature"], scoped_params, config)
            hp_runs.append((True, {_runtime.HPO_SCOPED: scoped_models}, {_runtime.HPO_SCOPED: scoped_params}))
    return hp_runs, augmentation_ratios, feature_mode_names, _FeatureSelectors(ga_sel, pca_n, rfe_sel, extra_trees_sel)


def _execute_separate_grid(
    file: str,
    df_original,
    feature_names: list,
    selectors: _FeatureSelectors,
    hp_runs: HyperparameterRuns,
    evaluation_plan: GridPlan,
    grid_progress: dict,
    orchestration_cache: dict,
    fully_cached_ratios: set,
    config: dict,
    *,
    metric_sort_active: bool,
    fs_toggle: bool,
    _prepared=None,
    _runtime,
) -> tuple[list[dict], list[dict]]:
    """Run original, cached, and augmented slices in their canonical order."""
    ga_sel, pca_n, rfe_sel, extra_trees_sel = selectors.ga, selectors.pca, selectors.rfe, selectors.extra_trees
    all_grid_results: list[dict] = []
    total_steps = len(evaluation_plan)
    results_original_by_hp: dict[Any, Any] = {}  # Retain each baseline result mapping for later ratio comparison.
    ratio_results_by_hp: dict[Any, Any] = {
        enabled: {} for enabled, _, _ in hp_runs
    }  # Retain ratio results by hyperparameter mode for comparison export.
    active_ratio = (
        None  # Track one sequential augmented ratio across every compatible feature and hyperparameter group.
    )
    checked_sources = None
    df_sampled = None  # Retain only current ratio sample until its final canonical group completes.
    for feature_mode_name, hyperparameters_enabled, augmentation_ratio in dict.fromkeys(
        (item[0], item[1], item[2]) for item in evaluation_plan
    ):  # Execute canonical feature, hyperparameter, and ratio groups.
        if "ensemble_members" in grid_progress:
            from utils.stacking.run_scheduler import request_phase

            request_phase((feature_mode_name, hyperparameters_enabled, augmentation_ratio))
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
        members = grid_progress.get("ensemble_members", {}).get(
            (feature_mode_name, hyperparameters_enabled, augmentation_ratio)
        )
        if members is not None and "StackingClassifier" in planned_classifier_names:
            group_models = {name: base_models[name] for name in members}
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
            original_list = list(results_original.values())  # Convert baseline results for annotation and export.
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
            cached_group_results = restore_cached_ratio_group(
                feature_mode_name,
                hyperparameters_enabled,
                augmentation_ratio,
                evaluation_plan,
                orchestration_cache,
                grid_progress,
                total_steps,
                "separate_files",
                None,
                recover=_runtime.recover_cached_individual_classifier_result,
            )
            cached_group_list = list(cached_group_results.values())  # Preserve canonical classifier insertion order.
            all_grid_results.extend(cached_group_list)  # Preserve cached results in canonical export order.
            ratio_results_by_hp[hyperparameters_enabled].setdefault(augmentation_ratio, {}).update(
                cached_group_results
            )  # Retain cached group for comparison export.
            continue  # Advance without opening current ratio data.

        if active_ratio != augmentation_ratio:  # Load and sample only when canonical execution enters new ratio.
            if df_sampled is not None:  # Release completed prior-ratio sample before next ratio load.
                del df_sampled  # Drop prior-ratio DataFrame reference.
                _runtime.gc.collect()  # Reclaim prior-ratio memory before loading next source.
                df_sampled = None  # Restore empty lifecycle state before current ratio construction.
            from utils.stacking.synthetic_lineage import check_sources, assert_sources

            if _prepared is not None:
                paths = _prepared.synthetic_paths
            else:
                located = _runtime.find_data_augmentation_file(file, config=config)
                if not located:
                    raise ValueError("Missing synthetic population for pending augmentation")
                paths = [located]
            if checked_sources is None:
                checked_sources = check_sources(paths, [file], lambda: df_original, feature_names, config)
            df_augmented = (
                _prepared.synthetic
                if _prepared is not None
                else _runtime.load_and_validate_augmented_data(
                    file,
                    df_original,
                    config=config,
                    include_lstm_metadata=any(
                        task[3] == "StackingClassifier" or _runtime.is_lstm_classifier_name(task[3])
                        for task in evaluation_plan
                    ),
                )
            )  # Load augmented contents once for current ratio group.
            assert_sources(paths, checked_sources)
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

    all_comparison_results = (
        []
        if "ensemble_members" in grid_progress
        else compare_augmented_grid_results(
            hp_runs,
            results_original_by_hp,
            ratio_results_by_hp,
            compare=lambda original, ratios: _runtime.generate_ratio_comparison_report(original, ratios, config=config),
        )
    )
    return all_grid_results, all_comparison_results
