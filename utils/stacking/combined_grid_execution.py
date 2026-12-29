"""Execute the sequential combined-files grid with run-local source ownership."""

from collections.abc import Callable
from typing import Any

from utils.stacking.augmentation_recovery import restore_cached_ratio_group
from utils.stacking.grid_planning import GridPlan, HyperparameterRuns, compare_augmented_grid_results
from utils.stacking.pending_metric_order import preserve_model_order


def execute_combined_grid(
    combined_files_df_holder: list,
    original_files_list: list[str],
    augmentation_file_paths: list[str],
    combined_dataset_reference: str,
    attack_types_list: list,
    dataset_name: str,
    feature_names: list,
    ga_selected_features: Any,
    pca_n_components: Any,
    rfe_selected_features: Any,
    extra_trees_selected_features: Any,
    hp_runs: HyperparameterRuns,
    evaluation_plan: GridPlan,
    grid_progress: dict,
    orchestration_cache: dict,
    fully_cached_ratios: set,
    config: dict,
    methods_cfg: dict,
    *,
    metric_sort_active: bool,
    _data_session,
    _runtime,
) -> tuple[list[dict], list[dict]]:
    """Execute ordered slices and close only resources owned by this run."""
    total_steps = len(evaluation_plan)
    all_grid_results: list[dict] = []
    df_sampled = None
    prepared_original_splits = None
    try:  # Ensure the shared progress bar is closed after the complete grid
        if _data_session is not None and _runtime.sequential_combined_reuse_enabled(config):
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
        for feature_mode_name, hyperparameters_enabled, augmentation_ratio in dict.fromkeys(
            (item[0], item[1], item[2]) for item in evaluation_plan
        ):  # Execute feature, hyperparameter, and ratio groups in canonical plan order.
            if "ensemble_members" in grid_progress:
                from utils.stacking.run_scheduler import request_phase

                request_phase((feature_mode_name, hyperparameters_enabled, augmentation_ratio))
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
            members = grid_progress.get("ensemble_members", {}).get(
                (feature_mode_name, hyperparameters_enabled, augmentation_ratio)
            )
            if members is not None and "StackingClassifier" in planned_classifier_names:
                group_models = {name: base_models[name] for name in members}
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
                    cached_group_results = restore_cached_ratio_group(
                        feature_mode_name,
                        hyperparameters_enabled,
                        augmentation_ratio,
                        evaluation_plan,
                        orchestration_cache,
                        grid_progress,
                        total_steps,
                        "combined_files",
                        attack_types_list,
                        recover=_runtime.recover_cached_individual_classifier_result,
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
                    from utils.stacking.synthetic_lineage import check_sources, assert_sources

                    def original_frame():
                        if _data_session is not None:
                            return _data_session.load_original()
                        if combined_files_df_holder:
                            return combined_files_df_holder[0]
                        return _runtime.combine_files_for_combined_evaluation(original_files_list, config=config)[0]

                    checked_sources = check_sources(
                        augmentation_file_paths, original_files_list, original_frame, feature_names, config
                    )
                    df_sampled, spill_directory = _open_synthetic_candidates(
                        _data_session,
                        augmentation_file_paths,
                        combined_dataset_reference,
                        feature_names,
                        config,
                        _runtime=_runtime,
                    )
                    assert_sources(augmentation_file_paths, checked_sources)
                    if spill_directory is not None:
                        print(f"[MEMORY] Disk-backed synthetic candidate pool: {spill_directory}")
                    active_ratio = augmentation_ratio
                if df_sampled is None or df_sampled.empty:  # Skip unusable current-ratio samples.
                    continue  # Advance to next canonical slice.
                ratio_original_df = _take_original_population(
                    prepared_original_splits,
                    combined_files_df_holder,
                    original_files_list,
                    config,
                    rebuild=_runtime.combine_files_for_combined_evaluation,
                    session=_data_session,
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
            original_df_for_run = _take_original_population(
                prepared_original_splits,
                combined_files_df_holder,
                original_files_list,
                config,
                rebuild=_runtime.combine_files_for_combined_evaluation,
                session=_data_session,
                require_rebuild=True,
            )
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
        all_comparison_results = (
            []
            if "ensemble_members" in grid_progress
            else compare_augmented_grid_results(
                hp_runs,
                results_original_by_hp,
                ratio_results_by_hp,
                compare=lambda original, ratios: _runtime.generate_ratio_comparison_report(
                    original, ratios, config=config
                ),
            )
        )
    finally:  # Close shared grid progress even if a classifier evaluation fails
        if _data_session is None and isinstance(df_sampled, _runtime.DiskSyntheticSource):
            df_sampled.close()
        if prepared_original_splits is not None:
            try:
                prepared_original_splits.close()
            except OSError as exc:
                print(f"[MEMORY][WARNING] Run-local split cleanup will be retried at session close: {exc}")
        grid_progress["progress_bar"].close()  # Close the one full-grid progress bar

    return all_grid_results, all_comparison_results


def _open_synthetic_candidates(
    _data_session,
    augmentation_file_paths: list[str],
    combined_dataset_reference: str,
    feature_names: list,
    config: dict,
    *,
    _runtime,
) -> tuple[Any, str | None]:
    """Use the session pool when present, or load and potentially spill one owned pool."""
    spill_directory = None
    if _data_session is not None:
        memory_cfg = config.get("stacking", {}).get("memory_management", {})
        pool_already_available = _data_session.synthetic is not None
        df_sampled = _data_session.get_synthetic(
            augmentation_file_paths,
            lambda: _runtime.combine_files_for_combined_evaluation(
                augmentation_file_paths, config={**config, "_synthetic_input": True}
            )[0],
            feature_names,
            int(memory_cfg.get("spill_min_array_nbytes", 1073741824) or 0),
            max(1, int(memory_cfg.get("process_memmap_chunk_rows", 100000))),
        )
        if df_sampled is not None:
            storage = "Disk-backed" if isinstance(df_sampled, _runtime.DiskSyntheticSource) else "In-memory"
            action = "reused" if pool_already_available else "created"
            print(f"[MEMORY] {storage} synthetic candidate pool {action}: {_data_session.directory}")
    else:
        combined_augmented_df, _, _ = _runtime.combine_files_for_combined_evaluation(
            augmentation_file_paths, config={**config, "_synthetic_input": True}
        )  # Load the unchanged candidate population only when first needed.
        if combined_augmented_df is None:
            return None, None
        memory_cfg = config.get("stacking", {}).get("memory_management", {})
        if memory_cfg.get("spill_full_feature_arrays_after_full_eval", True) and int(
            combined_augmented_df.memory_usage(deep=False).sum()
        ) >= int(memory_cfg.get("spill_min_array_nbytes", 1073741824) or 0):
            source_directory = _runtime.create_feature_process_temp_directory(combined_dataset_reference, config=config)
            df_sampled = _runtime.DiskSyntheticSource(
                combined_augmented_df,
                feature_names,
                source_directory,
                max(1, int(memory_cfg.get("process_memmap_chunk_rows", 100000))),
            )
            spill_directory = source_directory
        else:
            df_sampled = combined_augmented_df
        # Drop the duplicate reference while the selection source remains available.
        del combined_augmented_df
    return df_sampled, spill_directory


def _take_original_population(
    prepared_splits,
    original_holder: list,
    source_files: list[str],
    config: dict,
    *,
    rebuild: Callable[..., tuple],
    require_rebuild: bool = False,
    session=None,
):
    """Consume the initial original frame or rebuild it when no split owner is active."""
    if prepared_splits is not None:
        return None
    if original_holder:
        return original_holder.pop()
    if session is not None:
        return session.load_original()
    frame, _, _ = rebuild(source_files, config=config)
    if frame is None and require_rebuild:
        raise RuntimeError("Failed to rebuild original combined files dataframe for later HP slice")
    return frame
