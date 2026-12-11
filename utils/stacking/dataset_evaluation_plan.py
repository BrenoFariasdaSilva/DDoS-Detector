"""Prepare a single dataset evaluation plan and its recoverable work.

The ordered experiment plan and its result fingerprints are computed independently
of matrix allocation, classifier construction and feature iteration.
"""

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

EvaluationCombination = tuple[str, bool, float | None, str]


@dataclass(frozen=True)
class DatasetEvaluationPlan:
    """Selected feature modes, classifiers, and the source grid order."""

    ga_selected_features: Any
    rfe_selected_features: Any
    extra_trees_selected_features: Any
    feature_sets_config: dict
    feature_mode_names: list[str]
    planned_models: dict
    stacking_enabled: bool
    evaluation_plan: list[EvaluationCombination]


@dataclass(frozen=True)
class DatasetProvenance:
    """Ordered source metadata used to address fitted PCA and model artifacts."""

    numeric_columns: list[str]
    target_column: str
    sample_count: int
    source_files: list[str]
    pca_context: dict


class FeaturePlanningRuntime(Protocol):
    """Collaborators supplied by the public Stacking entry point."""

    build_evaluation_plan: Callable[..., Any]
    list_grid_feature_modes: Callable[..., Any]
    retain_stacking_classifier_plan: Callable[..., Any]
    sanitize_and_verify_feature_selections: Callable[..., Any]


class DatasetProvenanceRuntime(Protocol):
    """Collaborators supplied by the public Stacking entry point."""

    feature_columns_without_lstm_metadata: Callable[..., Any]
    get_current_experiment_run: Callable[..., Any]
    normalize_metadata_for_json: Callable[..., Any]
    np: Any
    resolve_path_represents_directory: Callable[..., Any]


class CacheForecastRuntime(Protocol):
    """Collaborators supplied by the public Stacking entry point."""

    BackgroundColors: Any
    Style: Any
    annotate_previous_run_durations: Callable[..., Any]
    build_feature_process_metadata: Callable[..., Any]
    build_feature_process_plan: Callable[..., Any]
    get_current_experiment_run: Callable[..., Any]
    initialize_new_best_result_state: Callable[..., Any]
    load_cache_results: Callable[..., Any]
    partition_evaluation_plan_by_cache: Callable[..., Any]
    print_dataset_evaluation_header: Callable[..., Any]


def prepare_feature_plan(
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    extra_trees_selected_features,
    base_models,
    planned_classifier_names,
    artifact_recovery_target,
    feature_mode_name,
    hyperparameters_enabled,
    hyperparams_map,
    augmentation_ratio,
    grid_progress,
    config: dict,
    *,
    _runtime: FeaturePlanningRuntime,
) -> DatasetEvaluationPlan:
    """Select executable features and classifiers while keeping the shared grid order."""
    planned_classifier_names = (
        list(planned_classifier_names) if planned_classifier_names is not None else None
    )  # Normalize optional group classifier filter.
    if config.get("stacking", {}).get(
        "stacking_only", False
    ):  # Enforce stacking-only semantics for direct and legacy evaluation callers.
        planned_classifier_names = [
            "StackingClassifier"
        ]  # Remove every individual classifier from the executable model subset.
    stacking_enabled = (
        config.get("stacking", {}).get("methods", {}).get("stacking", True)
    )  # Resolve stacking toggle from config
    if planned_classifier_names is not None:  # Apply skip-filtered classifier selection when supplied.
        stacking_enabled = (
            stacking_enabled and "StackingClassifier" in planned_classifier_names
        )  # Run stacking only when current eligible group includes it.
    if artifact_recovery_target is not None:
        stacking_enabled = (
            artifact_recovery_target[1] == "StackingClassifier"
        )  # Restrict recovery to the missing classifier identity.

    ga_selected_features, rfe_selected_features, extra_trees_selected_features = (
        _runtime.sanitize_and_verify_feature_selections(
            ga_selected_features, rfe_selected_features, extra_trees_selected_features, feature_names, config=config
        )
    )  # Sanitize and verify GA/RFE/Extra Trees feature selections against available features

    feature_sets_config = dict(
        config.get("stacking", {}).get("feature_sets_config", {})
    )  # Copy feature strategy config so grid-specific enforcement cannot mutate global configuration
    if (
        not config.get("stacking", {}).get("methods", {}).get("feature_selection", True)
    ):  # Feature selection disabled: only the full-feature baseline may be generated
        feature_sets_config = {
            "use_full": True,
            "use_pca": False,
            "use_rfe": False,
            "use_ga": False,
            "use_extra_trees": False,
            "explicit_features": [],
        }  # Suppress every selection strategy without mutating CLI/config state

    feature_mode_names = (
        [artifact_recovery_target[0]]
        if artifact_recovery_target is not None
        else _runtime.list_grid_feature_modes(
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            extra_trees_selected_features,
            feature_names,
            config=config,
        )
    )  # Resolve the full plan or one missing artifact mode.
    if (
        feature_mode_name is not None
    ):  # Restrict sequential execution to one canonical feature-set group when requested.
        if (
            feature_mode_name not in feature_mode_names
        ):  # Reject scheduling identities absent from actual assembled feature modes.
            raise ValueError(
                f"Unknown evaluation feature mode: {feature_mode_name}"
            )  # Surface canonical plan and execution mismatch.
        feature_mode_names = [feature_mode_name]  # Evaluate only current canonical feature-set group.
    planned_models = (
        base_models
        if planned_classifier_names is None
        else {name: base_models[name] for name in planned_classifier_names if name in base_models}
    )  # Restrict planned individual classifiers when skip filtering supplied names.
    planned_models = (
        planned_models
        if artifact_recovery_target is None
        else (
            {artifact_recovery_target[1]: base_models[artifact_recovery_target[1]]}
            if artifact_recovery_target[1] != "StackingClassifier"
            else {}
        )
    )  # Keep recovery progress limited to the missing artifact.
    if grid_progress is None:  # Build the exact standalone plan for the current data and HP slice
        evaluation_plan = _runtime.build_evaluation_plan(
            [(bool(hyperparameters_enabled), planned_models, hyperparams_map or {})],
            [augmentation_ratio],
            feature_mode_names,
            stacking_enabled,
        )  # Build the standalone ordered runtime combinations
        evaluation_plan = _runtime.retain_stacking_classifier_plan(
            evaluation_plan, config.get("stacking", {}).get("stacking_only", False)
        )  # Enforce isolated stacking for direct evaluation callers.
    else:  # Reuse the complete ordered plan that created the shared full-grid progress bar
        evaluation_plan = grid_progress["evaluation_plan"]  # Reuse the authoritative full-grid plan source
    return DatasetEvaluationPlan(
        ga_selected_features,
        rfe_selected_features,
        extra_trees_selected_features,
        feature_sets_config,
        feature_mode_names,
        planned_models,
        stacking_enabled,
        evaluation_plan,
    )


def describe_dataset_provenance(
    file,
    df,
    prepared_original_splits,
    source_files,
    execution_mode_str,
    experiment_mode,
    data_source_label,
    augmentation_ratio,
    attack_types_combined,
    artifact_recovery_target,
    config: dict,
    *,
    _runtime: DatasetProvenanceRuntime,
) -> DatasetProvenance:
    """Build exact source and split identity from the frame or its run-local owner."""
    if prepared_original_splits is not None:
        if (
            df is not None
            or execution_mode_str != "combined_files"
            or experiment_mode not in ("original_only", "original_training_augmented_training")
            or artifact_recovery_target is not None
            or prepared_original_splits.run != _runtime.get_current_experiment_run(config)
            or prepared_original_splits.seed != config.get("evaluation", {}).get("random_state", 42)
        ):
            raise ValueError("Incompatible run-local original split owner")
        pca_input_feature_names = list(prepared_original_splits.numeric_columns)
        target_column_name = prepared_original_splits.target_column
        original_sample_count = prepared_original_splits.sample_count
    else:
        pca_input_feature_names = _runtime.feature_columns_without_lstm_metadata(
            [str(column) for column in df.iloc[:0, :-1].select_dtypes(include=_runtime.np.number).columns]
        )  # Capture the exact ordered numeric columns consumed by scaling and PCA.
        target_column_name = str(df.columns[-1])  # Capture the positional target column used by the split flow.
        original_sample_count = int(len(df))  # Record the original sample population before splitting.
    if source_files is not None:  # Use caller-supplied provenance for combined or explicitly sourced evaluation data.
        pca_source_files = [
            str(source_file) for source_file in source_files
        ]  # Preserve the caller's source order for deterministic combined-row provenance.
    elif not _runtime.resolve_path_represents_directory(
        str(file)
    ):  # Infer the unambiguous original single-file source.
        pca_source_files = [str(file)]  # Use the evaluated file itself as complete source provenance.
    else:  # Refuse inference for combined directories with undisclosed original source files.
        pca_source_files = []  # Disable persistent PCA reuse when source provenance cannot be proven.
    pca_cache_context = {  # Record the exact split and data-variant semantics that determine PCA fitting input.
        "execution_mode": str(execution_mode_str),  # Store separate-file or combined-file execution semantics.
        "data_source": data_source_label,  # Preserve baseline or train-augmentation source identity.
        "experiment_mode": experiment_mode,  # Isolate PCA artifacts by training methodology.
        "augmentation_ratio": augmentation_ratio,  # Preserve exact train-augmentation ratio when active.
        "target_column": target_column_name,  # Store the positional target column identity.
        "original_sample_count": original_sample_count,  # Store the original population size before splitting.
        "augmented_sample_count": (
            0 if experiment_mode == "original_only" else None
        ),  # Preserve baseline PCA identity and fill train augmentation count later.
        "test_size": 0.2,  # Store the fixed split ratio used by prepare_evaluation_data_splits.
        "random_state": (
            config.get("evaluation", {}).get("random_state", 42)
        ),  # Store the active split seed used by prepare_evaluation_data_splits.
        "experiment_run": _runtime.get_current_experiment_run(
            config
        ),  # Store the active run for fitted preprocessing isolation.
        "stratified": True,  # Store the stratified split semantics used by scale_and_split.
        "augmentation_merged_into_training_after_split": (
            experiment_mode == "original_training_augmented_training"
        ),  # Record split-local train augmentation semantics.
        "attack_types": _runtime.normalize_metadata_for_json(
            attack_types_combined
        ),  # Store combined-mode label scope when available.
    }  # Complete the split and evaluation identity payload.
    return DatasetProvenance(
        pca_input_feature_names, target_column_name, original_sample_count, pca_source_files, pca_cache_context
    )


def forecast_pending_evaluation(
    file,
    cache_ref_file,
    artifact_recovery_target,
    feature_names,
    pca_n_components,
    plan: DatasetEvaluationPlan,
    original_sample_count: int,
    data_source_label,
    execution_mode_str,
    attack_types_combined,
    grid_progress,
    config: dict,
    *,
    _runtime: CacheForecastRuntime,
) -> tuple[Any, dict, list[dict] | None]:
    """Recover compatible rows and report the cache-aware pending grid once."""
    evaluation_plan = plan.evaluation_plan
    ga_selected_features = plan.ga_selected_features
    rfe_selected_features = plan.rfe_selected_features
    extra_trees_selected_features = plan.extra_trees_selected_features
    if cache_ref_file is not None:  # Prefer explicit cache reference from the caller.
        effective_cache_ref = cache_ref_file  # Use caller cache reference for every completed result.
    elif file != "combined_files_combined":  # Use dataset path when it is a concrete cache reference.
        effective_cache_ref = file  # Use dataset file or directory for cache routing.
    else:  # Preserve the sentinel as an invalid persistence destination.
        effective_cache_ref = None  # Force persistence failure if a finalized result has no cache destination.
    cache_dict = {}  # Initialize empty cache dictionary as fallback when no cache file exists
    if effective_cache_ref is not None and artifact_recovery_target is None:
        try:
            cache_dict = _runtime.load_cache_results(
                effective_cache_ref, config=config
            )  # Load results keyed by the complete semantic identity.
            if cache_dict:
                print(
                    f"{_runtime.BackgroundColors.GREEN}Resume: loaded"
                    f" {_runtime.BackgroundColors.CYAN}{len(cache_dict)}{_runtime.BackgroundColors.GREEN} cached"
                    f" result(s) from previous run.{_runtime.Style.RESET_ALL}"
                )
        except Exception:
            _exit_if_coordinator_memory_exhaustion()
            raise  # An unreadable cache cannot establish a miss.
        _runtime.initialize_new_best_result_state(
            effective_cache_ref, cache_dict, config=config
        )  # Seed dataset-best state from loaded authoritative rows without notification.
    pending_run_duration_tasks = (
        None  # Default to unavailable pending-run duration when no authoritative task plan exists.
    )
    pending_plan_cached_results = None  # Reuse cache-classified results for optional plan logging.
    pending_plan_by_feature = None  # Reuse cache-classified pending tasks for optional plan logging.
    if (
        artifact_recovery_target is None and effective_cache_ref is not None
    ):  # Build current-run pending duration state only for ordinary executable plans.
        feature_metadata_by_name = _runtime.build_feature_process_metadata(
            feature_names,
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            extra_trees_selected_features,
        )  # Build compact feature descriptors for task identity.
        plan_feature_mode_names = list(
            dict.fromkeys(item[0] for item in evaluation_plan)
        )  # Preserve plan-owned feature ordering for full-run pending totals.
        if all(
            name in feature_metadata_by_name for name in plan_feature_mode_names
        ):  # Use cache-aware pending totals only when every planned feature has descriptors.
            pending_plan_tasks = _runtime.build_feature_process_plan(
                evaluation_plan,
                feature_metadata_by_name,
                original_sample_count,
                file,
                execution_mode_str,
                _runtime.get_current_experiment_run(config),
            )  # Build authoritative global task identities.
            if grid_progress is not None:
                next_position = grid_progress["current_combination"]
                pending_plan_tasks = [task for task in pending_plan_tasks if task["global_id"] >= next_position]
            _runtime.annotate_previous_run_durations(
                pending_plan_tasks, effective_cache_ref, config, attack_types_combined, cache_dict
            )  # Resolve historical durations once for the current run plan.
            pending_plan_cached_results, pending_plan_by_feature = _runtime.partition_evaluation_plan_by_cache(
                pending_plan_tasks, cache_dict, plan_feature_mode_names, attack_types_combined
            )  # Exclude already persisted current-run work from pending totals.
            pending_run_duration_tasks = [
                task for queue_tasks in pending_plan_by_feature.values() for task in queue_tasks
            ]  # Keep only actual current-run pending tasks.

    if artifact_recovery_target is None and (grid_progress is None or not grid_progress.get("plan_printed", False)):
        if (
            pending_plan_by_feature is not None and pending_plan_cached_results is not None
        ):  # Reuse the already cache-classified pending plan.
            _runtime.print_dataset_evaluation_header(
                data_source_label,
                evaluation_plan,
                execution_mode_str,
                attack_types_combined,
                cached_results=pending_plan_cached_results,
                pending_by_feature=pending_plan_by_feature,
            )  # Print cache-aware recovered and pending plan blocks.
        else:
            _runtime.print_dataset_evaluation_header(
                data_source_label, evaluation_plan, execution_mode_str, attack_types_combined
            )  # Preserve plan reporting for feature modes without compact descriptors.
        if grid_progress is not None:
            grid_progress["plan_printed"] = True  # Prevent per-ratio plan messages for the shared grid.
    return effective_cache_ref, cache_dict, pending_run_duration_tasks
