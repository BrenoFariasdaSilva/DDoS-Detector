"""Worker experiment planning for Stacking."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from sklearn.base import clone
from typing import Any
from typing import List
from typing import Optional
from typing import Tuple
from utils.stacking import runtime_planning
from utils.stacking.planning import resolve_feature_set_worker_key
from utils.stacking.synthetic_provenance import describe_synthetic_source
import math
import os


def list_grid_feature_modes(
    ga_selected_features: Optional[List[Any]],
    pca_n_components: Optional[int],
    rfe_selected_features: Optional[List[Any]],
    extra_trees_selected_features: Optional[List[Any]],
    feature_names: List[Any],
    config: Optional[dict] = None,
    *,
    CONFIG: dict,
    sanitize_feature_name: Callable[..., Any],
) -> List[str]:
    """
    List the feature modes that the sequential evaluation iterator will generate.

    :param ga_selected_features: Selected feature names produced by GA, if available
    :param pca_n_components: Number of PCA components to use, if available
    :param rfe_selected_features: Selected feature names produced by RFE, if available
    :param extra_trees_selected_features: Selected feature names produced by Extra Trees, if available
    :param feature_names: List of available feature names in the dataset
    :param config: Optional configuration dictionary; uses global CONFIG when None
    :return: Ordered feature mode names that will be generated
    """
    if config is None:  # If no config provided
        config = CONFIG  # Use global CONFIG

    methods_cfg = config.get("stacking", {}).get("methods", {})  # Read feature-selection method toggle
    if not methods_cfg.get(
        "feature_selection", True
    ):  # Disabled feature selection always produces only the required full-feature baseline
        return ["Full Features"]  # Return only the full-feature baseline

    feature_sets_config = config.get("stacking", {}).get("feature_sets_config", {})  # Read enabled feature strategies
    feature_signatures: set[Tuple[str, Any]] = (
        set()
    )  # Track semantic feature-set identities to mirror assembly behavior
    feature_modes = []  # Accumulate only feature modes enabled by the resolved configuration
    if feature_sets_config.get(
        "use_full", True
    ):  # Include Full Features only when its config or CLI strategy is enabled
        full_signature = (
            "features",
            tuple(sorted(sanitize_feature_name(name) for name in feature_names)),
        )  # Build full-feature identity
        feature_signatures.add(full_signature)  # Register full-feature identity for duplicate suppression
        feature_modes.append("Full Features")  # Add the enabled full-feature mode first

    explicit_features = (
        feature_sets_config.get("explicit_features", []) or []
    )  # Read optional explicit feature strategy
    sanitized_col_map = {sanitize_feature_name(name): name for name in feature_names}  # Build normalized feature lookup
    valid_explicit = list(
        dict.fromkeys(
            sanitized_col_map[sanitize_feature_name(name)]
            for name in explicit_features
            if sanitize_feature_name(name) in sanitized_col_map
        )
    )  # Resolve valid explicit features without duplicates
    if valid_explicit:  # Count explicit mode only when at least one requested feature exists
        explicit_signature = (
            "features",
            tuple(sorted(sanitize_feature_name(name) for name in valid_explicit)),
        )  # Build explicit feature identity
        if explicit_signature not in feature_signatures:  # Count explicit only when semantically distinct
            feature_signatures.add(explicit_signature)  # Register explicit feature identity
            feature_modes.append("Explicit Features")  # Add the distinct explicit feature mode

    if (
        feature_sets_config.get("use_extra_trees", True) and extra_trees_selected_features
    ):  # Count Extra Trees only when enabled and backed by a non-empty artifact
        extra_trees_signature = (
            "features",
            tuple(sorted(sanitize_feature_name(name) for name in extra_trees_selected_features)),
        )  # Build Extra Trees feature identity
        if extra_trees_signature not in feature_signatures:  # Count Extra Trees only when semantically distinct
            feature_signatures.add(extra_trees_signature)  # Register Extra Trees feature identity
            feature_modes.append("Extra Trees Features")  # Add the distinct Extra Trees feature mode

    if (
        feature_sets_config.get("use_ga", True) and ga_selected_features
    ):  # Count GA only when enabled and backed by a non-empty artifact
        ga_signature = (
            "features",
            tuple(sorted(sanitize_feature_name(name) for name in ga_selected_features)),
        )  # Build GA feature identity
        if ga_signature not in feature_signatures:  # Count GA only when semantically distinct
            feature_signatures.add(ga_signature)  # Register GA feature identity
            feature_modes.append("GA Features")  # Add the distinct GA feature mode

    if (
        feature_sets_config.get("use_pca", True) and pca_n_components
    ):  # Count PCA only when enabled and backed by a valid component count
        pca_signature = ("pca", int(min(pca_n_components, len(feature_names))))  # Build PCA component-space identity
        if pca_signature not in feature_signatures:  # Count PCA only when distinct from existing modes
            feature_signatures.add(pca_signature)  # Register PCA component identity
            feature_modes.append("PCA Components")  # Add the PCA feature mode

    if (
        feature_sets_config.get("use_rfe", True) and rfe_selected_features
    ):  # Count RFE only when enabled and backed by a non-empty artifact
        rfe_signature = (
            "features",
            tuple(sorted(sanitize_feature_name(name) for name in rfe_selected_features)),
        )  # Build RFE feature identity
        if rfe_signature not in feature_signatures:  # Count RFE only when semantically distinct
            feature_signatures.add(rfe_signature)  # Register RFE feature identity
            feature_modes.append("RFE Features")  # Add the distinct RFE feature mode

    return feature_modes  # Return the exact ordered feature modes expected from sequential evaluation


def persistent_feature_set_processes_enabled(
    feature_mode_names: List[str],
    config: Optional[dict] = None,
    *,
    CONFIG: dict,
    validate_feature_set_workers: Callable[..., Any],
) -> bool:
    """
    Resolve whether persistent feature-set processes are enabled for a complete grid.

    :param feature_mode_names: Ordered runtime feature-set names in the evaluation plan.
    :param config: Runtime configuration dictionary.
    :return: True when every active feature set has exactly one persistent process.
    """
    if config is None:  # Use global configuration when no explicit configuration is supplied
        config = CONFIG  # Assign the global runtime configuration
    worker_counts = validate_feature_set_workers(
        config.get("evaluation", {}).get("feature_set_workers", None)
    )  # Normalize the effective process mapping
    if not any(worker_counts.values()):  # Preserve the established sequential path when every count is zero
        return False  # Report disabled persistent feature-set multiprocessing
    active_keys = [
        resolve_feature_set_worker_key(name) for name in feature_mode_names
    ]  # Resolve every active runtime feature set
    if any(
        worker_counts[key] != 1 for key in active_keys
    ):  # Require one persistent process for every active feature set
        raise ValueError(
            f"Persistent feature-set execution requires exactly one worker for every active feature set: {active_keys}"
        )  # Reject partial process mappings
    inactive_positive_keys = [
        key for key, count in worker_counts.items() if count == 1 and key not in active_keys
    ]  # Identify configured workers without an active feature queue
    if inactive_positive_keys:  # Reject process creation for feature sets absent from the plan
        raise ValueError(
            f"Configured feature-set workers have no active evaluation plan: {inactive_positive_keys}"
        )  # Prevent misleading idle workers outside the requested plan
    return True  # Enable one persistent process per active feature set


def build_feature_process_plan(
    evaluation_plan: List[Tuple[str, bool, Optional[float], str]],
    feature_metadata: dict,
    original_sample_count: int,
    file: str,
    execution_mode_str: str,
    experiment_run: int = 1,
    plan_global_ids: Optional[dict] = None,
    canonical_total: Optional[int] = None,
    *,
    generate_experiment_id: Callable[..., Any],
    validate_experiment_runs: Callable[..., Any],
) -> List[dict]:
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
    return runtime_planning.build_feature_process_plan(
        evaluation_plan,
        feature_metadata,
        original_sample_count,
        file,
        execution_mode_str,
        experiment_run,
        plan_global_ids,
        canonical_total,
        generate_experiment_id=generate_experiment_id,
        math=math,
        resolve_feature_set_worker_key=resolve_feature_set_worker_key,
        validate_experiment_runs=validate_experiment_runs,
    )


def feature_process_cache_result(
    task: dict,
    cache_dict: Optional[dict],
    attack_types_combined: Any,
    *,
    build_resume_cache_key: Callable[..., Any],
    is_lstm_classifier_name: Callable[..., Any],
) -> Optional[dict]:
    """
    Resolve one shape-compatible cached result for a process task.

    :param task: Small feature-process task descriptor.
    :param cache_dict: Resume cache mapping keyed by production identities.
    :param attack_types_combined: Combined attack scope, or None.
    :return: Compatible cached result dictionary, or None.
    """
    if (
        task.get("experiment_mode") == "original_training_augmented_training"
    ):  # Require a fresh fit until cache rows carry complete split and synthetic provenance.
        return None  # Prevent incomplete historical cache metadata from authorizing augmented-training reuse.
    if not cache_dict:  # Return a cache miss when no recovered entries exist
        return None  # Signal that this task remains pending
    resume_key = build_resume_cache_key(
        task["execution_mode"],
        task["data_source_label"],
        task["experiment_mode"],
        task["augmentation_ratio"],
        attack_types_combined,
        task["feature_set"],
        task["classifier_name"],
        task["hyperparameters_enabled"],
    )  # Build the unchanged complete cache identity
    cached_result = cache_dict.get(resume_key)  # Read the candidate cache row without mutation
    if cached_result is None:  # Return a cache miss for an absent identity
        return None  # Keep the task pending
    cached_feature_names = cached_result.get("features_list")  # Read ordered persisted feature identity
    expected_test_count = task.get(
        "expected_n_samples_test"
    )  # Read exact original count or deferred augmented cardinality
    sample_counts_compatible = (
        True
        if is_lstm_classifier_name(task.get("classifier_name"))
        else int(cached_result.get("n_samples_train", -1)) == int(task["expected_n_samples_train"])
    )  # LSTM sequence counts are produced after verified windowing.
    test_count_compatible = (
        is_lstm_classifier_name(task.get("classifier_name"))
        or expected_test_count is None
        or int(cached_result.get("n_samples_test", -1)) == int(expected_test_count)
    )  # Avoid opening augmentation rows solely to validate cached ratio cardinality
    compatible = (
        int(cached_result.get("n_features", -1)) == int(task["expected_n_features"])
        and [str(name) for name in (cached_feature_names if isinstance(cached_feature_names, list) else [])]
        == [str(name) for name in task["expected_feature_names"]]
        and sample_counts_compatible
        and test_count_compatible
    )  # Require exact active shape and ordered feature identity
    return cached_result if compatible else None  # Return only a fully compatible cached result


def build_feature_process_artifact_context(
    task: dict,
    process_payload: dict,
    model_prototype: Any,
    *,
    build_stacking_model_artifact_context: Callable[..., Any],
    hpo_compatible_pca: Callable[..., Any],
) -> dict:
    """
    Build an original-trained model artifact context for a process task.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param model_prototype: Unfitted estimator prototype with effective parameters.
    :return: Deterministic production model artifact context.
    """
    transformer = (
        hpo_compatible_pca(int(task["expected_n_features"]), process_payload["config"])
        if task["feature_set"] == "PCA Components"
        else None
    )  # Build the equivalent configured PCA identity when required
    artifact_feature_set = (  # Preserve the existing model slot identity
        f"{task['feature_set']} -"
        f" {'Optimized Hyperparameters' if task['hyperparameters_enabled'] else 'Default Hyperparameters'}"
    )
    context = build_stacking_model_artifact_context(
        process_payload["file"],
        process_payload["source_files"],
        process_payload["execution_mode"],
        process_payload["attack_types_combined"],
        process_payload["target_column"],
        task["classifier_name"],
        model_prototype,
        artifact_feature_set,
        process_payload["input_feature_names"],
        task["expected_feature_names"],
        process_payload["label_classes"],
        transformer,
        task["hyperparameters_enabled"],
        task["experiment_run"],
        process_payload["config"].get("evaluation", {}).get("random_state", 42),
    )  # Build existing deterministic baseline identity.
    if (
        task["augmentation_ratio"] is not None
    ):  # Extend only train-augmentation artifacts without invalidating baseline artifacts.
        sources = process_payload.get("synthetic_source_snapshot")
        if sources is None:
            source_paths = process_payload["augmentation_file_paths"]
            sources = [describe_synthetic_source(Path(path).expanduser()) for path in source_paths]
        stacking_config = process_payload["config"].get("stacking", {})
        allocation = {"policy": "proportional", **(stacking_config.get("augmentation_allocation") or {})}
        context.update(
            {
                "artifact_type": "stacking_augmented_training_classifier",
                "training_data": "original_training_plus_synthetic",
                "experiment_mode": "original_training_augmented_training",
                "augmentation_ratio": float(task["augmentation_ratio"]),
                "synthetic_source_files": sources,
                "synthetic_identity_version": 1,
                "augmentation_policy": {
                    "allocation": allocation,
                    "selection": stacking_config.get("augmentation_selection", "legacy"),
                    "source": stacking_config.get("augmentation_source", "wgangp"),
                },
                "original_split_identity": process_payload.get("original_split_identity"),
            }
        )  # Require exact train augmentation and split provenance for reuse.
    return context  # Return baseline or augmented-training artifact identity.


def feature_process_model_artifact_valid(
    task: dict,
    process_payload: dict,
    model_prototype: Any,
    *,
    build_feature_process_artifact_context: Callable[..., Any],
    build_filename_safe_dataset_identity: Callable[..., Any],
    resolve_canonical_dataset_identity: Callable[..., Any],
    resolve_stacking_model_artifact_paths: Callable[..., Any],
    stacking_model_artifact_pair_is_valid: Callable[..., Any],
) -> bool:
    """
    Validate an original-trained model artifact required by an augmented task.

    :param task: Original-only feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param model_prototype: Unfitted estimator prototype with effective parameters.
    :return: True when the exact synchronized model and metadata pair is valid.
    """
    artifact_feature_set = (  # Preserve the existing model slot identity
        f"{task['feature_set']} -"
        f" {'Optimized Hyperparameters' if task['hyperparameters_enabled'] else 'Default Hyperparameters'}"
    )
    dataset_name = (
        build_filename_safe_dataset_identity(resolve_canonical_dataset_identity(str(process_payload["file"]), True))
        if process_payload["execution_mode"] == "combined_files"
        else os.path.basename(os.path.dirname(process_payload["file"]))
    )  # Resolve the established model directory identity
    artifact_context = build_feature_process_artifact_context(
        task, process_payload, model_prototype
    )  # Build the complete expected artifact provenance
    artifact_paths = resolve_stacking_model_artifact_paths(
        dataset_name,
        process_payload["file"],
        task["classifier_name"],
        artifact_feature_set,
        artifact_context,
        process_payload["config"],
    )  # Resolve the existing artifact pair paths
    return stacking_model_artifact_pair_is_valid(
        artifact_paths, artifact_context
    )  # Require synchronized metadata and model bytes


def build_feature_process_model_maps(config: dict, optimized_params: dict, *, get_models: Callable[..., Any]) -> dict:
    """
    Build default and optimized estimator prototype mappings.

    :param config: Runtime configuration dictionary.
    :param optimized_params: Applied optimized parameter mapping by classifier name.
    :return: Mapping keyed by hyperparameter mode boolean.
    """
    default_models = get_models(
        config=config
    )  # Rebuild default estimators so no model objects cross the process boundary
    optimized_models = {}  # Accumulate only planned optimized estimators
    for (
        model_name,
        params,
    ) in optimized_params.items():  # Rebuild each optimized prototype from the enabled default factory
        if model_name not in default_models:  # Ignore optimized metadata for disabled classifiers
            continue  # Move to the next optimized parameter record
        optimized_model = clone(default_models[model_name])  # Isolate optimized parameters from the default prototype
        optimized_model.set_params(**dict(params))  # Apply the exact coordinator-validated optimized parameters
        optimized_models[model_name] = optimized_model  # Store the rebuilt optimized prototype
    return {False: default_models, True: optimized_models}  # Return mode-isolated estimator prototypes
