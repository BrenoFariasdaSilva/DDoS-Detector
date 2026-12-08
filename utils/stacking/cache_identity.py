"""Cache identity for Stacking."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from typing import Optional
from utils.stacking import result_serialization
import json
import pandas as pd


def build_resume_cache_key(
    execution_mode_str: str,
    data_source_label: str,
    experiment_mode: str,
    augmentation_ratio,
    attack_types_combined,
    feature_set: str,
    model_name: str,
    hyperparameters_enabled: bool = False,
    *,
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    send_exception_via_telegram: Any,
) -> tuple:
    """
    Build a deterministic, collision-free resume cache key for one evaluation unit.

    :param execution_mode_str: Execution mode string (e.g., 'separate_files' or 'combined_files')
    :param data_source_label: Data source label (e.g., 'Original' or 'Augmented@50%')
    :param experiment_mode: Experiment mode string (e.g., 'original_only' or 'original_training_augmented_testing')
    :param augmentation_ratio: Augmentation ratio float or None for original-only experiments
    :param attack_types_combined: List of attack type strings for combined files mode or None
    :param feature_set: Feature set name string (e.g., 'Full Features' or 'GA Features')
    :param model_name: Model name string (e.g., 'Random Forest' or 'StackingClassifier')
    :return: Hashable tuple uniquely identifying the evaluation unit across all dimensions
    """

    # Build a deterministic cache key tuple from all relevant dimensions, using JSON serialization for complex fields to
    # ensure hashability and uniqueness
    try:
        attack_key = (
            json.dumps(sorted(str(a) for a in attack_types_combined), sort_keys=True)
            if attack_types_combined
            else "None"
        )  # Serialize attack types deterministically or use sentinel string
        resolved_ratio = resolve_persisted_augmentation_ratio(
            experiment_mode, augmentation_ratio
        )  # Normalize baseline ratios before identity construction.
        ratio_key = (
            str(resolved_ratio) if resolved_ratio is not None else "None"
        )  # Serialize augmentation ratio as string or use sentinel
        hyperparameter_mode_key = (
            "optimized" if hyperparameters_enabled else "default"
        )  # Distinguish default and optimized evaluations so resume never crosses HP modes
        return (
            execution_mode_str,
            data_source_label,
            experiment_mode,
            ratio_key,
            attack_key,
            hyperparameter_mode_key,
            feature_set,
            model_name,
        )  # Return tuple covering all dimensions that uniquely identify an evaluation unit
    except Exception as e:  # Catch any unexpected errors in key construction
        print(str(e))  # Log the error message for debugging
        send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Send the exception details via Telegram for monitoring
        raise  # Re-raise the exception to allow upstream handling if necessary


def build_cached_rerun_identity_from_row(row: Any) -> tuple:
    """
    Build cached rerun identity from persisted experiment columns.

    :param row: Persisted cache row.
    :return: Hashable cached rerun identity.
    """

    fields = (
        "execution_mode",
        "data_source",
        "augmentation_ratio",
        "feature_selection_enabled",
        "hyperparameters_enabled",
        "data_augmentation_enabled",
        "hyperparameter_mode",
        "feature_set",
        "classifier_type",
        "model_name",
        "model",
    )  # Preserve exact persisted rerun identity columns.
    return tuple(
        (field, str(row.get(field, "")).strip()) for field in fields
    )  # Exclude run-result metadata from cached rerun identity.


def find_cached_rerun_result(
    task: dict,
    cache_dict: Optional[dict],
    *,
    resolve_boolean_value: Callable[..., Any],
    resolve_hyperparameter_mode_from_row: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
) -> Optional[dict]:
    """
    Find persisted rerun row matching one generated task.

    :param task: Generated evaluation task.
    :param cache_dict: Persisted cached rerun rows.
    :return: Matching persisted rerun row, or None.
    """

    expected_ratio = resolve_persisted_augmentation_ratio(
        task["experiment_mode"], task["augmentation_ratio"]
    )  # Normalize generated augmentation ratio to persisted form.
    expected_mode = (
        "Optimized Hyperparameters" if task["hyperparameters_enabled"] else "Default Hyperparameters"
    )  # Preserve generated hyperparameter mode semantics.
    expected_feature_selection = (
        task["feature_set"] != "Full Features"
    )  # Match existing persisted full-feature selection semantics.
    expected_augmentation = (
        task["augmentation_ratio"] is not None
    )  # Match existing persisted augmented-testing semantics.
    for result_entry in (cache_dict or {}).values():  # Inspect every canonical persisted rerun experiment.
        if str(result_entry.get("execution_mode", "")) != task["execution_mode"]:  # Require execution mode identity.
            continue  # Skip another execution mode.
        if str(result_entry.get("data_source", "")) != task["data_source_label"]:  # Require data source identity.
            continue  # Skip another data source.
        if (
            resolve_persisted_augmentation_ratio(
                result_entry.get("experiment_mode", "original_only"), result_entry.get("augmentation_ratio")
            )
            != expected_ratio
        ):  # Require augmentation ratio identity.
            continue  # Skip another augmentation ratio.
        if (
            resolve_boolean_value(result_entry.get("feature_selection_enabled"), False) != expected_feature_selection
        ):  # Require feature-selection identity.
            continue  # Skip another feature-selection mode.
        if resolve_boolean_value(result_entry.get("hyperparameters_enabled"), False) != bool(
            task["hyperparameters_enabled"]
        ):  # Require hyperparameter toggle identity.
            continue  # Skip another hyperparameter toggle.
        if (
            resolve_boolean_value(result_entry.get("data_augmentation_enabled"), False) != expected_augmentation
        ):  # Require augmentation toggle identity.
            continue  # Skip another augmentation toggle.
        if resolve_hyperparameter_mode_from_row(result_entry) != expected_mode:  # Require hyperparameter mode identity.
            continue  # Skip another hyperparameter mode.
        if (
            str(result_entry.get("feature_set", "")) != task["feature_set"]
            or str(result_entry.get("model_name", "")) != task["classifier_name"]
        ):  # Require generated feature and classifier identity.
            continue  # Skip another feature or classifier.
        return result_entry  # Return first canonical persisted match in stable source order.
    return None  # Report no persisted rerun match.


def normalize_cache_dataframe(
    df: pd.DataFrame,
    config: Optional[dict] = None,
    expected_experiment_run: Optional[int] = None,
    source_path: str = 'cache dataframe',
    *,
    CONFIG: dict,
    add_hardware_column: Callable[..., Any],
    get_cache_results_csv_columns: Callable[..., Any],
    get_current_experiment_run: Callable[..., Any],
    normalize_experiment_run_column: Callable[..., Any],
    normalize_result_feature_metadata: Callable[..., Any],
    normalize_stacking_metric_columns: Callable[..., Any],
    resolve_hyperparameter_mode_from_row: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    resolve_persisted_data_augmentation_enabled: Callable[..., Any],
    resolve_persisted_feature_selection_enabled: Callable[..., Any],
    validate_experiment_runs: Callable[..., Any],
) -> pd.DataFrame:
    """
    Normalize cache rows from current and legacy temporary cache schemas.

    :param df: Cache DataFrame to normalize.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Cache DataFrame using the canonical temporary cache schema.
    """

    return result_serialization.normalize_cache_dataframe(
        df,
        config,
        expected_experiment_run,
        source_path,
        CONFIG=CONFIG,
        add_hardware_column=add_hardware_column,
        get_cache_results_csv_columns=get_cache_results_csv_columns,
        get_current_experiment_run=get_current_experiment_run,
        normalize_experiment_run_column=normalize_experiment_run_column,
        normalize_result_feature_metadata=normalize_result_feature_metadata,
        normalize_stacking_metric_columns=normalize_stacking_metric_columns,
        pd=pd,
        resolve_hyperparameter_mode_from_row=resolve_hyperparameter_mode_from_row,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        resolve_persisted_feature_selection_enabled=resolve_persisted_feature_selection_enabled,
        validate_experiment_runs=validate_experiment_runs,
    )


def prepare_cache_dataframe(
    df: pd.DataFrame,
    config: Optional[dict] = None,
    expected_experiment_run: Optional[int] = None,
    source_path: str = 'cache dataframe',
    *,
    deduplicate_cache_dataframe: Callable[..., Any],
    get_cache_results_csv_columns: Callable[..., Any],
    normalize_cache_dataframe: Callable[..., Any],
) -> pd.DataFrame:
    """
    Normalize, deduplicate, and order temporary cache rows.

    :param df: Cache DataFrame to prepare for reading or writing.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Prepared cache DataFrame using the canonical schema.
    """

    normalized_df = normalize_cache_dataframe(
        df, config=config, expected_experiment_run=expected_experiment_run, source_path=source_path
    )  # Normalize current and legacy cache schemas.
    deduped_df = deduplicate_cache_dataframe(normalized_df)  # Remove duplicate rows by resume identity.
    ordered_df = deduped_df[get_cache_results_csv_columns(config)]  # Enforce canonical cache column order.

    return ordered_df  # Return prepared cache rows.
