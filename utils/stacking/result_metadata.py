"""Result metadata for Stacking."""

from __future__ import annotations

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from pathlib import Path
from typing import Any
from typing import List
from typing import Optional
from utils.stacking import result_serialization
import datetime
import json
import math
import numpy as np
import pandas as pd


def get_stacking_results_csv_columns(
    config: Optional[dict] = None, *, CONFIG: dict, get_default_stacking_config: Callable[..., Any]
) -> List[str]:
    """
    Resolve the configured final stacking results column order.

    :param config: Configuration dictionary, or None to use the global configuration.
    :return: Ordered list of final stacking results column names.
    """
    if config is None:  # Use global configuration when no configuration is provided.
        config = CONFIG  # Assign the global configuration reference.

    configured_columns = config.get("stacking", {}).get("results_csv_columns")
    columns = (
        list(configured_columns)
        if isinstance(configured_columns, list) and configured_columns
        else list(get_default_stacking_config()["results_csv_columns"])
    )
    if (
        config.get("stacking", {}).get("hpo_context")
        or config.get("stacking", {}).get("hpo_legacy_context")
        or config.get("stacking", {}).get("hpo_sources_by_feature")
    ) and "hpo_parameter_sources" not in columns:
        columns.append("hpo_parameter_sources")
    return columns


def get_cache_results_csv_columns(
    config: Optional[dict] = None, *, CONFIG: dict, get_default_stacking_config: Callable[..., Any]
) -> List[str]:
    """
    Resolve the configured temporary cache results column order.

    :param config: Configuration dictionary, or None to use the global configuration.
    :return: Ordered list of temporary cache results column names.
    """
    if config is None:  # Use global configuration when no configuration is provided.
        config = CONFIG  # Assign the global configuration reference.

    configured_columns = config.get("stacking", {}).get("cache_results_csv_columns")
    columns = (
        list(configured_columns)
        if isinstance(configured_columns, list) and configured_columns
        else list(get_default_stacking_config()["cache_results_csv_columns"])
    )
    if (
        config.get("stacking", {}).get("hpo_context")
        or config.get("stacking", {}).get("hpo_legacy_context")
        or config.get("stacking", {}).get("hpo_sources_by_feature")
    ) and "hpo_parameter_sources" not in columns:
        columns.append("hpo_parameter_sources")
    if "cache_provenance" not in columns:
        columns.append("cache_provenance")
    if "cache_schema_version" not in columns:
        columns.append("cache_schema_version")
    return columns


def result_file_schema_is_current(
    file_path: str, expected_columns: List[str], allow_additional_columns: bool = False
) -> bool:
    """
    Return whether one stacking CSV header uses canonical columns and ordering.

    :param file_path: Stacking result or cache CSV path to inspect.
    :param expected_columns: Canonical configured column order.
    :param allow_additional_columns: Whether legitimate extra columns may follow configured columns.
    :return: True when the persisted header uses the canonical configured schema.
    """
    try:  # Read only the header row without touching persisted values.
        header = pd.read_csv(file_path, nrows=0).columns  # Read persisted header names.
        columns = header.str.strip().tolist()  # Normalize header names.
        legacy_columns = {"precision", "recall", "f1_score"}  # Identify obsolete aggregate metric columns.
        if legacy_columns.intersection(columns):  # Reject persisted legacy metric names.
            return False  # Require persisted canonical names only.
        if allow_additional_columns:  # Preserve legitimate final-result extension columns after configured fields.
            return columns[: len(expected_columns)] == expected_columns  # Require exact canonical prefix ordering.
        return columns == expected_columns  # Require exact cache schema ordering.
    except Exception:  # Let normal validation report unreadable or malformed files.
        _exit_if_coordinator_memory_exhaustion()
        return False  # Treat unreadable headers as noncanonical.


def normalize_metadata_for_json(value: Any, depth: int = 0, *, normalize_metadata_for_json: Callable[..., Any]) -> Any:
    """
    Normalize metadata values into deterministic JSON-compatible structures.

    :param value: Metadata value to normalize.
    :param depth: Current recursion depth.
    :return: JSON-compatible normalized value.
    """
    return result_serialization.normalize_metadata_for_json(
        value,
        depth,
        Path=Path,
        datetime=datetime,
        json=json,
        math=math,
        normalize_metadata_for_json=normalize_metadata_for_json,
        np=np,
        pd=pd,
    )


def resolve_persisted_augmentation_ratio(
    experiment_mode: Any, augmentation_ratio: Any, *, has_serialized_value: Callable[..., Any]
) -> Any:
    """
    Resolve the persisted augmentation ratio for one result row.

    :param experiment_mode: Experiment mode metadata for the row.
    :param augmentation_ratio: Raw augmentation ratio metadata for the row.
    :return: Numeric 0.0 for baseline rows, preserved ratio for augmented rows, or None when unavailable.
    """
    normalized_mode = str(experiment_mode or "").strip().lower()  # Normalize experiment mode text.
    if normalized_mode == "original_only":  # Detect baseline rows explicitly.
        return 0.0  # Persist baseline rows with a numeric zero ratio.

    if not has_serialized_value(augmentation_ratio):  # Preserve missing ratios only for non-baseline rows.
        return None  # Return missing ratio for validation or legacy recovery.

    try:  # Normalize numeric ratio payloads.
        return float(augmentation_ratio)  # Return numeric ratio value.
    except Exception:  # Preserve non-numeric legacy payloads without guessing.
        _exit_if_coordinator_memory_exhaustion()
        return augmentation_ratio  # Return original ratio payload.


def resolve_persisted_data_augmentation_enabled(
    experiment_mode: Any,
    augmentation_ratio: Any,
    data_augmentation_enabled: Any,
    *,
    has_serialized_value: Callable[..., Any],
    resolve_boolean_value: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
) -> bool:
    """
    Resolve row-level data-augmentation metadata.

    :param experiment_mode: Experiment mode metadata for the row.
    :param augmentation_ratio: Augmentation ratio metadata for the row.
    :param data_augmentation_enabled: Raw data-augmentation flag from caller or cache.
    :return: Boolean indicating whether generated data was used for the row.
    """
    normalized_mode = str(experiment_mode or "").strip().lower()  # Normalize experiment mode text.
    if normalized_mode == "original_only":  # Detect baseline rows explicitly.
        return False  # Baseline rows do not use generated data.

    if normalized_mode in (
        "original_plus_augmented",
        "original_training_augmented_testing",
        "original_training_augmented_training",
    ):  # Detect legacy and current augmentation rows.
        return True  # Augmented rows use generated data.

    resolved_ratio = resolve_persisted_augmentation_ratio(
        experiment_mode, augmentation_ratio
    )  # Resolve ratio for legacy rows without explicit mode.
    try:  # Interpret numeric legacy ratios when mode metadata is unavailable.
        ratio_active = (
            float(resolved_ratio) > 0.0 if has_serialized_value(resolved_ratio) else False
        )  # Treat only positive numeric ratios as augmented.
    except Exception:  # Fall back to payload presence for non-numeric legacy ratios.
        _exit_if_coordinator_memory_exhaustion()
        ratio_active = has_serialized_value(resolved_ratio)  # Treat meaningful legacy ratio payload as augmented.

    return resolve_boolean_value(
        data_augmentation_enabled, ratio_active
    )  # Preserve explicit flag when recognized, otherwise use ratio-derived semantics.


def reorder_and_annotate_dataframe(
    df,
    config=None,
    *,
    CONFIG: dict,
    add_hardware_column: Callable[..., Any],
    get_stacking_results_csv_columns: Callable[..., Any],
    send_exception_via_telegram: Any,
):
    """
    Reorders DataFrame columns according to configuration and appends the hardware column.

    :param df: DataFrame containing stacking results to reorder
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Reordered DataFrame with hardware column appended at the proper position
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        column_order = get_stacking_results_csv_columns(
            config
        )  # Resolve the final results column order from configuration.
        df = add_hardware_column(df, column_order)  # Populate the hardware column before the final ordering pass.
        existing_columns = [
            col for col in column_order if col in df.columns
        ]  # Select configured columns that exist in the DataFrame.
        df = df[
            existing_columns + [c for c in df.columns if c not in existing_columns]
        ]  # Reorder configured columns first and preserve any extra columns after them.

        return df  # Return the reordered and annotated DataFrame
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def flatten_and_serialize_results(
    results_list,
    *,
    has_serialized_value: Callable[..., Any],
    normalize_metadata_for_json: Callable[..., Any],
    normalize_result_feature_metadata: Callable[..., Any],
    parse_persisted_experiment_run_value: Callable[..., Any],
    resolve_boolean_value: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    resolve_persisted_data_augmentation_enabled: Callable[..., Any],
    resolve_persisted_feature_selection_enabled: Callable[..., Any],
    send_exception_via_telegram: Any,
):
    """
    Flattens result dictionaries, truncates numeric metrics, and JSON-serializes nested fields.

    :param results_list: List of result dictionaries from classifier evaluation
    :return: List of flattened and serialized row dictionaries ready for DataFrame construction
    """
    try:
        return result_serialization.flatten_and_serialize_results(
            results_list,
            has_serialized_value=has_serialized_value,
            json=json,
            normalize_metadata_for_json=normalize_metadata_for_json,
            normalize_result_feature_metadata=normalize_result_feature_metadata,
            parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
            resolve_boolean_value=resolve_boolean_value,
            resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
            resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
            resolve_persisted_feature_selection_enabled=resolve_persisted_feature_selection_enabled,
        )
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
