"""Historical model recovery for Stacking."""

from __future__ import annotations

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from colorama import Style
from pathlib import Path
from typing import Any
from typing import List
from typing import Optional
from typing import Tuple
from utils.stacking import artifact_context
import hashlib
import json
import math
import numpy as np
import os
import pandas as pd
import sys


def extract_stacking_model_artifact_context(metadata: dict) -> dict:
    """
    Extract the identity-bound classifier context from companion metadata.

    :param metadata: Parsed classifier companion metadata.
    :return: Exact schema-version-one artifact context.
    """
    context_fields = (
        "artifact_type",
        "schema_version",
        "training_data",
        "experiment_run",
        "dataset_path",
        "source_files",
        "execution_mode",
        "attack_types",
        "target_column",
        "input_feature_names",
        "model_feature_names",
        "feature_set",
        "hyperparameter_mode",
        "model_name",
        "model_class",
        "model_params",
        "scaler_class",
        "scaler_params",
        "label_encoder_class",
        "label_classes",
        "transformer",
        "pre_split_feature_removal",
        "test_size",
        "random_state",
        "stratified",
        "sklearn_version",
        "numpy_version",
    )  # Define every field hashed by the current persisted classifier schema.
    if any(field not in metadata for field in context_fields):  # Require the complete compatibility identity.
        raise ValueError("Classifier metadata lacks required artifact-context fields")  # Reject incomplete provenance.
    return {
        field: metadata[field] for field in context_fields
    }  # Preserve exact persisted values used by the artifact hash.


def discover_stacking_model_artifacts(
    csv_path: str,
    config: dict,
    artifact_metadata_cache: Optional[dict] = None,
    *,
    extract_stacking_model_artifact_context: Callable[..., Any],
    get_stacking_output_dir: Callable[..., Any],
    load_exact_artifact_json: Callable[..., Any],
) -> List[Tuple[Path, dict, dict]]:
    """
    Discover identity-bearing classifier metadata for one stacking result reference.

    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param config: Runtime configuration dictionary.
    :param artifact_metadata_cache: Optional dataset-local metadata candidate cache.
    :return: Metadata path, full metadata, and artifact context tuples.
    """
    cache_key = str(
        Path(str(csv_path)).expanduser().resolve()
    )  # Identify one result family for shared metadata discovery.
    if (
        artifact_metadata_cache is not None and cache_key in artifact_metadata_cache
    ):  # Reuse candidates across cache and final storage.
        return artifact_metadata_cache[cache_key]  # Return previously parsed companion metadata.
    models_root = (
        Path(get_stacking_output_dir(csv_path, config)) / "Models"
    )  # Restrict discovery to the existing dataset-local model area.
    if not models_root.is_dir():  # Leave rows untouched when no model area exists.
        if artifact_metadata_cache is not None:  # Cache empty discovery for this maintenance pass.
            artifact_metadata_cache[cache_key] = []  # Avoid repeated directory access.
        return []  # Report no identity-bearing candidates.
    resolved_dataset_path = str(Path(str(csv_path)).expanduser().resolve())  # Resolve the exact result reference once.
    artifacts: List[Tuple[Path, dict, dict]] = []  # Accumulate readable contexts for this dataset reference.
    for metadata_path in sorted(
        models_root.glob("*/*_meta.json")
    ):  # Inspect only established model companion locations.
        try:  # Preserve unrelated or malformed metadata conservatively.
            metadata = load_exact_artifact_json(metadata_path)  # Parse without ambiguous duplicate keys.
            if not isinstance(metadata, dict):  # Require a structured companion document.
                continue  # Ignore unrelated JSON content.
            context = extract_stacking_model_artifact_context(metadata)  # Recover the exact hashed identity.
            if context.get("dataset_path") != resolved_dataset_path:  # Exclude artifacts for other dataset references.
                continue  # Keep discovery scoped to this result family.
            artifacts.append(
                (metadata_path, metadata, context)
            )  # Retain identity-bearing evidence without loading a model.
        except Exception:
            _exit_if_coordinator_memory_exhaustion()
            continue  # Leave unreadable artifacts untouched and unavailable for recovery.
    if artifact_metadata_cache is not None:  # Share parsed candidates with subsequent provenance and metric recovery.
        artifact_metadata_cache[cache_key] = artifacts  # Cache deterministic metadata evidence only.
    return artifacts  # Return deterministic metadata order.


def describe_stacking_model_context_mismatch(
    result_entry: dict,
    csv_path: str,
    metadata: dict,
    context: dict,
    *,
    LabelEncoder: Callable[..., Any],
    PCA: Callable[..., Any],
    StandardScaler: Callable[..., Any],
    normalize_artifact_identity_value: Callable[..., Any],
    normalize_metadata_for_json: Callable[..., Any],
    parse_historical_feature_names: Callable[..., Any],
    parse_persisted_experiment_run_value: Callable[..., Any],
    resolve_canonical_dataset_identity: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    resolve_persisted_data_augmentation_enabled: Callable[..., Any],
    resolve_result_metric_float: Callable[..., Any],
    stacking_model_context_matches_result: Callable[..., Any],
) -> Optional[str]:
    """
    Describe the first decisive incompatibility between one row and artifact context.

    :param result_entry: Canonical historical result row.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param metadata: Complete classifier companion metadata.
    :param context: Exact hashed artifact context.
    :return: Deterministic incompatibility reason, or None for an exact match.
    """
    return artifact_context.describe_stacking_model_context_mismatch(
        result_entry,
        csv_path,
        metadata,
        context,
        LabelEncoder=LabelEncoder,
        PCA=PCA,
        Path=Path,
        StandardScaler=StandardScaler,
        hashlib=hashlib,
        json=json,
        math=math,
        normalize_artifact_identity_value=normalize_artifact_identity_value,
        normalize_metadata_for_json=normalize_metadata_for_json,
        parse_historical_feature_names=parse_historical_feature_names,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        resolve_result_metric_float=resolve_result_metric_float,
        stacking_model_context_matches_result=stacking_model_context_matches_result,
    )


def stacking_model_context_matches_result(
    result_entry: dict,
    csv_path: str,
    metadata: dict,
    context: dict,
    *,
    LabelEncoder: Callable[..., Any],
    PCA: Callable[..., Any],
    StandardScaler: Callable[..., Any],
    normalize_artifact_identity_value: Callable[..., Any],
    normalize_metadata_for_json: Callable[..., Any],
    parse_historical_feature_names: Callable[..., Any],
    parse_persisted_experiment_run_value: Callable[..., Any],
    resolve_canonical_dataset_identity: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    resolve_persisted_data_augmentation_enabled: Callable[..., Any],
    resolve_result_metric_float: Callable[..., Any],
) -> bool:
    """
    Return whether classifier metadata proves compatibility with one historical row.

    :param result_entry: Canonical historical result row.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param metadata: Complete classifier companion metadata.
    :param context: Exact hashed artifact context.
    :return: True only for a complete row-to-model identity match.
    """
    return artifact_context.stacking_model_context_matches_result(
        result_entry,
        csv_path,
        metadata,
        context,
        LabelEncoder=LabelEncoder,
        PCA=PCA,
        Path=Path,
        StandardScaler=StandardScaler,
        hashlib=hashlib,
        json=json,
        math=math,
        normalize_artifact_identity_value=normalize_artifact_identity_value,
        normalize_metadata_for_json=normalize_metadata_for_json,
        parse_historical_feature_names=parse_historical_feature_names,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def backfill_exported_model_filenames(
    result_df: pd.DataFrame,
    csv_path: str,
    config: dict,
    artifact_metadata_cache: Optional[dict] = None,
    *,
    BackgroundColors: Any,
    format_historical_model_recovery_identity: Callable[..., Any],
    has_serialized_value: Callable[..., Any],
    resolve_historical_stacking_model_artifact: Callable[..., Any],
    verbose_output: Callable[..., Any],
) -> Tuple[pd.DataFrame, dict]:
    """
    Fill missing historical model basenames from exact companion metadata.

    :param result_df: Canonical cache or final-result DataFrame.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param config: Runtime configuration dictionary.
    :param artifact_metadata_cache: Optional shared dataset-local metadata candidate cache.
    :return: Updated DataFrame and provenance recovery outcome counts.
    """
    recovered_df = result_df.copy()  # Preserve caller-owned storage snapshot.
    outcomes = {
        "recovered": 0,
        "no_exact_artifact": 0,
        "incompatible": 0,
        "ambiguous": 0,
    }  # Count metadata-only maintenance outcomes.
    pending_rows = [
        (row_index, row.to_dict())
        for row_index, row in recovered_df.iterrows()
        if not has_serialized_value(row.get("exported_model_filename"))
    ]  # Select rows with unknown artifact provenance only.
    if not pending_rows:  # Avoid filesystem discovery for already populated storage.
        return recovered_df, outcomes  # Preserve idempotent content without artifact work.
    for row_index, row_entry in pending_rows:  # Attempt each unknown historical association independently.
        try:  # Keep one unavailable artifact from blocking unrelated rows.
            _, _, _, model_filename = resolve_historical_stacking_model_artifact(
                row_entry, csv_path, config, artifact_metadata_cache=artifact_metadata_cache
            )  # Prove unique full-context association and pair integrity.
        except FileNotFoundError as exc:
            outcomes["no_exact_artifact"] += 1  # Count rows lacking exact compatible metadata.
            verbose_output(
                f"{BackgroundColors.YELLOW}[MODEL PROVENANCE SKIPPED]"
                f" {format_historical_model_recovery_identity(row_entry)} | Reason: {exc}{Style.RESET_ALL}",
                config=config,
            )  # Emit combination-specific absence diagnostic.
            continue  # Preserve genuinely empty filename.
        except RuntimeError as exc:
            _exit_if_coordinator_memory_exhaustion()
            outcomes["ambiguous"] += 1  # Count identities with multiple exact candidates.
            print(
                f"{BackgroundColors.YELLOW}[MODEL PROVENANCE AMBIGUOUS]"
                f" {format_historical_model_recovery_identity(row_entry)} | Reason: {exc}{Style.RESET_ALL}"
            )  # Emit combination-specific ambiguity diagnostic.
            continue  # Refuse arbitrary candidate selection.
        except Exception as exc:
            _exit_if_coordinator_memory_exhaustion()
            outcomes["incompatible"] += 1  # Count malformed, missing, stale, or integrity-failed pairs.
            print(
                f"{BackgroundColors.YELLOW}[MODEL PROVENANCE REJECTED]"
                f" {format_historical_model_recovery_identity(row_entry)} | Reason: {exc}{Style.RESET_ALL}"
            )  # Emit combination-specific rejection reason.
            continue  # Leave unknown provenance empty.
        if (
            recovered_df["exported_model_filename"].dtype != "object"
        ):  # Prepare basename storage only after exact recovery.
            recovered_df["exported_model_filename"] = recovered_df["exported_model_filename"].astype(
                "object"
            )  # Preserve string values without coercion.
        recovered_df.at[row_index, "exported_model_filename"] = model_filename  # Update only provenance metadata.
        outcomes["recovered"] += 1  # Count one successfully changed historical row.
    return recovered_df, outcomes  # Return existing atomic-writer input and factual counts.


def reconstruct_historical_test_population(
    context: dict,
    loaded_bundle: dict,
    evaluation_df: pd.DataFrame,
    evaluation_source_files: List[str],
    evaluation_attack_types: Any,
    *,
    feature_columns_without_lstm_metadata: Callable[..., Any],
    is_lstm_metadata_column: Callable[..., Any],
    normalize_metadata_for_json: Callable[..., Any],
    train_test_split: Callable[..., Any],
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Reconstruct one exact historical test partition from the loaded evaluation population.

    :param context: Validated classifier artifact context.
    :param loaded_bundle: Strictly validated fitted classifier bundle.
    :param evaluation_df: Already-loaded production evaluation DataFrame.
    :param evaluation_source_files: Ordered source files used to build the loaded DataFrame.
    :param evaluation_attack_types: Loaded combined-files attack scope, or None for separate files.
    :return: Test row indices, encoded test labels, and training sample count.
    """
    sklearn_module = sys.modules.get("sklearn")  # Resolve active library version used by split code.
    if context.get("sklearn_version") != str(getattr(sklearn_module, "__version__", "unknown")) or context.get(
        "numpy_version"
    ) != str(
        np.__version__
    ):  # Require the same split implementation versions.
        raise ValueError(
            "Current sklearn or NumPy version differs from classifier provenance"
        )  # Refuse an unproven historical split.
    test_size_value = context.get("test_size")  # Read the persisted split fraction.
    if (
        context.get("pre_split_feature_removal") is not False
        or context.get("stratified") is not True
        or not isinstance(test_size_value, (int, float))
        or isinstance(test_size_value, bool)
        or float(test_size_value) != 0.2
    ):  # Require supported production split semantics.
        raise ValueError("Classifier provenance uses unsupported split semantics")  # Refuse approximate reconstruction.
    source_metadata = context.get("source_files")  # Read ordered original source provenance.
    if not isinstance(source_metadata, list) or not source_metadata:  # Require exact source population metadata.
        raise ValueError("Classifier provenance lacks ordered source files")  # Refuse missing data identity.
    source_files: List[str] = []  # Accumulate exact source paths in persisted order.
    for source_index, source_entry in enumerate(source_metadata):  # Validate every source before loading data.
        if (
            not isinstance(source_entry, dict) or source_entry.get("index") != source_index
        ):  # Require deterministic ordering.
            raise ValueError("Classifier source ordering is invalid")  # Reject reordered provenance.
        source_path = Path(str(source_entry.get("path", ""))).expanduser().resolve()  # Resolve persisted source.
        if not source_path.is_file():  # Require original bytes to remain available.
            raise FileNotFoundError(f"Classifier source file is unavailable: {source_path}")  # Refuse substituted data.
        source_stat = source_path.stat()  # Read current provenance properties.
        if int(source_entry.get("size", -1)) != int(source_stat.st_size) or int(
            source_entry.get("mtime_ns", -1)
        ) != int(
            source_stat.st_mtime_ns
        ):  # Require unchanged source identity.
            raise ValueError(f"Classifier source provenance changed: {source_path}")  # Refuse altered datasets.
        source_files.append(str(source_path))  # Preserve validated source order.
    active_source_files = [
        str(Path(str(source_file)).expanduser().resolve()) for source_file in evaluation_source_files
    ]  # Normalize the already-loaded source order.
    if (
        source_files != active_source_files
    ):  # Require the active in-memory population to use exact persisted sources and ordering.
        raise ValueError(
            "Loaded evaluation source ordering differs from classifier provenance"
        )  # Refuse another population without disk fallback.
    execution_mode = context.get("execution_mode")  # Read established population construction mode.
    if execution_mode == "combined_files":  # Validate the supplied combined-files population scope.
        if normalize_metadata_for_json(evaluation_attack_types) != context.get(
            "attack_types"
        ):  # Require identical loaded class scope.
            raise ValueError(
                "Loaded combined attack scope differs from classifier provenance"
            )  # Reject another combined population.
    elif (
        execution_mode != "separate_files" or len(source_files) != 1 or evaluation_attack_types is not None
    ):  # Require exact separate-file population semantics.
        raise ValueError(
            "Loaded evaluation population is incompatible with classifier execution mode"
        )  # Refuse uncertain population use.
    target_column = str(context.get("target_column", ""))  # Read target identity from proven artifact context.
    if (
        evaluation_df is None
        or evaluation_df.empty
        or target_column not in evaluation_df.columns
        or str(evaluation_df.columns[-1]) != target_column
    ):  # Require exact target placement and identity.
        raise ValueError(
            "Historical target schema differs from classifier provenance"
        )  # Reject changed preprocessing output.
    persisted_input_feature_names = [
        str(feature) for feature in context.get("input_feature_names", [])
    ]  # Read identity-bound historical feature metadata.
    input_feature_names = [
        str(feature) for feature in feature_columns_without_lstm_metadata(persisted_input_feature_names)
    ]  # Reproduce numeric scaling semantics by excluding only reserved nonnumeric sequence provenance.
    current_feature_names = [
        str(column)
        for column, dtype in evaluation_df.dtypes.items()
        if str(column) != target_column and not is_lstm_metadata_column(column) and pd.api.types.is_numeric_dtype(dtype)
    ]  # Rebuild numeric schema without copying active rows.
    if not input_feature_names or current_feature_names != input_feature_names:  # Require exact feature ordering.
        raise ValueError(
            "Historical input feature schema differs from classifier provenance"
        )  # Reject reordered or removed inputs.
    target_values = evaluation_df[target_column].to_numpy(
        copy=False
    )  # Recover original target values without fitting an encoder.
    label_encoder = loaded_bundle["label_encoder"]  # Reuse the persisted fitted label mapping.
    if normalize_metadata_for_json(np.unique(target_values)) != context.get(
        "label_classes"
    ):  # Require the complete original class universe.
        raise ValueError("Historical target classes differ from classifier provenance")  # Reject changed labels.
    sample_indices: np.ndarray = np.arange(
        target_values.shape[0], dtype=np.int64
    )  # Reproduce index-based production splitting.
    train_idx, test_idx = train_test_split(
        sample_indices,
        test_size=float(context["test_size"]),
        random_state=int(context["random_state"]),
        stratify=target_values,
    )  # Reproduce exact historical stratified split.
    y_test = np.asarray(
        label_encoder.transform(target_values[test_idx]), dtype=np.int64
    )  # Transform with persisted encoder only.
    return (
        np.asarray(test_idx, dtype=np.int64),
        y_test,
        len(train_idx),
    )  # Cache only lightweight split evidence, never a model-sized test matrix.


def synchronize_historical_recovery_to_final(
    csv_path: str,
    result_entry: dict,
    config: dict,
    *,
    build_cache_identity_from_row: Callable[..., Any],
    cache_file_lock: Callable[..., Any],
    get_cache_backup_path: Callable[..., Any],
    get_current_experiment_run: Callable[..., Any],
    get_stacking_results_file_path: Callable[..., Any],
    has_serialized_value: Callable[..., Any],
    normalize_final_results_dataframe: Callable[..., Any],
    per_class_f1_value_is_valid: Callable[..., Any],
    persist_final_results_dataframe_atomically: Callable[..., Any],
    read_validated_final_results_file: Callable[..., Any],
    resolve_result_metric_float: Callable[..., Any],
) -> None:
    """
    Copy recovered cache provenance and metrics into an existing matching final row.

    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param result_entry: Fully normalized recovered cache row.
    :param config: Run-specific runtime configuration dictionary.
    :return: None.
    """
    run_index = get_current_experiment_run(
        config
    )  # Resolve the exact logical run represented by the recovered cache row.
    final_path = str(
        get_stacking_results_file_path(csv_path, config=config, experiment_run=run_index, legacy=False)
    )  # Resolve the corresponding run-specific final file.
    backup_path = get_cache_backup_path(final_path)  # Resolve its synchronized backup.
    if not os.path.isfile(final_path) and not os.path.isfile(
        backup_path
    ):  # Leave absent final storage for normal later export.
        return  # Avoid creating a final-result file from cache maintenance alone.
    with cache_file_lock(
        final_path, exclusive=True
    ):  # Hold the final lock only for short read, merge, and atomic publication.
        primary_df = None  # Track validated primary content.
        backup_df = None  # Track validated backup content.
        if os.path.isfile(final_path):  # Read existing primary when present.
            try:  # Exclude invalid primary content from authoritative merging.
                primary_df = read_validated_final_results_file(
                    final_path, config=config, expected_experiment_run=run_index
                )  # Normalize the current primary.
            except Exception:  # Preserve existing recovery behavior through the backup.
                _exit_if_coordinator_memory_exhaustion()
                primary_df = None  # Mark primary unavailable.
        if os.path.isfile(backup_path):  # Read existing backup when present.
            try:  # Exclude invalid backup content from authoritative merging.
                backup_df = read_validated_final_results_file(
                    backup_path, config=config, expected_experiment_run=run_index
                )  # Normalize the current backup.
            except Exception:  # Preserve valid primary content when backup is unusable.
                _exit_if_coordinator_memory_exhaustion()
                backup_df = None  # Mark backup unavailable.
        frames = [
            frame for frame in (backup_df, primary_df) if frame is not None
        ]  # Preserve primary precedence over backup duplicates.
        if not frames:  # Leave unusable final storage untouched.
            return  # Avoid fabricating a replacement without validated rows.
        merged_df = normalize_final_results_dataframe(
            pd.concat(frames, ignore_index=True), config, run_index, final_path
        )  # Build authoritative final snapshot.
        target_identity = build_cache_identity_from_row(result_entry)  # Reuse production result identity.
        changed = False  # Track whether matching final content gains recovery data.
        for row_index, row in merged_df.iterrows():  # Locate exact matching final representation.
            if build_cache_identity_from_row(row) != target_identity:  # Ignore every unrelated experiment row.
                continue  # Advance without mutation.
            for column in (  # Copy only proven missing metrics and provenance.
                "accuracy",
                "weighted_precision",
                "weighted_recall",
                "weighted_f1_score",  # Add aggregates.
                "fpr",
                "fnr",
                "macro_f1_score",
                "per_class_f1_scores",
                "exported_model_filename",  # Add others.
            ):  # Visit each recoverable field.
                recovered_value = result_entry.get(column)  # Read cache-authoritative recovered value.
                if column == "per_class_f1_scores":  # Validate structured per-class final content.
                    current_valid = per_class_f1_value_is_valid(row.get(column))  # Preserve valid JSON.
                elif column == "exported_model_filename":  # Validate portable provenance content.
                    current_valid = has_serialized_value(row.get(column))  # Preserve existing basename.
                else:  # Validate numeric final content.
                    current_valid = resolve_result_metric_float(row, column) is not None  # Preserve finite values.
                if has_serialized_value(recovered_value) and not current_valid:  # Fill only absent final values.
                    if (  # Prepare text only for JSON and model basenames.
                        column in {"per_class_f1_scores", "exported_model_filename"}  # Select text fields.
                        and merged_df[column].dtype != "object"  # Exclude existing text columns.
                    ):  # Finish text conversion condition.
                        merged_df[column] = merged_df[column].astype("object")  # Preserve JSON and basename text.
                    merged_df.at[row_index, column] = recovered_value  # Reuse recovery without another model operation.
                    changed = True  # Mark final snapshot for publication.
            break  # Stop after the unique production identity.
        if changed:  # Publish only when an existing final row gained data.
            persist_final_results_dataframe_atomically(
                final_path, merged_df, primary_df, backup_df, config=config, expected_experiment_run=run_index
            )  # Keep primary and backup transactionally consistent.
