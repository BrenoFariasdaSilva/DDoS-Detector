"""Model artifact identity for Stacking."""

from __future__ import annotations

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from colorama import Style
from pathlib import Path
from typing import Any
from typing import List
from typing import Optional
from types import ModuleType
from utils.stacking.model_retention import completed_classifier_requires_retention
import hashlib
import json
import math
import numpy as np
import os
import re
import sys


def build_stacking_model_artifact_context(
    dataset_csv_path: str,
    source_files: List[str],
    execution_mode_str: str,
    attack_types_combined: Any,
    target_column: str,
    model_name: str,
    model: Any,
    feature_set: str,
    input_feature_names: List[Any],
    model_feature_names: List[Any],
    label_classes: List[Any],
    transformer: Any,
    hyperparameters_enabled: bool,
    experiment_run: int = 1,
    random_state: int = 42,
    *,
    LabelEncoder: Callable[..., Any],
    StandardScaler: Callable[..., Any],
    assert_predictive_feature_schema: Callable[..., Any],
    artifact_context: ModuleType,
    normalize_metadata_for_json: Callable[..., Any],
    validate_experiment_runs: Callable[..., Any],
) -> dict:
    """
    Build the deterministic compatibility identity for one original-trained classifier.

    :param dataset_csv_path: Dataset file or directory identity.
    :param source_files: Ordered original source files used to build the dataset.
    :param execution_mode_str: Separate-files or combined-files execution mode.
    :param attack_types_combined: Combined classification scope, or None.
    :param target_column: Positional target column name.
    :param model_name: Configured classifier name.
    :param model: Unfitted or fitted classifier exposing its effective parameters.
    :param feature_set: Feature-set and hyperparameter-mode identity.
    :param input_feature_names: Ordered numeric schema before fitted preprocessing.
    :param model_feature_names: Ordered schema presented to the classifier.
    :param label_classes: Ordered classes represented by the fitted label encoder.
    :param transformer: Optional fitted or equivalently configured PCA transformer.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active.
    :param experiment_run: One-based repeated experiment run index.
    :param random_state: Active split and estimator fallback seed.
    :return: JSON-compatible artifact compatibility context.
    """
    return artifact_context.build_stacking_model_artifact_context(
        dataset_csv_path,
        source_files,
        execution_mode_str,
        attack_types_combined,
        target_column,
        model_name,
        model,
        feature_set,
        input_feature_names,
        model_feature_names,
        label_classes,
        transformer,
        hyperparameters_enabled,
        experiment_run,
        random_state,
        LabelEncoder=LabelEncoder,
        Path=Path,
        StandardScaler=StandardScaler,
        assert_predictive_feature_schema=assert_predictive_feature_schema,
        normalize_metadata_for_json=normalize_metadata_for_json,
        np=np,
        sys=sys,
        validate_experiment_runs=validate_experiment_runs,
    )


def resolve_stacking_model_artifact_paths(
    dataset_name: str,
    dataset_csv_path: str,
    model_name: str,
    feature_set: str,
    artifact_context: dict,
    config: dict,
    *,
    get_stacking_output_dir: Callable[..., Any],
    validate_output_path: Callable[..., Any],
) -> dict:
    """
    Resolve deterministic dataset-local paths for one classifier artifact.

    :param dataset_name: Existing dataset folder identity used by model exports.
    :param dataset_csv_path: Dataset file or directory identity.
    :param model_name: Configured classifier name.
    :param feature_set: Feature-set and hyperparameter-mode identity.
    :param artifact_context: Deterministic compatibility context.
    :param config: Runtime configuration dictionary.
    :return: Model, metadata, directory, and identity paths.
    """
    stacking_output_dir = get_stacking_output_dir(dataset_csv_path, config)
    models_directory = (
        Path(stacking_output_dir) / "Models" / re.sub(r'[\\/*?:"<>|]', "_", str(dataset_name))
    ).resolve()
    artifact_identity = hashlib.sha256(
        json.dumps(artifact_context, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    safe_model_name = re.sub(r'[\\/*?:"<>|]', "_", str(model_name))
    safe_feature_set = re.sub(r'[\\/*?:"<>|]', "_", str(feature_set))
    artifact_base = f"{safe_model_name}__{safe_feature_set}__{artifact_identity[:16]}"
    model_path = (models_directory / f"{artifact_base}_model.joblib").resolve()
    metadata_path = (models_directory / f"{artifact_base}_meta.json").resolve()
    lock_path = (models_directory / ".artifacts.lock").resolve()
    validate_output_path(stacking_output_dir, str(models_directory))
    validate_output_path(stacking_output_dir, str(model_path))
    validate_output_path(stacking_output_dir, str(metadata_path))
    validate_output_path(stacking_output_dir, str(lock_path))
    return {
        "stacking_output_dir": str(Path(stacking_output_dir).resolve()),
        "models_directory": str(models_directory),
        "artifact_identity": artifact_identity,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "lock_path": str(lock_path),
    }


def stacking_model_artifact_pair_is_valid(
    artifact_paths: dict, artifact_context: dict, *, calculate_file_sha256: Callable[..., Any]
) -> bool:
    """
    Verify that one classifier model and metadata pair is complete and synchronized.

    :param artifact_paths: Resolved classifier artifact paths.
    :param artifact_context: Expected deterministic compatibility context.
    :return: True when the existing pair can be retained without rewriting.
    """
    metadata_path = str(artifact_paths["metadata_path"])  # Resolve the expected metadata file
    model_path = str(artifact_paths["model_path"])  # Resolve the expected model file
    if not os.path.isfile(metadata_path) or not os.path.isfile(model_path):
        return False  # Require both synchronized files
    try:
        with open(metadata_path, "r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)  # Parse existing provenance before retaining the artifact
        if not isinstance(metadata, dict):
            return False  # Reject malformed metadata roots
        if any(metadata.get(field_name) != expected_value for field_name, expected_value in artifact_context.items()):
            return False  # Reject any compatibility difference
        if metadata.get("artifact_identity") != artifact_paths["artifact_identity"]:
            return False  # Require the complete current identity
        if metadata.get("model_artifact") != os.path.basename(model_path):
            return False  # Require metadata to reference this exact model
        if int(metadata.get("model_size_bytes", -1)) != int(os.path.getsize(model_path)):
            return False  # Reject truncated or replaced model content
        return metadata.get("model_sha256") == calculate_file_sha256(model_path)  # Require byte-level synchronization
    except Exception:
        _exit_if_coordinator_memory_exhaustion()
        return False  # Treat unreadable pairs as incomplete so they can be safely replaced


def cleanup_superseded_stacking_model_artifacts(
    artifact_paths: dict, artifact_context: dict, config: Optional[dict] = None, *, BackgroundColors: Any
) -> None:
    """
    Remove temporary classifier files for the exact current artifact identity.

    :param artifact_paths: Resolved current classifier artifact paths.
    :param artifact_context: Current deterministic compatibility context.
    :param config: Runtime configuration dictionary.
    :return: None.
    """
    models_directory = Path(
        str(artifact_paths["models_directory"])
    )  # Restrict cleanup to current dataset model directory.
    current_metadata_path = Path(str(artifact_paths["metadata_path"]))  # Resolve current full-identity metadata path.
    for current_path in (
        Path(str(artifact_paths["model_path"])),
        current_metadata_path,
    ):  # Remove only temporary files for exact current identity.
        for temporary_candidate in models_directory.glob(f".{current_path.name}.*.tmp"):
            try:
                temporary_candidate.unlink()  # Remove incomplete atomic-write file after exclusive lock acquisition.
            except Exception as exc:
                print(
                    f"{BackgroundColors.YELLOW}[WARNING] Failed to remove incomplete stacking artifact"
                    f" {temporary_candidate}: {exc}{Style.RESET_ALL}"
                )  # Keep temporary cleanup non-fatal.


def should_export_completed_classifier(
    config: dict,
    result_entry: dict,
    confusion_matrix_prefix: Optional[str],
    *,
    requires_model_artifact: bool = False,
    format_historical_model_recovery_identity: Callable[..., Any],
    normalize_artifact_identity_value: Callable[..., Any],
    resolve_result_metric_float: Callable[..., Any],
) -> bool:
    """Call only after the existing primary/backup cache persistence succeeds.

    On missing scientific evidence, retain the model for recovery. Never remove
    an existing shared artifact here: another run may have loaded it already.
    """
    if completed_classifier_requires_retention(
        config, result_entry.get("experiment_mode", ""), requires_model_artifact=requires_model_artifact
    ):
        return True
    if not confusion_matrix_prefix:
        print("[MODEL RETENTION] Retaining fitted model: per-run confusion-matrix persistence was not confirmed.")
        return True
    # All new metrics must be present before treating the model as disposable.
    for metric in (
        "accuracy",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1_score",
        "macro_f1_score",
        "fpr",
        "fnr",
    ):
        value = resolve_result_metric_float(result_entry, metric)
        if value is None or not math.isfinite(value) or not 0 <= value <= 1:
            print(f"[MODEL RETENTION] Retaining fitted model: missing or invalid {metric}.")
            return True
    try:
        per_class = normalize_artifact_identity_value(result_entry.get("per_class_f1_scores"))
        if not isinstance(per_class, list) or not per_class:
            raise ValueError("empty per-class F1")
        labels = set()
        for item in per_class:
            label = json.dumps(item["class_label"], sort_keys=True, allow_nan=False)
            score = float(item["f1_score"])
            if label in labels or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("invalid or duplicate per-class F1")
            labels.add(label)
    except (TypeError, ValueError, KeyError, OverflowError):
        print("[MODEL RETENTION] Retaining fitted model: per-class F1 evidence is missing or invalid.")
        return True
    print(
        "[MODEL RETENTION] No persistent classifier export needed:"
        f" {format_historical_model_recovery_identity(result_entry)}."
    )
    return False
