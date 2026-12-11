"""Confusion matrix publication for Stacking."""

from __future__ import annotations

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from pathlib import Path
from typing import Any
from typing import List
import hashlib
import json
import math
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns


def build_best_artifact_directory_name(
    result_entry: dict,
    *,
    parse_persisted_experiment_run_value: Callable[..., Any],
    resolve_result_metric_float: Callable[..., Any],
    sanitize_best_artifact_component: Callable[..., Any],
) -> str:
    """
    Build a deterministic directory name from one new-best result.

    :param result_entry: Persisted result row containing experiment identity.
    :return: Deterministic artifact directory name.
    """
    f1_value = resolve_result_metric_float(
        result_entry, "weighted_f1_score"
    )  # Resolve authoritative finite weighted F1 with legacy read fallback.
    if f1_value is None:  # Reject rows that cannot participate in existing best-result semantics.
        raise ValueError(
            "New-best artifact result has no finite weighted F1 score"
        )  # Prevent ambiguous artifact naming.
    execution_mode = result_entry.get(
        "execution_mode"
    )  # Read structured execution mode from authoritative persisted row.
    if execution_mode not in {
        "combined_files",
        "separate_files",
    }:  # Reject unsupported modes instead of mislabeling scientific evidence.
        raise ValueError(
            f"Unsupported best-result execution mode: {execution_mode}"
        )  # Surface missing or ambiguous evaluation semantics.
    evaluation_mode = (
        "Multiclass" if execution_mode == "combined_files" else "Binary"
    )  # Map established combined and separate modes to scientific labels.
    hyperparameter_mode = (
        "OptimizedHyperparameters"
        if result_entry.get("hyperparameter_mode") == "Optimized Hyperparameters"
        else "DefaultHyperparameters"
    )  # Map persisted mode to required deterministic token.
    augmentation_mode = (
        "DataAugment" if bool(result_entry.get("data_augmentation_enabled", False)) else "NoDataAugment"
    )  # Derive augmentation state from normalized persisted metadata.
    run_number = parse_persisted_experiment_run_value(
        result_entry.get("experiment_run", 1), "artifact experiment_run"
    )  # Resolve run identity to prevent rounded-F1 directory collisions across runs.
    components = [
        f"{f1_value:.6f}".replace(".", ","),
        evaluation_mode,
        result_entry.get("model_name"),
        result_entry.get("feature_set"),
        hyperparameter_mode,
        augmentation_mode,
        f"Run{run_number}",
    ]  # Preserve required runtime identity in stable order.
    return "-".join(
        sanitize_best_artifact_component(component) for component in components
    )  # Join sanitized components without altering safe characters.


def build_confusion_matrix_artifact_prefix(
    result_entry: dict,
    *,
    normalize_artifact_identity_value: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    resolve_persisted_data_augmentation_enabled: Callable[..., Any],
    sanitize_confusion_matrix_artifact_token: Callable[..., Any],
) -> str:
    """
    Build one readable collision-resistant experiment filename prefix.

    :param result_entry: Persisted result row containing authoritative experiment identity.
    :return: Deterministic filename prefix for the experiment's confusion matrices.
    """
    model_token = sanitize_confusion_matrix_artifact_token(
        result_entry.get("model_name")
    )  # Preserve configured model identity.
    feature_token = sanitize_confusion_matrix_artifact_token(
        result_entry.get("feature_set")
    )  # Preserve feature-set identity.
    hyperparameter_token = sanitize_confusion_matrix_artifact_token(
        result_entry.get("hyperparameter_mode")
    )  # Preserve default or optimized mode.
    augmentation_enabled = resolve_persisted_data_augmentation_enabled(
        result_entry.get("experiment_mode"),
        result_entry.get("augmentation_ratio"),
        result_entry.get("data_augmentation_enabled"),
    )  # Resolve authoritative augmentation state.
    augmentation_token = (
        "Data_Augmentation" if augmentation_enabled else "No_Data_Augmentation"
    )  # Build the readable augmentation mode token.
    components = [
        model_token,
        feature_token,
        hyperparameter_token,
        augmentation_token,
    ]  # Start with the required human-readable experiment settings.
    if augmentation_enabled:  # Distinguish multiple supported augmentation ratios in one run.
        ratio = resolve_persisted_augmentation_ratio(
            result_entry.get("experiment_mode"), result_entry.get("augmentation_ratio")
        )  # Resolve the canonical persisted ratio.
        if ratio is None or not math.isfinite(float(ratio)):  # Refuse ambiguous augmented experiment naming.
            raise ValueError(
                "Augmented confusion-matrix artifact lacks a finite ratio"
            )  # Prevent cross-ratio overwrites.
        ratio_token = sanitize_confusion_matrix_artifact_token(
            repr(float(ratio)).replace(".", "_")
        )  # Serialize the shortest exact round-trip ratio without locale dependence.
        components.append(f"Ratio_{ratio_token}")  # Append only the required augmented-ratio dimension.
    identity_fields = (
        "dataset",
        "execution_mode",
        "attack_types_combined",
        "feature_set",
        "classifier_type",
        "model_name",
        "model",
        "hyperparameter_mode",
        "experiment_id",
        "experiment_run",
        "experiment_mode",
        "augmentation_ratio",
        "data_source",
        "n_features",
        "n_samples_train",
        "n_samples_test",
        "hyperparameters",
        "features_list",
    )  # Bind remaining dimensions that can distinguish experiments sharing readable settings.
    identity_payload = {
        field: normalize_artifact_identity_value(result_entry.get(field)) for field in identity_fields
    }  # Normalize structured CSV and runtime values consistently.
    identity_digest = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()[
        :16
    ]  # Add compact deterministic collision protection.
    components.append(
        f"Identity_{identity_digest}"
    )  # Prevent distinct datasets, modes, scopes, parameters, or experiment IDs from overwriting one another.
    return "-".join(components)  # Return the smallest readable prefix with complete collision identity.


def write_confusion_matrix_artifact_files(
    destination: Path,
    filename_prefix: str,
    raw_matrix: np.ndarray,
    normalized_matrix: np.ndarray,
    class_names: List[str],
    normalized_float_format: str = '%.17g',
) -> List[Path]:
    """
    Write four machine-readable and visual confusion-matrix files.

    :param destination: Existing staging directory receiving the complete file set.
    :param filename_prefix: Optional filename prefix including its trailing delimiter.
    :param raw_matrix: Exact integer count matrix in validated class order.
    :param normalized_matrix: True-class row-normalized matrix in the same order.
    :param class_names: Readable class labels in validated order.
    :param normalized_float_format: CSV floating-point serialization format.
    :return: Paths of the four completely written staged files.
    """
    raw_csv = destination / f"{filename_prefix}confusion_matrix_raw.csv"  # Resolve raw count CSV path.
    raw_png = destination / f"{filename_prefix}confusion_matrix_raw.png"  # Resolve raw count PNG path.
    normalized_csv = (
        destination / f"{filename_prefix}confusion_matrix_normalized_true.csv"
    )  # Resolve normalized CSV path.
    normalized_png = (
        destination / f"{filename_prefix}confusion_matrix_normalized_true.png"
    )  # Resolve normalized PNG path.
    raw_frame = pd.DataFrame(
        raw_matrix, index=class_names, columns=class_names
    )  # Label raw true and predicted axes in validated order.
    normalized_frame = pd.DataFrame(
        normalized_matrix, index=class_names, columns=class_names
    )  # Label normalized true and predicted axes identically.
    raw_frame.to_csv(raw_csv, index_label="true_label")  # Persist exact integer counts as the scientific source.
    normalized_frame.to_csv(
        normalized_csv, index_label="true_label", float_format=normalized_float_format
    )  # Preserve caller-selected scientific serialization precision.
    plot_specs = (
        (raw_matrix, "Raw confusion matrix", raw_png, "d"),
        (normalized_matrix, "True-class row-normalized confusion matrix", normalized_png, ".3f"),
    )  # Define consistent raw and normalized visualizations.
    for (
        matrix,
        title,
        output_path,
        value_format,
    ) in plot_specs:  # Render both required PNG files from the unchanged matrices.
        figure, axis = plt.subplots(
            figsize=(max(8, len(class_names) * 0.8), max(6, len(class_names) * 0.65))
        )  # Scale the figure with class count.
        try:  # Guarantee figure closure after successful or failed rendering.
            sns.heatmap(
                matrix,
                annot=True,
                fmt=value_format,
                cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names,
                ax=axis,
            )  # Render matrix values in validated order.
            axis.set_xlabel("Predicted class")  # Label the column axis.
            axis.set_ylabel("True class")  # Label the row axis.
            axis.set_title(title)  # State raw or true-class normalization semantics.
            figure.tight_layout()  # Keep long class labels inside the canvas.
            figure.savefig(output_path, dpi=300, bbox_inches="tight")  # Write the complete staged PNG.
        finally:  # Release matplotlib state for high-volume experiment runs.
            plt.close(figure)  # Close the exact figure created for this file.
    for output_path in (
        raw_csv,
        raw_png,
        normalized_csv,
        normalized_png,
    ):  # Synchronize all staged bytes before publication.
        with open(output_path, "rb") as output_file:  # Open one completed artifact without modifying it.
            os.fsync(output_file.fileno())  # Flush file contents to the same filesystem used for atomic replacement.
    return [raw_csv, raw_png, normalized_csv, normalized_png]  # Return the complete staged bundle in publication order.


def confusion_matrix_artifact_set_is_current(
    run_directory: Path,
    filename_prefix: str,
    raw_matrix: np.ndarray,
    normalized_matrix: np.ndarray,
    class_names: List[str],
) -> bool:
    """
    Return whether one complete published artifact set matches exact matrix evidence.

    :param run_directory: Authoritative Run-{Index}-Confusion-Matrix directory.
    :param filename_prefix: Deterministic experiment prefix without its trailing delimiter.
    :param raw_matrix: Expected exact count matrix.
    :param normalized_matrix: Expected true-class normalized matrix.
    :param class_names: Expected readable axis labels.
    :return: True only for four complete matching artifacts.
    """
    prefix = f"{filename_prefix}-"  # Build the shared final filename prefix.
    raw_csv = run_directory / f"{prefix}confusion_matrix_raw.csv"  # Resolve expected raw CSV.
    raw_png = run_directory / f"{prefix}confusion_matrix_raw.png"  # Resolve expected raw PNG.
    normalized_csv = run_directory / f"{prefix}confusion_matrix_normalized_true.csv"  # Resolve expected normalized CSV.
    normalized_png = run_directory / f"{prefix}confusion_matrix_normalized_true.png"  # Resolve expected normalized PNG.
    if not all(
        path.is_file() and path.stat().st_size > 0 for path in (raw_csv, raw_png, normalized_csv, normalized_png)
    ):  # Require the complete nonempty four-file set.
        return False  # Treat incomplete publication as eligible for safe regeneration.
    try:  # Reject malformed or foreign files at this deterministic identity.
        raw_frame = pd.read_csv(raw_csv, index_col="true_label")  # Read exact persisted raw counts.
        normalized_frame = pd.read_csv(
            normalized_csv, index_col="true_label", float_precision="round_trip"
        )  # Read normalized values without parser precision loss.
        raw_frame.index = raw_frame.index.map(str)  # Normalize CSV label text.
        raw_frame.columns = raw_frame.columns.map(str)  # Normalize predicted-label text.
        normalized_frame.index = normalized_frame.index.map(str)  # Normalize normalized-row label text.
        normalized_frame.columns = normalized_frame.columns.map(str)  # Normalize normalized-column label text.
        labels_match = (
            raw_frame.index.tolist() == class_names
            and raw_frame.columns.tolist() == class_names
            and normalized_frame.index.tolist() == class_names
            and normalized_frame.columns.tolist() == class_names
        )  # Require identical validated axis ordering.
        matrices_match = np.array_equal(raw_frame.to_numpy(dtype=float), raw_matrix.astype(float)) and np.array_equal(
            normalized_frame.to_numpy(dtype=float), normalized_matrix
        )  # Require exact count and round-trip normalized values.
        plt.imread(raw_png)  # Parse the raw image to reject truncated files without creating a figure.
        plt.imread(normalized_png)  # Parse the normalized image under the same rule.
        return labels_match and matrices_match  # Reuse only a scientifically identical complete set.
    except Exception:  # Treat unreadable, malformed, or mismatched artifacts as incomplete.
        _exit_if_coordinator_memory_exhaustion()
        return False  # Permit replacement only while exact evidence is in memory.
