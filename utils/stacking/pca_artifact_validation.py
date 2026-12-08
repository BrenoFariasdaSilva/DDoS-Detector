"""Pca artifact validation for Stacking."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from sklearn.decomposition import PCA as SklearnPCA
from typing import Any
from typing import List
from typing import Optional
from utils.stacking.disk_forest import is_disk_forest
from utils.stacking.disk_forest import write_disk_forest_bundle
import fcntl
import hashlib
import json
import numpy as np
import os
import re
import sys
import tempfile


def build_stacking_pca_cache_context(
    file_path: str,
    source_files: List[str],
    feature_names: List[Any],
    X_train_scaled: Any,
    X_test_scaled: Any,
    scaler: Any,
    n_components: int,
    evaluation_identity: dict,
    config: Optional[dict] = None,
    *,
    PCA: type[SklearnPCA],
    hpo_compatible_pca: Callable[..., Any],
    normalize_metadata_for_json: Callable[..., Any],
) -> dict:
    """
    Build deterministic provenance for one fitted stacking PCA transformer.

    :param file_path: Dataset file or directory identity used by stacking.
    :param source_files: Ordered source file paths used to build the evaluated dataset.
    :param feature_names: Ordered numeric input feature names before PCA.
    :param X_train_scaled: Scaled training matrix used to fit PCA.
    :param X_test_scaled: Scaled testing matrix transformed by PCA.
    :param scaler: Fitted scaler that produced the scaled matrices.
    :param n_components: Effective PCA component count.
    :param evaluation_identity: Split and experiment identity metadata.
    :return: JSON-compatible provenance dictionary used for cache identity and validation.
    """

    if not source_files:  # Require exact source-file provenance before cache reuse can be enabled.
        raise ValueError(
            "PCA cache provenance requires an ordered non-empty source file list"
        )  # Reject incomplete dataset provenance.
    normalized_features = [
        str(feature) for feature in feature_names
    ]  # Normalize ordered feature names for deterministic comparison.
    if len(normalized_features) != int(
        X_train_scaled.shape[1]
    ):  # Require feature metadata to describe every PCA input column.
        raise ValueError(
            f"PCA cache feature metadata has {len(normalized_features)} names for {X_train_scaled.shape[1]} columns"
        )  # Reject ambiguous feature order.

    source_metadata = []  # Accumulate ordered source-file filesystem metadata.
    for source_index, source_file in enumerate(
        source_files
    ):  # Preserve source order because combined row order affects the split and fitted PCA state.
        source_path = (
            Path(str(source_file)).expanduser().resolve()
        )  # Resolve one source path without changing its identity.
        if not source_path.is_file():  # Require every provenance source to exist as a regular file.
            raise FileNotFoundError(
                f"PCA cache source file is unavailable: {source_path}"
            )  # Reject incomplete source provenance.
        source_stat = source_path.stat()  # Read stable filesystem metadata for compatibility validation.
        source_metadata.append(
            {
                "index": source_index,
                "path": str(source_path),
                "size": int(source_stat.st_size),
                "mtime_ns": int(source_stat.st_mtime_ns),
            }
        )  # Store ordered path, size, and nanosecond modification time.

    scaler_state = {  # Capture fitted scaling state without serializing a duplicate scaler artifact.
        "mean_": getattr(scaler, "mean_", None),  # Store the fitted per-feature means.
        "scale_": getattr(scaler, "scale_", None),  # Store the fitted per-feature scaling factors.
        "var_": getattr(scaler, "var_", None),  # Store the fitted per-feature variances.
        "n_samples_seen_": getattr(scaler, "n_samples_seen_", None),  # Store the scaler fitting sample count.
    }  # Complete the fitted scaler-state payload.
    normalized_scaler_state = normalize_metadata_for_json(
        scaler_state
    )  # Normalize fitted scaler arrays for deterministic hashing.
    scaler_state_digest = hashlib.sha256(
        json.dumps(normalized_scaler_state, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()  # Fingerprint the fitted scaler state used before PCA.
    expected_pca = hpo_compatible_pca(
        int(n_components), config
    )  # Build the exact unfitted PCA configuration expected by this flow.
    sklearn_module = sys.modules.get("sklearn")  # Resolve the already imported scikit-learn package metadata.
    dataset_path = str(
        Path(str(file_path)).expanduser().resolve()
    )  # Resolve the evaluated dataset identity to an absolute path.

    cache_context = {  # Assemble the complete compatibility identity without creation-time fields.
        "artifact_type": (
            "stacking_fitted_pca_transformer"
        ),  # Identify the artifact as a stacking-fitted PCA transformer.
        "schema_version": 1,  # Identify the supported metadata schema.
        "dataset_path": dataset_path,  # Store the resolved stacking dataset identity.
        "source_files": source_metadata,  # Store ordered source-file provenance.
        "feature_names": normalized_features,  # Store exact pre-PCA feature order.
        "feature_count": int(X_train_scaled.shape[1]),  # Store pre-PCA input dimensionality.
        "n_components": int(n_components),  # Store effective PCA output dimensionality.
        "train_sample_count": int(X_train_scaled.shape[0]),  # Store the PCA fitting sample count.
        "test_sample_count": int(X_test_scaled.shape[0]),  # Store the transformed test sample count.
        "train_dtype": str(np.asarray(X_train_scaled).dtype),  # Store training matrix numeric representation.
        "test_dtype": str(np.asarray(X_test_scaled).dtype),  # Store testing matrix numeric representation.
        "scaling_method": (
            f"{scaler.__class__.__module__}.{scaler.__class__.__name__}"
        ),  # Store the fitted scaler class identity.
        "scaler_params": normalize_metadata_for_json(
            scaler.get_params(deep=False) if hasattr(scaler, "get_params") else {}
        ),  # Store scaler constructor semantics.
        "scaler_state_digest": scaler_state_digest,  # Store the fitted scaler-state fingerprint.
        "split_identity": normalize_metadata_for_json(evaluation_identity),  # Store split and data-variant semantics.
        "random_state": int(evaluation_identity.get("random_state", 42)),  # Store the split random seed explicitly.
        "pca_class": f"{PCA.__module__}.{PCA.__name__}",  # Store the expected transformer class identity.
        "pca_params": normalize_metadata_for_json(
            expected_pca.get_params(deep=False)
        ),  # Store exact PCA constructor semantics.
        "sklearn_version": str(
            getattr(sklearn_module, "__version__", "unknown")
        ),  # Store the scikit-learn compatibility version.
        "numpy_version": str(np.__version__),  # Store the NumPy compatibility version.
    }  # Complete the deterministic PCA cache context.

    return cache_context  # Return the complete deterministic compatibility context.


def resolve_stacking_pca_artifact_paths(
    file_path: str,
    cache_context: dict,
    config: dict,
    *,
    build_filename_safe_dataset_identity: Callable[..., Any],
    get_stacking_output_dir: Callable[..., Any],
    resolve_canonical_dataset_identity: Callable[..., Any],
    resolve_dataset_root_path: Callable[..., Any],
    validate_output_path: Callable[..., Any],
) -> dict:
    """
    Resolve dataset-local fitted PCA artifact paths using the stacking model convention.

    :param file_path: Dataset file or directory identity used by stacking.
    :param cache_context: Deterministic PCA compatibility context.
    :param config: Runtime configuration dictionary.
    :return: Dictionary containing stacking, model, metadata, transformer, and legacy paths.
    """

    dataset_root = resolve_dataset_root_path(
        str(file_path)
    )  # Resolve the dataset-local root that owns the Stacking directory.
    dataset_identity = resolve_canonical_dataset_identity(
        str(dataset_root), True
    )  # Build the same canonical directory identity used by stacking artifacts.
    dataset_slug = build_filename_safe_dataset_identity(
        dataset_identity
    )  # Generate the existing dataset slug convention.
    stacking_directory = Path(
        get_stacking_output_dir(str(file_path), config)
    ).resolve()  # Resolve the dataset-local Stacking directory.
    models_directory = (
        stacking_directory / "Models" / dataset_slug
    ).resolve()  # Resolve the dataset-specific fitted model directory.
    cache_identity = hashlib.sha256(
        json.dumps(cache_context, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()  # Derive a stable identity that separates data variants and split contexts.
    artifact_slug = (  # Build a short stable PCA feature slug for coexistence across compatible variants.
        f"{int(cache_context['n_components'])}_components_{cache_identity[:12]}"
    )
    artifact_base = (  # Match the existing model, feature-set, and feature-slug delimiter convention.
        f"PCA Transformer__PCA Components__{artifact_slug}__"
    )
    metadata_path = (
        models_directory / f"{artifact_base}_meta.json"
    ).resolve()  # Build the companion provenance metadata path.
    transformer_path = (
        models_directory / f"{artifact_base}_transformer.joblib"
    ).resolve()  # Build the fitted PCA transformer joblib path.
    legacy_path = (
        dataset_root / "Cache" / f"PCA_{int(cache_context['n_components'])}_components.pkl"
    ).resolve()  # Resolve the rejected legacy bare pickle path for explicit diagnostics.
    shared_legacy_path = (
        dataset_root.parent / "Cache" / f"PCA_{int(cache_context['n_components'])}_components.pkl"
    ).resolve()  # Resolve the historical parent-shared bare pickle path for rejection diagnostics.
    legacy_paths = [str(legacy_path)]  # Start with the corrected dataset-local legacy location.
    if (
        shared_legacy_path != legacy_path
    ):  # Avoid duplicate diagnostics when both legacy path forms resolve identically.
        legacy_paths.append(
            str(shared_legacy_path)
        )  # Include the historical shared-parent location without treating it as reusable.
    validate_output_path(
        str(stacking_directory), str(models_directory)
    )  # Verify the model directory remains inside the dataset-local Stacking root.
    validate_output_path(
        str(stacking_directory), str(metadata_path)
    )  # Verify the metadata path remains inside the dataset-local Stacking root.
    validate_output_path(
        str(stacking_directory), str(transformer_path)
    )  # Verify the transformer path remains inside the dataset-local Stacking root.

    artifact_paths = {  # Assemble resolved dataset-local artifact paths and identities.
        "stacking_directory": str(stacking_directory),  # Store the dataset-specific Stacking directory.
        "models_directory": str(models_directory),  # Store the dataset-slug model directory.
        "dataset_slug": dataset_slug,  # Store the existing filename-safe dataset identity.
        "cache_identity": cache_identity,  # Store the complete deterministic cache fingerprint.
        "metadata_path": str(metadata_path),  # Store the companion metadata path.
        "transformer_path": str(transformer_path),  # Store the fitted transformer joblib path.
        "legacy_path": str(legacy_path),  # Store the rejected bare pickle path for diagnostics.
        "legacy_paths": legacy_paths,  # Store every known bare pickle location for explicit rejection diagnostics.
    }  # Complete the artifact-path payload.

    return artifact_paths  # Return all resolved artifact paths and identity fields.


def write_stacking_pca_artifact_atomically(
    value: Any, destination_path: str, artifact_format: str, *, dump: Callable[..., Any]
) -> None:
    """
    Write one PCA cache artifact through a same-directory atomic replacement.

    :param value: Python object or metadata dictionary to persist.
    :param destination_path: Final artifact path.
    :param artifact_format: Serialization format, either joblib or json.
    :return: None.
    """

    destination = Path(destination_path)  # Normalize the final artifact path.
    destination.parent.mkdir(parents=True, exist_ok=True)  # Create the dataset-specific model directory before writing.
    temporary_fd, temporary_path = tempfile.mkstemp(
        dir=str(destination.parent), prefix=f".{destination.name}.", suffix=".tmp"
    )  # Allocate the temporary file beside the final artifact.
    os.close(temporary_fd)  # Close the raw descriptor before opening it through the selected serializer.
    try:  # Ensure temporary files are removed after success or failure.
        if artifact_format == "joblib":  # Serialize fitted estimators with the existing joblib dependency.
            if isinstance(value, dict) and is_disk_forest(value.get("model")):
                write_disk_forest_bundle(value, temporary_path)
                with open(temporary_path, "rb+") as file_obj:
                    os.fsync(file_obj.fileno())
            else:
                with open(temporary_path, "wb") as file_obj:  # Open the temporary artifact for binary serialization.
                    dump(value, file_obj, compress=3)  # Serialize the fitted artifact with lossless Joblib compression.
                    file_obj.flush()  # Flush Python buffers before publishing the artifact.
                    os.fsync(file_obj.fileno())  # Flush artifact bytes to the filesystem before replacement.
        elif artifact_format == "json":  # Serialize provenance metadata as readable JSON.
            with open(
                temporary_path, "w", encoding="utf-8"
            ) as file_obj:  # Open the temporary metadata file with explicit encoding.
                json.dump(
                    value, file_obj, indent=2, sort_keys=True, allow_nan=False
                )  # Serialize deterministic standards-compliant metadata.
                file_obj.flush()  # Flush Python buffers before publishing the metadata.
                os.fsync(file_obj.fileno())  # Flush metadata bytes to the filesystem before replacement.
        else:  # Reject unknown serialization formats.
            raise ValueError(
                f"Unsupported PCA artifact format: {artifact_format}"
            )  # Prevent ambiguous artifact writes.
        os.replace(temporary_path, destination)  # Atomically publish the completed artifact in the same directory.
    finally:  # Remove only an unpublished temporary file.
        if os.path.exists(temporary_path):  # Verify whether a temporary artifact remains after replacement or failure.
            os.unlink(temporary_path)  # Remove the incomplete temporary artifact.


def acquire_stacking_artifact_lock(lock_path: str, exclusive: bool) -> Any:
    """
    Acquire a process-safe lock for one dataset's stacking model artifacts.

    :param lock_path: Dataset-local lock file path.
    :param exclusive: Whether the caller will write or delete artifacts.
    :return: Open lock file that releases the lock when closed.
    """

    lock_file = None  # Track the file so acquisition failures do not leak a descriptor
    try:
        Path(lock_path).parent.mkdir(parents=True, exist_ok=True)  # Ensure the existing model directory is available
        lock_file = open(lock_path, "a+", encoding="utf-8")  # Open the persistent coordination file without truncation
        fcntl.flock(
            lock_file.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        )  # Serialize writers while allowing concurrent complete loads
        return lock_file  # Keep the descriptor open for the caller's critical section
    except Exception:
        if lock_file is not None:  # Close a descriptor when lock acquisition fails
            lock_file.close()  # Release any partially acquired lock
        raise


def validate_stacking_pca_cache_metadata(metadata: Any, expected_context: dict, artifact_paths: dict) -> Optional[str]:
    """
    Validate provenance metadata before any transformer deserialization.

    :param metadata: Parsed PCA cache metadata payload.
    :param expected_context: Current deterministic PCA compatibility context.
    :param artifact_paths: Current expected artifact paths and cache identity.
    :return: Rejection reason string, or None when metadata is compatible.
    """

    if not isinstance(metadata, dict):  # Require a JSON object as the metadata root.
        return "metadata root is not a JSON object"  # Reject malformed metadata roots.
    for (
        field_name,
        expected_value,
    ) in expected_context.items():  # Compare every deterministic provenance field before loading joblib content.
        if (
            metadata.get(field_name) != expected_value
        ):  # Reject the first incompatible provenance field with an exact reason.
            return (  # Report the incompatible field without deserializing the transformer.
                f"metadata field '{field_name}' does not match the current PCA input context"
            )
    if metadata.get("cache_identity") != artifact_paths.get(
        "cache_identity"
    ):  # Require metadata to identify the exact artifact filename variant.
        return (  # Reject metadata copied between cache variants.
            "cache_identity does not match the expected artifact identity"
        )
    if metadata.get("stacking_directory") != artifact_paths.get(
        "stacking_directory"
    ):  # Require the recorded Stacking directory to match the current dataset root.
        return (  # Reject relocated or cross-dataset metadata.
            "stacking_directory does not match the current dataset artifact root"
        )
    if metadata.get("models_directory") != artifact_paths.get(
        "models_directory"
    ):  # Require the recorded dataset model directory to match.
        return (  # Reject metadata from another dataset slug.
            "models_directory does not match the current dataset slug directory"
        )
    if metadata.get("transformer_artifact") != os.path.basename(
        str(artifact_paths.get("transformer_path"))
    ):  # Require the referenced joblib filename to match the expected path.
        return (  # Reject filename substitution before deserialization.
            "transformer_artifact does not match the expected joblib filename"
        )
    if (
        metadata.get("scaler_artifact", "missing") is not None
    ):  # The current PCA flow must use the freshly fitted pre-PCA scaler rather than a duplicate scaler artifact.
        return (  # Reject incompatible scaling artifact semantics.
            "scaler_artifact must be null for the current pre-scaled PCA flow"
        )
    transformer_sha256 = metadata.get("transformer_sha256")  # Read the expected transformer integrity digest.
    if (
        not isinstance(transformer_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", transformer_sha256) is None
    ):  # Require a valid lowercase SHA-256 value.
        return "transformer_sha256 is missing or invalid"  # Reject metadata without usable artifact integrity data.
    if (
        not isinstance(metadata.get("transformer_size_bytes"), int) or metadata.get("transformer_size_bytes", 0) <= 0
    ):  # Require a positive serialized artifact size.
        return "transformer_size_bytes is missing or invalid"  # Reject incomplete artifact metadata.
    if not isinstance(metadata.get("created_at"), str) or not metadata.get(
        "created_at"
    ):  # Require a creation timestamp for provenance.
        return "created_at is missing or invalid"  # Reject incomplete provenance metadata.
    if "fitted_svd_solver" not in metadata:  # Require the fitted PCA solver selected by scikit-learn.
        return "fitted_svd_solver is missing"  # Reject metadata without fitted solver provenance.
    return None  # Accept metadata only after every compatibility requirement passes.


def validate_loaded_stacking_pca_transformer(
    transformer: Any,
    expected_context: dict,
    metadata: dict,
    *,
    PCA: type[SklearnPCA],
    normalize_metadata_for_json: Callable[..., Any],
) -> Optional[str]:
    """
    Validate the deserialized fitted PCA object against current provenance.

    :param transformer: Deserialized fitted PCA object.
    :param expected_context: Current deterministic PCA compatibility context.
    :param metadata: Validated cache metadata payload.
    :return: Rejection reason string, or None when the transformer is compatible.
    """

    if not isinstance(transformer, PCA):  # Require the exact estimator family used by the stacking PCA flow.
        return f"loaded object type is {type(transformer).__name__}, expected PCA"  # Reject unrelated joblib content.
    if normalize_metadata_for_json(transformer.get_params(deep=False)) != expected_context.get(
        "pca_params"
    ):  # Require constructor parameters to match current PCA semantics.
        return "loaded PCA parameters do not match the current PCA configuration"  # Reject parameter drift.
    if int(getattr(transformer, "n_components_", -1)) != int(
        expected_context.get("n_components", -1)
    ):  # Require the fitted output dimensionality to match.
        return "loaded PCA fitted component count does not match"  # Reject fitted dimensionality drift.
    if int(getattr(transformer, "n_features_in_", -1)) != int(
        expected_context.get("feature_count", -1)
    ):  # Require the fitted input width to match ordered feature provenance.
        return "loaded PCA input feature count does not match"  # Reject fitted input-width drift.
    components = getattr(
        transformer, "components_", None
    )  # Read the fitted component matrix for structural validation.
    expected_shape = (
        int(expected_context.get("n_components", -1)),
        int(expected_context.get("feature_count", -1)),
    )  # Build the required component matrix shape.
    if (
        not isinstance(components, np.ndarray) or components.shape != expected_shape
    ):  # Require a complete fitted component matrix.
        return (  # Reject incomplete or malformed fitted state.
            f"loaded PCA component matrix shape does not match {expected_shape}"
        )
    if metadata.get("fitted_svd_solver") != getattr(
        transformer, "_fit_svd_solver", None
    ):  # Require the serialized fitted solver to match metadata.
        return "loaded PCA fitted solver does not match metadata"  # Reject inconsistent fitted-state provenance.
    return None  # Accept the loaded transformer only after structural validation passes.
