"""Model artifacts implementation for the stacking pipeline.

The entry point supplies its live runtime namespace explicitly. This preserves
late-bound callbacks, shared state and multiprocessing target identity without
importing the entry point here. Each function only accesses its required names.
Ownership cells are single-element lists consumed immediately on entry; they
avoid retaining large inputs in compatibility-wrapper frames.
"""

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from pathlib import Path
import json
import math

from utils.stacking.canonical_cache import metadata, base_identity

from typing import Any


def cleanup_incomplete_stacking_model_transactions(
    models_directory,
    config=None,
    *,
    _runtime,
):
    """
    Recover classifier writes interrupted after publishing their ownership marker.

    :param models_directory: Locked dataset model directory to inspect.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    directory = Path(models_directory)  # Restrict recovery to the locked dataset model directory
    for marker_path in directory.glob(
        ".*_model.joblib.pending.json"
    ):  # Inspect only explicit classifier transaction markers
        try:
            with open(marker_path, "r", encoding="utf-8") as marker_file:
                marker = _runtime.json.load(marker_file)  # Parse ownership and compatibility proof
        except Exception:
            continue  # Preserve malformed markers and unknown files conservatively
        artifact_context = (
            marker.get("artifact_context") if isinstance(marker, dict) else None
        )  # Read the exact pending compatibility context
        artifact_identity = (
            marker.get("artifact_identity") if isinstance(marker, dict) else None
        )  # Read the pending deterministic identity
        model_artifact = (
            marker.get("model_artifact") if isinstance(marker, dict) else None
        )  # Read the pending model basename
        metadata_artifact = (
            marker.get("metadata_artifact") if isinstance(marker, dict) else None
        )  # Read the pending metadata basename
        if (
            not isinstance(artifact_context, dict)
            or not isinstance(artifact_identity, str)
            or _runtime.re.fullmatch(r"[0-9a-f]{64}", artifact_identity) is None
        ):
            continue  # Require complete deterministic ownership proof
        if (
            not isinstance(model_artifact, str)
            or _runtime.os.path.basename(model_artifact) != model_artifact
            or not model_artifact.endswith(f"__{artifact_identity[:16]}_model.joblib")
        ):
            continue  # Reject unsafe or mismatched model references
        expected_metadata_artifact = (  # Derive the synchronized metadata basename
            f"{model_artifact[:-len('_model.joblib')]}_meta.json"
        )
        if (
            metadata_artifact != expected_metadata_artifact
            or _runtime.os.path.basename(str(metadata_artifact)) != metadata_artifact
        ):
            continue  # Require the exact companion metadata reference
        pending_paths = {
            "artifact_identity": artifact_identity,
            "model_path": str(directory / model_artifact),
            "metadata_path": str(directory / metadata_artifact),
        }  # Assemble paths for pair validation
        pair_is_valid = _runtime.stacking_model_artifact_pair_is_valid(
            pending_paths, artifact_context
        )  # Preserve a pair completed immediately before termination
        cleanup_failed = False  # Retain the marker whenever any required removal fails
        if not pair_is_valid:  # Remove only an incomplete pair proven by its transaction marker
            for artifact_path in (
                Path(pending_paths["model_path"]),
                Path(pending_paths["metadata_path"]),
            ):
                try:
                    if artifact_path.is_file():
                        artifact_path.unlink()  # Remove the exact incomplete final artifact
                except Exception as exc:
                    cleanup_failed = True  # Keep ownership proof for a later retry
                    print(
                        f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to remove incomplete stacking artifact"
                        f" {artifact_path}: {exc}{_runtime.Style.RESET_ALL}"
                    )  # Log without hiding another error
        for final_artifact in (
            model_artifact,
            metadata_artifact,
        ):  # Remove atomic temporary files tied to this proven transaction
            for temporary_path in directory.glob(f".{final_artifact}.*.tmp"):
                try:
                    temporary_path.unlink()  # Remove the exact interrupted atomic-write temporary file
                except Exception as exc:
                    cleanup_failed = True  # Keep the marker for a later retry
                    print(
                        f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to remove incomplete stacking artifact"
                        f" {temporary_path}: {exc}{_runtime.Style.RESET_ALL}"
                    )  # Log cleanup failure
        if not cleanup_failed:
            try:
                marker_path.unlink()  # Clear transaction ownership proof only after recovery is complete
                _runtime.verbose_output(
                    f"{_runtime.BackgroundColors.GREEN}Recovered interrupted stacking classifier artifact transaction:"
                    f" {_runtime.BackgroundColors.CYAN}{marker_path.name}{_runtime.Style.RESET_ALL}",
                    config=config,
                )  # Log recovery when verbose
            except Exception as exc:
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to remove stacking artifact transaction marker"
                    f" {marker_path}: {exc}{_runtime.Style.RESET_ALL}"
                )  # Preserve completed artifacts when marker cleanup fails
    for temporary_marker in directory.glob(
        ".*_model.joblib.pending.json.*.tmp"
    ):  # Marker temp files cannot precede any large model publication
        try:
            temporary_marker.unlink()  # Remove an interrupted marker write while the dataset artifact lock is exclusive
        except Exception as exc:
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to remove incomplete stacking transaction marker"
                f" {temporary_marker}: {exc}{_runtime.Style.RESET_ALL}"
            )  # Keep recovery best-effort


def export_model_and_scaler(
    model,
    scaler,
    dataset_name,
    model_name,
    feature_set=None,
    dataset_csv_path=None,
    config=None,
    artifact_context=None,
    label_encoder=None,
    transformer=None,
    force_replace_incompatible=False,
    *,
    _runtime,
):
    """
    Export model, scaler and metadata for stacking evaluations.

    :param model: Trained model to export
    :param scaler: Fitted scaler to export
    :param dataset_name: Name of dataset
    :param model_name: Name of model
    :param feature_set: Feature set name (GA, RFE, PCA, etc.)
    :param dataset_csv_path: Path to dataset CSV file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :param artifact_context: Deterministic original-training compatibility context
    :param label_encoder: Fitted original-training label encoder
    :param transformer: Optional fitted original-training PCA transformer
    :param force_replace_incompatible: Replace a metadata-valid artifact that failed full model loading during
        reconstruction.
    :return: Persisted classifier artifact path
    """

    artifact_lock = None  # Track the dataset artifact lock for exception-safe release
    artifact_paths = None  # Track resolved paths for interrupted-write recovery
    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        if not dataset_csv_path:
            raise ValueError("dataset_csv_path is required to safely export models")
        if not isinstance(artifact_context, dict) or scaler is None or label_encoder is None:
            raise ValueError("Complete classifier artifact context and fitted preprocessing are required")
        _runtime.assert_predictive_feature_schema(
            artifact_context["input_feature_names"], "saved classifier input schema"
        )
        _runtime.assert_predictive_feature_schema(
            artifact_context["model_feature_names"], "saved classifier model schema"
        )
        fitted_width = getattr(model, "n_features_in_", None)
        if fitted_width is not None and int(fitted_width) != len(artifact_context["model_feature_names"]):
            raise ValueError(
                f"Refusing to save model: fitted width {fitted_width} != predictive feature names"
                f" {len(artifact_context['model_feature_names'])}"
            )
        artifact_paths = _runtime.resolve_stacking_model_artifact_paths(
            dataset_name, str(dataset_csv_path), model_name, str(feature_set), artifact_context, config
        )
        artifact_lock = _runtime.acquire_stacking_artifact_lock(
            artifact_paths["lock_path"], exclusive=True
        )  # Prevent concurrent loads, writes, or cleanup in this dataset directory
        _runtime.cleanup_incomplete_stacking_model_transactions(
            artifact_paths["models_directory"], config=config
        )  # Recover only ownership-proven interrupted writes
        if not force_replace_incompatible and _runtime.stacking_model_artifact_pair_is_valid(
            artifact_paths, artifact_context
        ):  # Reuse validated metadata only for ordinary exports; reconstruction must replace the rejected model.
            _runtime.cleanup_superseded_stacking_model_artifacts(
                artifact_paths, artifact_context, config=config
            )  # Remove temporary files for this reused full identity.
            return artifact_paths["model_path"]  # Preserve the existing artifact bytes and timestamp
        bundle = {
            "model": model,
            "configured_model_params": artifact_context[
                "model_params"
            ],  # Persist the verified pre-fit estimator configuration independently of fitted estimator mutations.
            "scaler": scaler,
            "label_encoder": label_encoder,
            "transformer": transformer,
            "input_feature_names": list(artifact_context["input_feature_names"]),
            "model_feature_names": list(artifact_context["model_feature_names"]),
            "artifact_identity": artifact_paths["artifact_identity"],
        }
        transaction_path = str(
            Path(artifact_paths["models_directory"])
            / f".{_runtime.os.path.basename(artifact_paths['model_path'])}.pending.json"
        )  # Publish ownership proof before any large final artifact
        transaction_marker = {
            "artifact_type": "stacking_classifier_write_transaction",
            "artifact_context": artifact_context,
            "artifact_identity": artifact_paths["artifact_identity"],
            "model_artifact": _runtime.os.path.basename(artifact_paths["model_path"]),
            "metadata_artifact": _runtime.os.path.basename(artifact_paths["metadata_path"]),
        }  # Record exact recovery paths and compatibility identity
        _runtime.write_stacking_pca_artifact_atomically(
            transaction_marker, transaction_path, "json"
        )  # Make interrupted model publication safely recoverable
        _runtime.write_stacking_pca_artifact_atomically(bundle, artifact_paths["model_path"], "joblib")
        model_size = int(_runtime.os.path.getsize(artifact_paths["model_path"]))
        scaler_state = _runtime.normalize_metadata_for_json(
            {
                "mean_": scaler.mean_,
                "scale_": scaler.scale_,
                "var_": scaler.var_,
                "n_samples_seen_": scaler.n_samples_seen_,
            }
        )
        metadata = dict(artifact_context)
        if _runtime.is_disk_forest(model):
            metadata["model_storage_format"] = "disk_forest_zip64_v1"
        metadata.update(
            {
                "created_at": _runtime.datetime.datetime.now(_runtime.datetime.timezone.utc).isoformat(),
                "artifact_identity": artifact_paths["artifact_identity"],
                "model_artifact": _runtime.os.path.basename(artifact_paths["model_path"]),
                "model_size_bytes": model_size,
                "model_sha256": _runtime.calculate_file_sha256(artifact_paths["model_path"]),
                "train_sample_count": int(getattr(scaler, "n_samples_seen_", 0)),
                "scaler_state_digest": (
                    _runtime.hashlib.sha256(
                        _runtime.json.dumps(scaler_state, sort_keys=True, allow_nan=False).encode("utf-8")
                    ).hexdigest()
                ),
            }
        )
        _runtime.write_stacking_pca_artifact_atomically(metadata, artifact_paths["metadata_path"], "json")
        try:
            _runtime.os.unlink(
                transaction_path
            )  # Remove ownership marker after the synchronized pair is completely published
        except FileNotFoundError:
            pass  # Treat an already absent marker as complete cleanup
        except Exception as cleanup_exc:
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to remove completed stacking artifact transaction"
                f" marker {transaction_path}: {cleanup_exc}{_runtime.Style.RESET_ALL}"
            )  # Preserve the valid pair and allow the next locked run to retry
        _runtime.cleanup_superseded_stacking_model_artifacts(
            artifact_paths, artifact_context, config=config
        )  # Remove temporary files without deleting distinct valid identities.
        relative_model = _runtime.os.path.relpath(artifact_paths["model_path"], artifact_paths["stacking_output_dir"])
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Exported classifier and fitted preprocessing to"
            f" {_runtime.BackgroundColors.CYAN}{relative_model}{_runtime.Style.RESET_ALL}",
            config=config,
        )
        return artifact_paths["model_path"]
    except Exception as e:
        if (
            artifact_lock is not None and artifact_paths is not None
        ):  # Recover this handled write failure while the exclusive lock is still held
            try:
                _runtime.cleanup_incomplete_stacking_model_transactions(
                    artifact_paths["models_directory"], config=config
                )  # Remove only marker-proven incomplete files and preserve prior valid versions
            except Exception as cleanup_exc:
                print(
                    f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to recover interrupted stacking artifact"
                    f" write: {cleanup_exc}{_runtime.Style.RESET_ALL}"
                )  # Do not hide the original export error
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
    finally:
        if artifact_lock is not None:  # Release the process-safe dataset artifact lock on every return or error
            artifact_lock.close()  # Closing the descriptor releases flock automatically


def load_existing_model_if_available(
    model_name,
    dataset_file,
    dataset_name,
    feature_set,
    artifact_context,
    config=None,
    *,
    _runtime,
):
    """
    Load one strictly compatible original-trained classifier and its preprocessing.

    :param model_name: Configured classifier name
    :param dataset_file: Dataset file or directory identity
    :param dataset_name: Existing dataset folder identity used by model exports
    :param feature_set: Feature-set and hyperparameter-mode identity
    :param artifact_context: Expected deterministic compatibility context
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple containing the loaded artifact bundle or None and a factual rejection reason
    """

    artifact_lock = None  # Track the dataset artifact lock for every return path
    try:
        if config is None:  # If no config provided
            config = _runtime.CONFIG  # Use global CONFIG

        artifact_paths = _runtime.resolve_stacking_model_artifact_paths(
            dataset_name, str(dataset_file), model_name, str(feature_set), artifact_context, config
        )
        artifact_lock = _runtime.acquire_stacking_artifact_lock(
            artifact_paths["lock_path"], exclusive=True
        )  # Prevent replacement and allow safe post-validation retention cleanup
        _runtime.cleanup_incomplete_stacking_model_transactions(
            artifact_paths["models_directory"], config=config
        )  # Recover marker-proven interrupted writes before checking availability
        metadata_path = artifact_paths["metadata_path"]
        model_path = artifact_paths["model_path"]
        if not _runtime.os.path.isfile(metadata_path) or not _runtime.os.path.isfile(model_path):
            return None, "expected classifier artifact or metadata file is missing"
        try:
            with open(metadata_path, "r", encoding="utf-8") as metadata_file:
                metadata = _runtime.json.load(metadata_file)
        except Exception as exc:
            _exit_if_coordinator_memory_exhaustion()
            return None, f"classifier metadata is unreadable: {exc}"
        if not isinstance(metadata, dict):
            return None, "classifier metadata root is not a JSON object"
        for field_name, expected_value in artifact_context.items():
            if metadata.get(field_name) != expected_value:
                return None, f"classifier metadata field '{field_name}' is incompatible"
        if metadata.get("artifact_identity") != artifact_paths["artifact_identity"]:
            return None, "classifier artifact identity is incompatible"
        if metadata.get("model_artifact") != _runtime.os.path.basename(model_path):
            return None, "classifier metadata references a different model file"
        try:
            if int(metadata.get("model_size_bytes", -1)) != int(_runtime.os.path.getsize(model_path)):
                return None, "classifier artifact size is incompatible"
            if metadata.get("model_sha256") != _runtime.calculate_file_sha256(model_path):
                return None, "classifier artifact SHA-256 is incompatible"
            bundle = _runtime.load_classifier_bundle(model_path, legacy_loader=_runtime.load)
        except Exception as exc:
            _exit_if_coordinator_memory_exhaustion()
            return None, f"classifier artifact is unreadable: {exc}"
        if not isinstance(bundle, dict):
            return None, "classifier artifact root is not a dictionary"
        required_components = (
            "model",
            "scaler",
            "label_encoder",
            "transformer",
            "input_feature_names",
            "model_feature_names",
            "artifact_identity",
        )
        if any(component not in bundle for component in required_components):
            return None, "classifier artifact is missing required inference components"
        if bundle.get("artifact_identity") != artifact_paths["artifact_identity"]:
            return None, "classifier bundle identity is incompatible"
        if bundle.get("input_feature_names") != artifact_context.get("input_feature_names") or bundle.get(
            "model_feature_names"
        ) != artifact_context.get("model_feature_names"):
            return None, "classifier bundle feature schema is incompatible"
        loaded_model = bundle.get("model")
        loaded_model_class = f"{loaded_model.__class__.__module__}.{loaded_model.__class__.__name__}"
        loaded_model_params = _runtime.normalize_metadata_for_json(
            getattr(loaded_model, "get_params")(deep=True) if hasattr(loaded_model, "get_params") else {}
        )
        configured_model_params = bundle.get(
            "configured_model_params", loaded_model_params
        )  # Prefer the saved pre-fit estimator identity; fitted estimators may mutate exposed parameters.
        if loaded_model_class != artifact_context.get("model_class") or configured_model_params != artifact_context.get(
            "model_params"
        ):
            return None, "classifier bundle model configuration is incompatible"
        if not isinstance(bundle.get("scaler"), _runtime.StandardScaler) or not isinstance(
            bundle.get("label_encoder"), _runtime.LabelEncoder
        ):
            return None, "classifier bundle preprocessing types are incompatible"
        loaded_scaler = bundle["scaler"]
        if _runtime.normalize_metadata_for_json(loaded_scaler.get_params(deep=False)) != artifact_context.get(
            "scaler_params"
        ):
            return None, "classifier bundle scaler configuration is incompatible"
        loaded_scaler_state = _runtime.normalize_metadata_for_json(
            {
                "mean_": loaded_scaler.mean_,
                "scale_": loaded_scaler.scale_,
                "var_": loaded_scaler.var_,
                "n_samples_seen_": loaded_scaler.n_samples_seen_,
            }
        )
        loaded_scaler_digest = _runtime.hashlib.sha256(
            _runtime.json.dumps(loaded_scaler_state, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()
        if metadata.get("scaler_state_digest") != loaded_scaler_digest:
            return None, "classifier bundle scaler state is incompatible"
        if _runtime.normalize_metadata_for_json(bundle["label_encoder"].classes_) != artifact_context.get(
            "label_classes"
        ):
            return None, "classifier bundle label encoding is incompatible"
        expected_transformer = artifact_context.get("transformer")
        if (expected_transformer is None) != (bundle.get("transformer") is None):
            return None, "classifier bundle transformer presence is incompatible"
        if bundle.get("transformer") is not None:
            loaded_transformer = bundle["transformer"]
            loaded_transformer_metadata = {
                "class": f"{loaded_transformer.__class__.__module__}.{loaded_transformer.__class__.__name__}",
                "params": _runtime.normalize_metadata_for_json(
                    loaded_transformer.get_params(deep=False) if hasattr(loaded_transformer, "get_params") else {}
                ),
            }
            if loaded_transformer_metadata != expected_transformer:
                return None, "classifier bundle transformer configuration is incompatible"
        bundle["exported_model_filename"] = _runtime.os.path.basename(
            model_path
        )  # Expose the exact validated artifact basename to new loaded-model result rows.
        _runtime.cleanup_superseded_stacking_model_artifacts(
            artifact_paths, artifact_context, config=config
        )  # Remove temporary files without deleting distinct valid identities.
        _runtime.verbose_output(
            f"{_runtime.BackgroundColors.GREEN}Loaded compatible original-trained classifier from"
            f" {_runtime.BackgroundColors.CYAN}{model_path}{_runtime.Style.RESET_ALL}",
            config=config,
        )
        return bundle, None
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
    finally:
        if artifact_lock is not None:  # Release the lock on cache misses, rejections, successful loads, and errors
            artifact_lock.close()  # Closing the descriptor releases flock automatically


def load_stacking_pca_cache(
    expected_context,
    artifact_paths,
    config=None,
    *,
    _runtime,
):
    """
    Load a fitted PCA transformer only after strict metadata and integrity validation.

    :param expected_context: Current deterministic PCA compatibility context.
    :param artifact_paths: Current expected artifact paths and cache identity.
    :param config: Runtime configuration dictionary.
    :return: Compatible fitted PCA transformer, or None when reuse is unsafe.
    """

    metadata_path = str(artifact_paths["metadata_path"])  # Read the expected companion metadata path.
    transformer_path = str(artifact_paths["transformer_path"])  # Read the expected fitted transformer path.
    legacy_paths = [
        str(path) for path in artifact_paths.get("legacy_paths", [artifact_paths["legacy_path"]])
    ]  # Read every known rejected legacy bare pickle path.
    for legacy_path in legacy_paths:  # Inspect legacy locations only for explicit rejection diagnostics.
        if _runtime.os.path.exists(legacy_path):  # Detect an old bare pickle without opening or deserializing it.
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Legacy bare PCA pickle rejected because provenance"
                f" metadata is unavailable: {_runtime.BackgroundColors.CYAN}{legacy_path}{_runtime.Style.RESET_ALL}"
            )  # Explain why the legacy cache is never reused.
    if not _runtime.os.path.isfile(
        metadata_path
    ):  # Require companion provenance before considering any joblib artifact.
        orphan_text = (
            " An orphan transformer joblib was also found and rejected."
            if _runtime.os.path.isfile(transformer_path)
            else ""
        )  # Describe an unsafe transformer without metadata.
        print(
            f"{_runtime.BackgroundColors.YELLOW}[INFO] Compatible fitted PCA cache not found because metadata is"
            " missing at:"
            f" {_runtime.BackgroundColors.CYAN}{metadata_path}{_runtime.BackgroundColors.YELLOW}.{
                orphan_text
            }{_runtime.Style.RESET_ALL}"
        )  # Report the exact cache miss reason.
        return None  # Fit a new transformer when metadata is unavailable.
    try:  # Parse metadata before loading executable joblib content.
        with open(metadata_path, "r", encoding="utf-8") as file_obj:  # Open the companion provenance metadata.
            metadata = _runtime.json.load(file_obj)  # Parse the metadata JSON payload.
    except Exception as exc:  # Treat corrupted metadata as a safe cache miss.
        _exit_if_coordinator_memory_exhaustion()
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Fitted PCA cache rejected because metadata could not be"
            f" parsed at {_runtime.BackgroundColors.CYAN}{metadata_path}{_runtime.BackgroundColors.YELLOW}:"
            f" {exc}{_runtime.Style.RESET_ALL}"
        )  # Report corrupted metadata without stopping evaluation.
        return None  # Fit a new transformer after metadata corruption.

    rejection_reason = _runtime.validate_stacking_pca_cache_metadata(
        metadata, expected_context, artifact_paths
    )  # Validate path-independent provenance before deserialization.
    if rejection_reason is not None:  # Reject stale or incompatible metadata explicitly.
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Fitted PCA cache rejected: {rejection_reason}. Metadata:"
            f" {_runtime.BackgroundColors.CYAN}{metadata_path}{_runtime.Style.RESET_ALL}"
        )  # Report the exact metadata incompatibility.
        return None  # Fit a new transformer after metadata rejection.
    if not _runtime.os.path.isfile(transformer_path):  # Require the metadata-referenced transformer artifact.
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Fitted PCA cache rejected because transformer joblib is"
            f" missing at: {_runtime.BackgroundColors.CYAN}{transformer_path}{_runtime.Style.RESET_ALL}"
        )  # Report the missing serialized transformer.
        return None  # Fit a new transformer when joblib content is unavailable.
    actual_size = int(
        _runtime.os.path.getsize(transformer_path)
    )  # Read the serialized transformer size before deserialization.
    if actual_size != int(metadata["transformer_size_bytes"]):  # Require the artifact size recorded during atomic save.
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Fitted PCA cache rejected because transformer size changed:"
            f" expected {metadata['transformer_size_bytes']}, found {actual_size}.{_runtime.Style.RESET_ALL}"
        )  # Report artifact truncation or replacement.
        return None  # Fit a new transformer after integrity failure.
    actual_sha256 = _runtime.calculate_file_sha256(
        transformer_path
    )  # Calculate the transformer integrity digest before joblib loading.
    if (
        actual_sha256 != metadata["transformer_sha256"]
    ):  # Require exact artifact bytes written with the validated metadata.
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Fitted PCA cache rejected because transformer SHA-256 does"
            f" not match metadata at: {_runtime.BackgroundColors.CYAN}{transformer_path}{_runtime.Style.RESET_ALL}"
        )  # Report byte-level artifact corruption.
        return None  # Fit a new transformer after integrity failure.
    try:  # Deserialize only after metadata and artifact integrity validation succeed.
        transformer = _runtime.load(
            transformer_path
        )  # Load the fitted PCA transformer through the existing joblib dependency.
    except Exception as exc:  # Treat corrupted or incompatible joblib content as a safe cache miss.
        _exit_if_coordinator_memory_exhaustion()
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Fitted PCA cache rejected because transformer joblib could"
            f" not be loaded at {_runtime.BackgroundColors.CYAN}{transformer_path}{_runtime.BackgroundColors.YELLOW}:"
            f" {exc}{_runtime.Style.RESET_ALL}"
        )  # Report deserialization failure without stopping evaluation.
        return None  # Fit a new transformer after joblib corruption.
    rejection_reason = _runtime.validate_loaded_stacking_pca_transformer(
        transformer, expected_context, metadata
    )  # Validate fitted estimator type, parameters, and learned state.
    if rejection_reason is not None:  # Reject incompatible deserialized state.
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Fitted PCA cache rejected: {rejection_reason}. Transformer:"
            f" {_runtime.BackgroundColors.CYAN}{transformer_path}{_runtime.Style.RESET_ALL}"
        )  # Report the exact fitted-state incompatibility.
        return None  # Fit a new transformer after fitted-state rejection.
    print(
        f"{_runtime.BackgroundColors.GREEN}[INFO] Compatible fitted PCA transformer cache loaded from:"
        f" {_runtime.BackgroundColors.CYAN}{transformer_path}{_runtime.Style.RESET_ALL}"
    )  # Confirm safe reuse after all validation stages.
    return _runtime.cast(_runtime.PCA, transformer)  # Return the strictly validated fitted PCA transformer.


def save_stacking_pca_cache(
    transformer,
    cache_context,
    artifact_paths,
    config=None,
    *,
    _runtime,
):
    """
    Atomically save a fitted PCA transformer and companion provenance metadata.

    :param transformer: Fitted PCA transformer to persist.
    :param cache_context: Deterministic PCA compatibility context.
    :param artifact_paths: Resolved dataset-local artifact paths.
    :param config: Runtime configuration dictionary.
    :return: True when transformer and metadata were published successfully.
    """

    try:  # Keep cache persistence best-effort so scientific evaluation can continue after write failures.
        fitted_solver = getattr(
            transformer, "_fit_svd_solver", None
        )  # Record the solver selected by scikit-learn during fitting.
        fitted_metadata = {
            "fitted_svd_solver": fitted_solver
        }  # Build the fitted-state metadata required by estimator validation.
        rejection_reason = _runtime.validate_loaded_stacking_pca_transformer(
            transformer, cache_context, fitted_metadata
        )  # Validate the fitted object before writing any final artifact.
        if rejection_reason is not None:  # Refuse to persist incomplete or incompatible fitted state.
            raise ValueError(rejection_reason)  # Route invalid fitted state through the non-fatal save warning.
        models_directory = str(
            artifact_paths["models_directory"]
        )  # Read the dataset-specific Stacking model directory.
        Path(models_directory).mkdir(
            parents=True, exist_ok=True
        )  # Create the existing model artifact directory convention.
        transformer_path = str(artifact_paths["transformer_path"])  # Read the final transformer joblib path.
        metadata_path = str(artifact_paths["metadata_path"])  # Read the final companion metadata path.
        _runtime.write_stacking_pca_artifact_atomically(
            transformer, transformer_path, "joblib"
        )  # Publish the fitted transformer atomically before its metadata.
        transformer_size = int(
            _runtime.os.path.getsize(transformer_path)
        )  # Record the published transformer size for integrity validation.
        transformer_sha256 = _runtime.calculate_file_sha256(
            transformer_path
        )  # Record the published transformer SHA-256 before metadata publication.
        metadata = dict(cache_context)  # Copy deterministic provenance without mutating caller-owned context.
        metadata.update(
            {  # Add creation, path, integrity, and fitted-state metadata.
                "created_at": (
                    _runtime.datetime.datetime.now(_runtime.datetime.timezone.utc).isoformat()
                ),  # Store an explicit UTC artifact creation timestamp.
                "stacking_directory": str(
                    artifact_paths["stacking_directory"]
                ),  # Store the resolved dataset-local Stacking directory.
                "models_directory": models_directory,  # Store the resolved dataset-slug model directory.
                "cache_identity": str(
                    artifact_paths["cache_identity"]
                ),  # Store the deterministic provenance fingerprint.
                "transformer_artifact": _runtime.os.path.basename(
                    transformer_path
                ),  # Store the exact companion transformer filename.
                "transformer_size_bytes": (
                    transformer_size
                ),  # Store serialized transformer size for integrity validation.
                "transformer_sha256": transformer_sha256,  # Store serialized transformer content integrity.
                "scaler_artifact": (
                    None
                ),  # Record that no duplicate scaler artifact is required by the pre-scaled PCA flow.
                "fitted_svd_solver": fitted_solver,  # Store the solver selected during PCA fitting.
            }
        )  # Complete fitted artifact metadata without changing deterministic context fields.
        _runtime.write_stacking_pca_artifact_atomically(
            metadata, metadata_path, "json"
        )  # Publish metadata atomically only after the transformer is complete.
        print(
            f"{_runtime.BackgroundColors.GREEN}[INFO] Provenance-bearing fitted PCA cache saved successfully. Metadata:"
            f" {_runtime.BackgroundColors.CYAN}{metadata_path}{_runtime.BackgroundColors.GREEN}. Transformer:"
            f" {_runtime.BackgroundColors.CYAN}{transformer_path}{_runtime.Style.RESET_ALL}"
        )  # Confirm both final artifacts were published.
        return True  # Report successful cache persistence.
    except Exception as exc:  # Preserve PCA evaluation when artifact persistence fails.
        _exit_if_coordinator_memory_exhaustion()
        print(
            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Failed to save fitted PCA transformer cache; evaluation will"
            f" continue with the in-memory transformer: {exc}{_runtime.Style.RESET_ALL}"
        )  # Report the non-fatal cache save failure.
        return False  # Report that no reusable cache was published.


def resolve_historical_stacking_model_artifact(
    result_entry,
    csv_path,
    config,
    artifacts=None,
    artifact_metadata_cache=None,
    *,
    _runtime,
):
    """
    Resolve one exact persisted classifier artifact for a historical row.

    :param result_entry: Canonical historical result row.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param config: Runtime configuration dictionary.
    :param artifacts: Optional dataset-local identity-bearing companion metadata candidates.
    :param artifact_metadata_cache: Optional dataset-local metadata candidate cache.
    :return: Metadata path, metadata, artifact context, and exact model basename.
    """

    direct_reason = None  # Preserve exact row-linked locator failure for diagnostics.
    candidates: list[tuple[Path, dict, dict]] = []  # Accumulate exact compatible identities.
    exported_filename = result_entry.get(
        "exported_model_filename"
    )  # Prefer explicit persisted provenance when available.
    models_root = (
        Path(_runtime.get_stacking_output_dir(csv_path, config)) / "Models"
    )  # Resolve established dataset-local model area.
    if _runtime.has_serialized_value(exported_filename):  # Resolve exact basename before broad metadata discovery.
        exported_basename = str(exported_filename).strip()  # Normalize CSV text without changing filename content.
        if _runtime.os.path.basename(exported_basename) != exported_basename or not exported_basename.endswith(
            "_model.joblib"
        ):  # Reject path-bearing or malformed locators.
            direct_reason = "exported_model_filename is not a safe model basename"  # Record invalid direct provenance.
        else:
            direct_models = (
                [
                    directory / exported_basename
                    for directory in models_root.iterdir()
                    if directory.is_dir() and (directory / exported_basename).is_file()
                ]
                if models_root.is_dir()
                else []
            )  # Search exact basename only inside established model directories.
            if len(direct_models) > 1:  # Refuse duplicate basename ambiguity across dataset folders.
                raise RuntimeError(
                    "exported_model_filename resolves to multiple persisted model artifacts"
                )  # Preserve exact provenance under ambiguity.
            if not direct_models:  # Record missing row-linked model before metadata fallback.
                direct_reason = (  # Identify exact absent file.
                    f"exported_model_filename references a missing artifact: {exported_basename}"
                )
            else:
                direct_model_path = direct_models[0]  # Resolve unique exact row-linked model.
                direct_metadata_path = direct_model_path.with_name(
                    f"{direct_model_path.name[:-len('_model.joblib')]}_meta.json"
                )  # Resolve synchronized companion name.
                if not direct_metadata_path.is_file():  # Require companion provenance.
                    direct_reason = (  # Identify incomplete pair.
                        f"exported_model_filename companion metadata is missing: {direct_metadata_path.name}"
                    )
                else:
                    try:
                        direct_metadata = _runtime.load_exact_artifact_json(
                            direct_metadata_path
                        )  # Parse exact companion metadata.
                        direct_context = _runtime.extract_stacking_model_artifact_context(
                            direct_metadata
                        )  # Extract full hashed context.
                        mismatch_reason = _runtime.describe_stacking_model_context_mismatch(
                            result_entry, csv_path, direct_metadata, direct_context
                        )  # Validate row compatibility without filename trust.
                        if mismatch_reason is None:  # Accept direct locator only after strict compatibility.
                            candidates = [
                                (direct_metadata_path, direct_metadata, direct_context)
                            ]  # Reuse exact pair without broad discovery.
                        else:
                            direct_reason = (  # Preserve decisive direct-candidate mismatch.
                                f"exported_model_filename is incompatible: {mismatch_reason}"
                            )
                    except Exception as exc:
                        _exit_if_coordinator_memory_exhaustion()
                        direct_reason = (  # Preserve malformed companion reason.
                            f"exported_model_filename metadata is invalid: {exc}"
                        )
    if (
        not candidates
    ):  # Fall back to exact companion-metadata discovery only when direct provenance is absent or rejected.
        available_artifacts = (
            artifacts
            if artifacts is not None
            else _runtime.discover_stacking_model_artifacts(csv_path, config, artifact_metadata_cache)
        )  # Reuse cached dataset-local metadata evidence.
        candidates = [
            candidate
            for candidate in available_artifacts
            if _runtime.stacking_model_context_matches_result(result_entry, csv_path, candidate[1], candidate[2])
        ]  # Select only complete row-compatible identities.
    if not candidates:  # Leave rows without exact metadata evidence unchanged.
        hyperparameter_label = str(result_entry.get("hyperparameter_mode", ""))  # Read established display mode.
        expected_feature_set = (  # Rebuild exported feature identity.
            f"{result_entry.get('feature_set')} - {hyperparameter_label}"
        )
        near_candidates = [
            candidate
            for candidate in available_artifacts
            if candidate[2].get("model_name") == str(result_entry.get("model_name", ""))
            and candidate[2].get("feature_set") == expected_feature_set
        ]  # Narrow diagnostics to same classifier and feature/parameter slot.
        mismatch_reasons = list(
            dict.fromkeys(
                reason
                for candidate in near_candidates
                if (
                    reason := _runtime.describe_stacking_model_context_mismatch(
                        result_entry, csv_path, candidate[1], candidate[2]
                    )
                )
                is not None
            )
        )  # Collect deterministic decisive incompatibilities.
        if mismatch_reasons:  # Report candidate evidence rather than opaque absence.
            reason = (  # Bound diagnostic size while preserving useful causes.
                f"{len(near_candidates)} near candidate(s) rejected: {', '.join(mismatch_reasons[:4])}"
            )
        elif available_artifacts:
            reason = (  # Distinguish deleted or never-exported pair.
                "no physical artifact pair exists for the exact run, model, feature-set, and hyperparameter identity"
            )
        else:
            reason = "no persisted classifier metadata exists for this dataset"  # Distinguish an empty model area.
        if direct_reason is not None:  # Preserve explicit row-linked locator failure before fallback outcome.
            reason = f"{direct_reason}; metadata discovery found {reason}"  # Report both provenance paths.
        raise FileNotFoundError(reason)  # Leave scientifically unproven rows unchanged.
    if len(candidates) != 1:  # Refuse multiple identities that historical columns cannot disambiguate.
        raise RuntimeError(
            "multiple exact compatible persisted classifier artifacts exist"
        )  # Preserve empty provenance under ambiguity.
    metadata_path, metadata, context = candidates[0]  # Unpack unique identity-bearing metadata.
    artifact_paths = _runtime.resolve_stacking_model_artifact_paths(
        metadata_path.parent.name, csv_path, str(context["model_name"]), str(context["feature_set"]), context, config
    )  # Rebuild hash-bound artifact paths.
    if (
        Path(artifact_paths["metadata_path"]).resolve() != metadata_path.resolve()
    ):  # Require companion placement dictated by full identity.
        raise ValueError(
            "persisted classifier metadata path differs from its artifact identity"
        )  # Reject renamed or misplaced metadata.
    artifact_lock = _runtime.acquire_stacking_artifact_lock(
        artifact_paths["lock_path"], exclusive=False
    )  # Stabilize model and metadata bytes during integrity validation.
    try:  # Validate complete synchronized pair without loading model contents.
        if not Path(artifact_paths["model_path"]).is_file():  # Distinguish metadata left without its exact model.
            raise FileNotFoundError(
                "exact historical model artifact is not present on disk"
            )  # Report physical absence truthfully.
        if not _runtime.stacking_model_artifact_pair_is_valid(
            artifact_paths, context
        ):  # Require model existence, basename, size, and SHA-256 integrity.
            raise ValueError(
                "persisted classifier pair failed integrity validation"
            )  # Reject missing, stale, or replaced model artifacts.
    finally:
        artifact_lock.close()  # Release shared dataset artifact lock after provenance validation.
    model_filename = Path(artifact_paths["model_path"]).name  # Persist portable exact artifact basename only.
    return metadata_path, metadata, context, model_filename  # Return validated association evidence.


def recover_metrics_from_stacking_model(
    result_entry,
    csv_path,
    config,
    artifacts,
    evaluation_data_cache,
    evaluation_df,
    evaluation_source_files,
    evaluation_attack_types,
    progress,
    missing_metric_fields,
    artifact_metadata_cache=None,
    *,
    _runtime,
):
    """
    Recover missing prediction-derived metrics through one exact persisted classifier inference.

    :param result_entry: Canonical historical result row.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param config: Runtime configuration dictionary.
    :param artifacts: Optional identity-bearing classifier metadata candidates.
    :param evaluation_data_cache: Lightweight test indices and labels keyed by split provenance.
    :param evaluation_df: Already-loaded production evaluation DataFrame.
    :param evaluation_source_files: Ordered files used to build the loaded evaluation population.
    :param evaluation_attack_types: Loaded combined-files attack scope, or None for separate files.
    :param progress: Position within the current historical recovery pass.
    :param missing_metric_fields: Recoverable metrics absent from this historical row.
    :param artifact_metadata_cache: Optional dataset-local metadata candidate cache.
    :return: Canonical prediction-derived metrics and validated model basename.
    """

    with _runtime.report_historical_recovery_stage(
        result_entry, progress, "Artifact validation", config
    ):  # Trace pair.
        metadata_path, _, context, model_filename = _runtime.resolve_historical_stacking_model_artifact(
            result_entry, csv_path, config, artifacts, artifact_metadata_cache
        )  # Prefer exact row-linked provenance before cached discovery.
    print(  # Identify the exact model before deserialization.
        f"{_runtime.BackgroundColors.GREEN}[MODEL RECOVERY {progress}] "  # Include the current recovery position.
        f"{_runtime.format_historical_model_recovery_identity(result_entry)} | "  # Include the exact cached experiment.
        f"Loading artifact: {model_filename}{_runtime.Style.RESET_ALL}"  # Name the validated artifact.
    )  # Emit the loading event.
    with _runtime.report_historical_recovery_stage(
        result_entry, progress, "Model loading", config
    ):  # Trace deserialization.
        bundle, rejection_reason = _runtime.load_existing_model_if_available(
            str(context["model_name"]),
            csv_path,
            metadata_path.parent.name,
            str(context["feature_set"]),
            context,
            config=config,
        )  # Reuse strict bundle and preprocessing validation.
        if bundle is None:  # Surface exact loader rejection without inference.
            raise ValueError(rejection_reason or "persisted classifier bundle is incompatible")  # Reject bundle.
    try:  # Keep one loaded bundle scoped to this historical recovery.
        with _runtime.report_historical_recovery_stage(
            result_entry, progress, "Evaluation population", config
        ):  # Trace split.
            if _runtime.is_lstm_classifier_name(
                context.get("model_name")
            ):  # Current model metadata does not bind the generated sequence population counts.
                raise RuntimeError(
                    "exact LSTM sequence evaluation population is not proven by persisted metadata"
                )  # Skip scientifically uncertain reconstruction.
            persisted_input_feature_names = [
                str(feature) for feature in bundle["input_feature_names"]
            ]  # Read exact identity-bound feature metadata before shared split reuse.
            if not persisted_input_feature_names or len(set(persisted_input_feature_names)) != len(
                persisted_input_feature_names
            ):  # Require unambiguous persisted feature metadata.
                raise ValueError(
                    "Persisted scaler input feature schema is empty or duplicated"
                )  # Reject ambiguous feature selection.
            reserved_input_features = [
                feature for feature in persisted_input_feature_names if _runtime.is_lstm_metadata_column(feature)
            ]  # Identify historical combined-mode provenance recorded beside numeric features.
            for (
                reserved_feature
            ) in reserved_input_features:  # Prove each excluded field is the established nonnumeric sequence metadata.
                if reserved_feature not in evaluation_df.columns or _runtime.pd.api.types.is_numeric_dtype(
                    evaluation_df[reserved_feature].dtype
                ):  # Refuse exclusion when active semantics differ from original nonnumeric filtering.
                    raise ValueError(
                        f"Reserved LSTM metadata has incompatible active semantics: {reserved_feature}"
                    )  # Reject an unproven scaler schema correction.
            input_feature_names = [
                str(feature)
                for feature in _runtime.feature_columns_without_lstm_metadata(persisted_input_feature_names)
            ]  # Match original StandardScaler inputs by excluding only proven reserved nonnumeric columns.
            target_column = str(context.get("target_column", ""))  # Read proven target identity.
            if target_column in input_feature_names:  # Keep labels out of numeric preprocessing.
                raise ValueError("Persisted scaler input schema contains the target column")  # Reject target leakage.
            missing_features = [
                feature for feature in input_feature_names if feature not in evaluation_df.columns
            ]  # Validate every required active column.
            if missing_features:  # Reject changed active schemas before array materialization.
                raise ValueError(
                    f"Loaded evaluation data is missing persisted input features: {missing_features}"
                )  # Report exact absent names.
            if not evaluation_df.columns.is_unique:  # Require unambiguous active column positions.
                raise ValueError(
                    "Loaded evaluation data contains duplicate column names"
                )  # Reject ambiguous feature selection.
            input_feature_indices = [
                int(evaluation_df.columns.get_loc(feature)) for feature in input_feature_names
            ]  # Resolve exact active positions without copying all rows.
            nonnumeric_features = [
                feature
                for feature, position in zip(input_feature_names, input_feature_indices)
                if not _runtime.pd.api.types.is_numeric_dtype(evaluation_df.dtypes.iloc[position])
            ]  # Identify nonnumeric persisted input without a full-frame copy.
            if nonnumeric_features:  # Prevent strings or metadata from reaching fitted preprocessing.
                raise ValueError(
                    f"Persisted tabular input features are nonnumeric: {nonnumeric_features}"
                )  # Report schema corruption before transformation.
            scaler = bundle["scaler"]  # Reuse fitted original-training scaler.
            scaler_feature_count = getattr(scaler, "n_features_in_", None)  # Read fitted scaler width when available.
            if scaler_feature_count is not None and int(scaler_feature_count) != len(
                input_feature_names
            ):  # Require persisted names to cover exact scaler input width.
                raise ValueError(
                    "Persisted scaler width differs from input feature metadata"
                )  # Reject incomplete or polluted metadata.
            population_identity = _runtime.hashlib.sha256(
                _runtime.json.dumps(
                    {
                        field: context[field]
                        for field in (
                            "source_files",
                            "execution_mode",
                            "attack_types",
                            "target_column",
                            "label_classes",
                            "pre_split_feature_removal",
                            "test_size",
                            "random_state",
                            "stratified",
                            "sklearn_version",
                            "numpy_version",
                        )
                    },
                    sort_keys=True,
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()  # Identify one exact historical row partition independently from model features.
            if population_identity not in evaluation_data_cache:  # Reconstruct each shared test population once.
                evaluation_data_cache[population_identity] = _runtime.reconstruct_historical_test_population(
                    context, bundle, evaluation_df, evaluation_source_files, evaluation_attack_types
                )  # Retain only exact test indices, labels, and count evidence.
            test_indices, y_test, train_count = evaluation_data_cache[
                population_identity
            ]  # Reuse the proven split across classifiers.
            historical_train_count = _runtime.resolve_result_metric_float(
                result_entry, "n_samples_train"
            )  # Parse persisted training population size.
            historical_test_count = _runtime.resolve_result_metric_float(
                result_entry, "n_samples_test"
            )  # Parse persisted testing population size.
            if (
                historical_train_count is None
                or historical_test_count is None
                or not historical_train_count.is_integer()
                or not historical_test_count.is_integer()
                or int(historical_train_count) != train_count
                or int(historical_test_count) != len(y_test)
            ):  # Require historical population sizes.
                raise ValueError("Reconstructed train/test sample counts differ from historical row")  # Reject drift.
        with _runtime.report_historical_recovery_stage(
            result_entry, progress, "Feature preparation", config
        ):  # Trace input.
            X_test_raw = evaluation_df.iloc[test_indices, input_feature_indices].to_numpy(
                copy=False
            )  # Materialize only exact numeric persisted features from active population.
            X_test_scaled = _runtime.np.asarray(
                scaler.transform(X_test_raw)
            )  # Apply persisted scaling without fitting.
            transformer = bundle.get("transformer")  # Read optional fitted feature transformer.
            model_feature_names = [
                str(feature) for feature in bundle["model_feature_names"]
            ]  # Preserve exact classifier feature order.
            if transformer is not None:  # Apply a fitted PCA or equivalent persisted transformer.
                X_model = _runtime.np.asarray(
                    transformer.transform(X_test_scaled)
                )  # Transform only, preserving fitted state.
                if X_model.ndim != 2 or X_model.shape[1] != len(model_feature_names):  # Require output schema width.
                    raise ValueError(
                        "Persisted transformer output differs from model feature schema"
                    )  # Reject incompatible preprocessing.
            else:  # Select exact named feature columns after full-schema scaling.
                try:
                    feature_indices = [
                        input_feature_names.index(feature) for feature in model_feature_names
                    ]  # Resolve ordered classifier columns.
                except ValueError as exc:
                    raise ValueError(
                        "Persisted model feature schema is absent from scaler input schema"
                    ) from exc  # Reject missing features.
                X_model = X_test_scaled[:, feature_indices]  # Preserve historical model input order.
            prediction_input: Any = X_model  # Preserve array input unless fitted estimator metadata requires names.
            fitted_feature_names = getattr(
                bundle["model"], "feature_names_in_", None
            )  # Read sklearn's fitted named-feature contract when present.
            if fitted_feature_names is not None:  # Restore names only for estimators fitted with named columns.
                fitted_names = [
                    str(feature) for feature in fitted_feature_names
                ]  # Normalize fitted estimator names without reordering.
                prediction_names = model_feature_names  # Use scientific artifact names for ordinary named estimators.
                if (
                    fitted_names != model_feature_names
                ):  # Distinguish LightGBM's deterministic NumPy names from genuine mismatches.
                    positional_names = [
                        f"Column_{index}" for index in range(len(model_feature_names))
                    ]  # Rebuild LightGBM names produced by original NumPy fitting.
                    booster = getattr(bundle["model"], "booster_", None)  # Read fitted LightGBM booster when available.
                    booster_names = (
                        [str(feature) for feature in booster.feature_name()]
                        if booster is not None and callable(getattr(booster, "feature_name", None))
                        else None
                    )  # Validate underlying booster order.
                    if (
                        isinstance(bundle["model"], _runtime.lgb.LGBMClassifier)
                        and fitted_names == positional_names
                        and booster_names == positional_names
                    ):  # Accept only proven one-to-one positional equivalence.
                        prediction_names = (
                            fitted_names  # Supply estimator-accepted names without changing feature values or order.
                        )
                    else:
                        raise ValueError(
                            "Persisted estimator feature names differ from model artifact metadata"
                        )  # Reject genuine named-schema mismatch.
                prediction_input = _runtime.pd.DataFrame(
                    X_model, columns=prediction_names
                )  # Supply exact accepted names without changing numeric values or ordering.
        with _runtime.report_historical_recovery_stage(  # Trace the opaque estimator call.
            result_entry,
            progress,
            "Prediction",
            config,  # Bind the current experiment and stage.
            start_detail=(  # Report existing input shape.
                f" | Samples: {prediction_input.shape[0]:,}"  # Include current row count.
                f" | Features: {prediction_input.shape[1]:,}"  # Include current feature width.
            ),  # Finish factual prediction detail.
            completed_detail=f" | Predictions: {prediction_input.shape[0]:,}",  # Report aligned output size on success.
        ):  # Finish prediction timing scope.
            predictions = _runtime.np.asarray(
                bundle["model"].predict(prediction_input)
            )  # Perform one prediction on the proven historical input.
            if predictions.ndim != 1 or len(predictions) != len(y_test):  # Require row-aligned classifier output.
                raise ValueError(
                    "Persisted classifier predictions are not aligned with historical targets"
                )  # Reject invalid inference output.
        print(  # Identify missing metrics before canonical calculation.
            f"{_runtime.BackgroundColors.GREEN}[MODEL METRICS RECOVERY {progress}] "  # Include the current position.
            f"{_runtime.format_historical_model_recovery_identity(result_entry)} | "  # Include the exact experiment.
            # Name absent fields.
            f"Computing missing fields: {', '.join(missing_metric_fields)}{_runtime.Style.RESET_ALL}"
        )  # Emit the metric-calculation event.
        with _runtime.report_historical_recovery_stage(  # Trace canonical metrics.
            result_entry,
            progress,
            "Missing metrics",
            config,  # Bind the current stage.
            start_detail=f" | Fields: {', '.join(missing_metric_fields)}",  # Name actual missing fields.
        ):  # Finish metric stage scope.
            metrics = _runtime.compute_classification_metrics(
                y_test, predictions, bundle["label_encoder"].classes_
            )  # Compute every fingerprint metric from one prediction vector.
            fingerprint = {
                "accuracy": float(metrics[0]),
                "weighted_precision": float(metrics[1]),
                "weighted_recall": float(metrics[2]),
                "weighted_f1_score": float(metrics[3]),
                "fpr": float(metrics[4]),
                "fnr": float(metrics[5]),
            }  # Build validation-only authoritative aggregates.
        with _runtime.report_historical_recovery_stage(  # Trace aggregate proof.
            result_entry,
            progress,
            "Recovery validation",
            config,
            heartbeat=False,  # Bind the active stage.
        ):  # Finish validation scope.
            _runtime.validate_recovered_aggregate_fingerprint(
                result_entry, fingerprint, allow_missing=True
            )  # Validate.
        with _runtime.report_historical_recovery_stage(
            result_entry, progress, "Confusion matrix", config
        ):  # Trace artifacts.
            _runtime.persist_per_run_confusion_matrix_artifacts(
                result_entry, y_test, predictions, bundle["label_encoder"].classes_, csv_path, config
            )  # Reuse the single validated historical prediction for all four artifacts.
        print(  # Report exact matrix publication.
            f"{_runtime.BackgroundColors.GREEN}[CONFUSION MATRIX RECOVERED] "  # Name the artifact event.
            f"{_runtime.format_historical_model_recovery_identity(result_entry)} | "  # Identify the experiment.
            f"Progress: {progress}{_runtime.Style.RESET_ALL}"  # Include the current recovery position.
        )  # Emit the artifact event.
        metric_values = {  # Retain all canonical metrics.
            **fingerprint,  # Include established aggregates.
            "macro_f1_score": float(metrics[6]),  # Include macro F1.
            "per_class_f1_scores": str(metrics[7]),  # Include per-class F1 JSON.
        }  # Finish prediction-derived metrics.
        return metric_values, model_filename  # Return metrics with proven artifact basename.
    finally:  # Release heavy recovery references on success and failure.
        with _runtime.report_historical_recovery_stage(  # Trace released recovery state.
            result_entry,
            progress,
            "Cleanup",
            config,  # Bind the current stage.
            completed_detail=" | Released model and recovery temporaries",
            heartbeat=False,  # Report actual release.
        ):  # Finish cleanup stage scope.
            bundle.clear()  # Drop the deserialized estimator and fitted preprocessing from retained frames.
            if "scaler" in locals():  # Release the fitted scaler alias.
                del scaler  # Drop fitted preprocessing after the recovery finishes.
            if "transformer" in locals():  # Release the optional fitted transformer alias.
                del transformer  # Drop transformed feature preprocessing after the recovery finishes.
            if "booster" in locals():  # Release an optional LightGBM native model alias.
                del booster  # Drop the alias after model feature validation.
            if "prediction_input" in locals():  # Release any temporary named prediction frame.
                del prediction_input  # Drop the prediction input after inference and artifact work.
            if "predictions" in locals():  # Release the temporary prediction vector.
                del predictions  # Drop predictions after metrics and confusion matrices.
            if "X_model" in locals():  # Release the transformed model input.
                del X_model  # Drop model features after inference.
            if "X_test_scaled" in locals():  # Release the scaled evaluation matrix.
                del X_test_scaled  # Drop scaled features after inference.
            if "X_test_raw" in locals():  # Release the temporary evaluation view.
                del X_test_raw  # Drop raw feature references after inference.


def _historical_cache_entry(frame, row_index):
    """Keep recovered scores and filename maintenance distinct from a new computation."""
    entry = frame.loc[row_index].to_dict()
    if metadata(entry) is not None:
        return entry
    evidence = entry.get("_legacy_context")
    evidence = dict(evidence) if isinstance(evidence, dict) else {}
    seeds = set()
    for field in ("seed", "random_state", "evaluation_seed", "split_seed", "run_seed"):
        value = entry.get(field)
        if value is None or str(value).strip().lower() in ("", "nan", "none", "<na>"):
            continue
        number = float(value)
        if isinstance(value, bool) or not math.isfinite(number) or not number.is_integer():
            raise ValueError("Invalid historical seed")
        seeds.add(int(number))
    if len(seeds) > 1:
        raise ValueError("Conflicting historical seeds")
    if seeds:
        seed = seeds.pop()
        if "seed" in evidence and evidence["seed"] != seed:
            raise ValueError("Conflicting historical seed evidence")
        evidence["seed"] = seed
    proof = {"version": 1, "status": "historical", "identity": base_identity(entry), "available_evidence": evidence}
    if "cache_provenance" not in frame:
        frame["cache_provenance"] = None
    elif frame["cache_provenance"].dtype != "object":
        frame["cache_provenance"] = frame["cache_provenance"].astype("object")
    frame.at[row_index, "cache_provenance"] = json.dumps(proof, sort_keys=True, allow_nan=False)
    entry["cache_provenance"] = proof
    return entry


def backfill_saved_model_metrics(
    result_df,
    csv_path,
    config,
    evaluation_df,
    evaluation_source_files,
    evaluation_attack_types,
    cache_dict,
    model_metric_cache=None,
    evaluation_data_cache=None,
    artifact_metadata_cache=None,
    *,
    _runtime,
):
    """
    Fill missing historical prediction-derived metrics through exact persisted-model inference.

    :param result_df: Canonical cache or final-result DataFrame.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param config: Runtime configuration dictionary.
    :param evaluation_df: Already-loaded production evaluation DataFrame.
    :param evaluation_source_files: Ordered files used to build the loaded evaluation population.
    :param evaluation_attack_types: Loaded combined-files attack scope, or None for separate files.
    :param cache_dict: Mutable production resume cache updated after each durable recovery.
    :param model_metric_cache: Shared successful and rejected outcomes keyed by production result identity.
    :param evaluation_data_cache: Shared lightweight historical test partitions.
    :param artifact_metadata_cache: Optional shared dataset-local metadata candidate cache.
    :return: Updated DataFrame and recovery outcome counts.
    """

    recovered_df = result_df.copy()  # Preserve caller-owned storage snapshot.
    metric_cache = (
        model_metric_cache if model_metric_cache is not None else {}
    )  # Share successful and rejected outcomes across repeated cache representations.
    population_cache = (
        evaluation_data_cache if evaluation_data_cache is not None else {}
    )  # Share exact lightweight test partitions.
    outcomes = {
        "recovered": 0,
        "no_compatible_model": 0,
        "fingerprint_rejected": 0,
        "evaluation_data_unavailable": 0,
    }  # Count maintenance outcomes without altering experiment rows.
    metric_fields = (  # Name canonical numeric metrics derived from predictions.
        "accuracy",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1_score",  # Keep established aggregates.
        "fpr",
        "fnr",
        "macro_f1_score",  # Include error rates and macro F1.
    )  # Finish recoverable numeric fields.
    pending_rows: list[tuple[Any, dict, tuple]] = []  # Collect incomplete rows.
    for row_index, row in recovered_df.iterrows():  # Identify incomplete rows before model discovery.
        row_entry = row.to_dict()  # Build mapping for established metric readers.
        numeric_missing = any(
            _runtime.resolve_result_metric_float(row_entry, field) is None for field in metric_fields
        )  # Gap.
        per_class_missing = not _runtime.per_class_f1_value_is_valid(
            row_entry.get("per_class_f1_scores")
        )  # Find missing F1.
        if numeric_missing or per_class_missing:  # Exclude already complete rows.
            result_identity = (
                str(Path(str(csv_path)).expanduser().resolve()),
                _runtime.parse_persisted_experiment_run_value(row_entry.get("experiment_run"), "experiment_run"),
                str(row_entry.get("experiment_id", "")),
                str(row_entry.get("classifier_type", "")),
                _runtime.build_cache_identity_from_row(row_entry),
            )  # Bind memoization to full persisted row and canonical resume identity.
            pending_rows.append((row_index, row_entry, result_identity))  # Retain only recovery-eligible rows.
    if not pending_rows:  # Avoid artifact discovery when every row is complete.
        return recovered_df, outcomes  # Return byte-stable content without model work.
    for position, (row_index, row_entry, result_identity) in enumerate(pending_rows, start=1):  # Visit each row once.
        progress = f"{position}/{len(pending_rows)}"  # Use the exact collection processed by this recovery pass.
        identity = _runtime.format_historical_model_recovery_identity(row_entry)  # Reuse the cached row identity.
        print(  # Identify each attempt before discovery or a cached skip.
            f"{_runtime.BackgroundColors.GREEN}[MODEL RECOVERY {progress}] "  # Include the current position.
            f"{identity} | Starting{_runtime.Style.RESET_ALL}"  # Include the exact experiment.
        )  # Emit the start event.
        cached_outcome = metric_cache.get(
            result_identity
        )  # Reuse success and deterministic rejection outcomes for this process.
        if (
            isinstance(cached_outcome, dict) and cached_outcome.get("status") != "recovered"
        ):  # Skip a known failure without repeated discovery, loading, prediction, or diagnostics.
            outcome_name = str(
                cached_outcome.get("outcome", "evaluation_data_unavailable")
            )  # Resolve the recorded outcome category.
            outcomes[outcome_name] = outcomes.get(outcome_name, 0) + 1  # Count reuse without another attempt.
            skip_reason = cached_outcome.get("reason", outcome_name)  # Reuse the stored rejection detail.
            _runtime.verbose_output(  # Report the memoized skip at its current position.
                f"{_runtime.BackgroundColors.YELLOW}[MODEL RECOVERY SKIPPED] {identity} | "  # Name the skip event.
                # Include position and reason.
                f"Progress: {progress} | Reason: {skip_reason}{_runtime.Style.RESET_ALL}",
                config=config,  # Preserve configured verbosity.
            )  # Emit the memoized skip.
            continue  # Leave the historical row unchanged.
        try:  # Keep one unavailable or mismatched model from blocking unrelated rows.
            if str(
                row_entry.get("experiment_mode", "")
            ).strip().lower() != "original_only" or _runtime.resolve_persisted_data_augmentation_enabled(
                row_entry.get("experiment_mode"),
                row_entry.get("augmentation_ratio"),
                row_entry.get("data_augmentation_enabled"),
            ):  # Require exact original-only evaluation semantics.
                raise RuntimeError(
                    "exact augmented historical evaluation population is not reproducible from classifier metadata"
                )  # Skip augmented rows without sampling guesses.
            if (
                str(row_entry.get("model_name", "")) == "LSTM"
            ):  # Require sequence evidence unavailable in schema version one.
                raise RuntimeError(
                    "exact LSTM sequence evaluation population is not proven by persisted metadata"
                )  # Skip approximate sequence reconstruction.
            recovered_metrics = (
                cached_outcome.get("metrics") if isinstance(cached_outcome, dict) else None
            )  # Reuse a prior successful inference for this exact result.
            if recovered_metrics is None:  # Load and predict only once per exact result identity.
                missing_metric_fields = [  # Name absent numeric metrics eligible for recovery.
                    field
                    for field in metric_fields  # Visit supported fields.
                    if _runtime.resolve_result_metric_float(row_entry, field) is None  # Select absent fields.
                ]  # Finish the missing field list.
                if not _runtime.per_class_f1_value_is_valid(row_entry.get("per_class_f1_scores")):  # Include absent F1.
                    missing_metric_fields.append("per_class_f1_scores")  # Name the recoverable structured metric.
                recovered_metrics = (
                    _runtime.recover_metrics_from_stacking_model(  # Pass logging context to one inference.
                        row_entry,
                        csv_path,
                        config,
                        None,
                        population_cache,  # Reuse exact row and population state.
                        evaluation_df,
                        evaluation_source_files,
                        evaluation_attack_types,  # Reuse loaded evaluation data.
                        progress,
                        missing_metric_fields,
                        artifact_metadata_cache,  # Name current position and gaps.
                    )
                )  # Finish the existing recovery call.
        except FileNotFoundError as exc:  # Distinguish absent exact compatible artifacts.
            outcomes["no_compatible_model"] += 1  # Count model unavailability.
            metric_cache[result_identity] = {
                "status": "skipped",
                "outcome": "no_compatible_model",
                "reason": str(exc),
            }  # Memoize deterministic absence for this process.
            _runtime.verbose_output(  # Emit the existing skip reason with its position.
                f"{_runtime.BackgroundColors.YELLOW}[MODEL RECOVERY SKIPPED] {identity} | "  # Name the skip event.
                f"Progress: {progress} | Reason: {exc}{_runtime.Style.RESET_ALL}",  # Include position and reason.
                config=config,  # Preserve configured verbosity.
            )  # Finish the skip event.
            continue  # Leave missing fields empty.
        except _runtime.ArtifactFingerprintMismatch as exc:  # Reject scientifically different predictions.
            outcomes["fingerprint_rejected"] += 1  # Count aggregate mismatches.
            metric_cache[result_identity] = {
                "status": "rejected",
                "outcome": "fingerprint_rejected",
                "reason": str(exc),
            }  # Memoize scientific rejection for this process.
            print(  # Emit the existing fingerprint rejection with its position.
                f"{_runtime.BackgroundColors.YELLOW}[MODEL RECOVERY REJECTED] {identity} | "  # Name the rejection.
                f"Progress: {progress} | Reason: {exc}{_runtime.Style.RESET_ALL}"  # Include position and reason.
            )  # Finish the rejection event.
            continue  # Preserve authoritative aggregates and empty fields.
        except RuntimeError as exc:  # Distinguish populations the metadata cannot prove.
            _exit_if_coordinator_memory_exhaustion()
            outcomes["evaluation_data_unavailable"] += 1  # Count exact reconstruction skips.
            metric_cache[result_identity] = {
                "status": "skipped",
                "outcome": "evaluation_data_unavailable",
                "reason": str(exc),
            }  # Memoize unreconstructible population for this process.
            _runtime.verbose_output(  # Emit the existing population skip with its position.
                f"{_runtime.BackgroundColors.YELLOW}[MODEL RECOVERY SKIPPED] {identity} | "  # Name the skip event.
                f"Progress: {progress} | Reason: {exc}{_runtime.Style.RESET_ALL}",  # Include position and reason.
                config=config,  # Preserve configured verbosity.
            )  # Finish the skip event.
            continue  # Leave row unchanged.
        except (
            Exception
        ) as exc:  # Treat integrity, preprocessing, or identity failures as rejection before persistence.
            _exit_if_coordinator_memory_exhaustion()
            outcomes["evaluation_data_unavailable"] += 1  # Count unprovable exact evaluation inputs.
            metric_cache[result_identity] = {
                "status": "rejected",
                "outcome": "evaluation_data_unavailable",
                "reason": str(exc),
            }  # Memoize deterministic integrity rejection for this process.
            print(  # Emit the existing integrity rejection with its position.
                f"{_runtime.BackgroundColors.YELLOW}[MODEL RECOVERY REJECTED] {identity} | "  # Name the rejection.
                f"Progress: {progress} | Reason: {exc}{_runtime.Style.RESET_ALL}"  # Include position and reason.
            )  # Finish the rejection event.
            continue  # Leave missing fields empty.
        metric_values, model_filename = recovered_metrics  # Unpack validated metrics and artifact.
        recovered_fields = []  # Record only fields added to this historical row.
        for field in metric_fields:  # Fill each missing canonical numeric metric from the same prediction.
            if _runtime.resolve_result_metric_float(row_entry, field) is None:  # Preserve every valid historical value.
                recovered_df.at[row_index, field] = metric_values[field]  # Store only the proven missing value.
                recovered_fields.append(field)  # Include this field in the recovery log.
        if not _runtime.per_class_f1_value_is_valid(
            row_entry.get("per_class_f1_scores")
        ):  # Fill only absent per-class JSON.
            if recovered_df["per_class_f1_scores"].dtype != "object":  # Permit deterministic JSON assignment.
                recovered_df["per_class_f1_scores"] = recovered_df["per_class_f1_scores"].astype(
                    "object"
                )  # Convert only when needed.
            recovered_df.at[row_index, "per_class_f1_scores"] = metric_values["per_class_f1_scores"]  # Store JSON.
            recovered_fields.append("per_class_f1_scores")  # Name the recovered field.
        if not _runtime.has_serialized_value(row_entry.get("exported_model_filename")):  # Fill absent provenance.
            if recovered_df["exported_model_filename"].dtype != "object":  # Prepare text storage.
                recovered_df["exported_model_filename"] = recovered_df["exported_model_filename"].astype(
                    "object"
                )  # Preserve string values without coercion.
            recovered_df.at[row_index, "exported_model_filename"] = (
                model_filename  # Reuse validated association without another search or prediction.
            )
        result_entry = _historical_cache_entry(recovered_df, row_index)  # Preserve historical provenance.
        with _runtime.report_historical_recovery_stage(
            row_entry, progress, "Cache persistence", config
        ):  # Trace writes.
            _runtime.persist_cache_result_entry(
                csv_path, result_entry, cache_dict, config=config
            )  # Commit before next model.
        print(  # Confirm this row's primary and backup write.
            f"{_runtime.BackgroundColors.GREEN}[MODEL RECOVERY CACHE PERSISTED] "  # Name the durable event.
            f"Progress: {progress} | "  # Include the current position.
            # Identify the experiment.
            f"{_runtime.format_historical_model_recovery_identity(row_entry)}{_runtime.Style.RESET_ALL}"
        )  # Emit the durable event.
        with _runtime.report_historical_recovery_stage(  # Trace optional final CSV publication.
            row_entry,
            progress,
            "Final-result synchronization",
            config,  # Bind the active result.
        ):  # Finish final-result scope.
            _runtime.synchronize_historical_recovery_to_final(
                csv_path, result_entry, config
            )  # Update matching final row.
        metric_cache[result_identity] = {"status": "recovered", "metrics": recovered_metrics}  # Memoize result.
        outcomes["recovered"] += 1  # Count one durably recovered historical row.
        print(  # Identify proven metric fields.
            f"{_runtime.BackgroundColors.GREEN}[MODEL METRICS RECOVERED] "  # Name the recovery event.
            f"Progress: {progress} | "  # Include the current position.
            f"{_runtime.format_historical_model_recovery_identity(row_entry)} | "  # Identify the experiment.
            f"Fields: {', '.join(recovered_fields)}{_runtime.Style.RESET_ALL}"  # Name populated fields.
        )  # Emit the recovery event.
        _runtime.verbose_output(  # Emit exact successful association with its position when verbose.
            f"{_runtime.BackgroundColors.GREEN}[MODEL RECOVERY SUCCEEDED] {identity} | "  # Name the completion event.
            # Include position and artifact.
            f"Progress: {progress} | Artifact: {model_filename}{_runtime.Style.RESET_ALL}",
            config=config,  # Preserve configured verbosity.
        )  # Finish the completion event.
    return recovered_df, outcomes  # Return existing atomic-persistence input and factual counts.


def recover_loaded_cache_model_metrics(
    csv_path,
    evaluation_df,
    evaluation_source_files,
    evaluation_attack_types,
    config,
    run_numbers=None,
    *,
    _runtime,
):
    """
    Recover incomplete loaded cache rows using one active evaluation population.

    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param evaluation_df: Already-loaded production evaluation DataFrame.
    :param evaluation_source_files: Ordered files used to build the active population.
    :param evaluation_attack_types: Combined-files attack scope, or None for separate files.
    :param config: Runtime configuration dictionary.
    :param run_numbers: Optional logical cache runs to maintain.
    :return: Latest recovered cache rows keyed by production resume identity.
    """

    selected_runs = (
        run_numbers if run_numbers is not None else [_runtime.get_current_experiment_run(config)]
    )  # Restrict maintenance to cache runs relevant to current execution.
    latest_cache: dict = {}  # Accumulate synchronized in-memory cache entries.
    for run_index in dict.fromkeys(int(value) for value in selected_runs):  # Visit each relevant logical run once.
        run_config = _runtime.build_experiment_run_config(
            config, run_index
        )  # Resolve run-specific paths and identity validation.
        cache_dict = _runtime.load_cache_results(
            csv_path, config=run_config, notify_discovery=False
        )  # Load authoritative primary/backup rows before selecting work.
        latest_cache.update(cache_dict)  # Keep caller-visible cache representation synchronized.
        if not cache_dict:  # Avoid snapshot reads and model work for empty caches.
            continue  # Move to the next relevant run.
        cache_path = _runtime.get_cache_file_path(csv_path, config=run_config)  # Resolve authoritative run cache path.
        with _runtime.cache_file_lock(
            cache_path, exclusive=False
        ):  # Hold a shared lock only while copying the normalized cache snapshot.
            result_df, _ = _runtime.read_validated_cache_file(
                cache_path, config=run_config, expected_experiment_run=run_index
            )  # Read the primary synchronized by load_cache_results.
        metric_fields = (  # Name canonical numeric prediction metrics.
            "accuracy",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1_score",  # Include existing aggregates.
            "fpr",
            "fnr",
            "macro_f1_score",  # Include error rates and macro F1.
        )  # Finish numeric metric fields.
        incomplete_mask = result_df.apply(  # Select incomplete rows before model discovery.
            lambda row: any(
                _runtime.resolve_result_metric_float(row, field) is None for field in metric_fields
            )  # Find gaps.
            or not _runtime.per_class_f1_value_is_valid(row.get("per_class_f1_scores")),  # Find absent per-class JSON.
            axis=1,  # Evaluate every historical row independently.
        )  # Finish incomplete-row mask.
        if not bool(
            incomplete_mask.any()
        ):  # Complete caches require no metadata scan, joblib load, split, or prediction.
            continue  # Move to the next relevant run.
        recovered_df, outcomes = (
            _runtime.backfill_saved_model_metrics(  # Persist each proven metric result before continuing.
                result_df,
                csv_path,
                run_config,
                evaluation_df,
                evaluation_source_files,  # Reuse loaded evaluation data.
                evaluation_attack_types,
                cache_dict,
                _runtime.HISTORICAL_MODEL_RECOVERY_OUTCOMES,  # Share cache state and outcomes.
                _runtime.HISTORICAL_EVALUATION_SPLITS,
                _runtime.HISTORICAL_MODEL_ARTIFACT_METADATA,  # Reuse proven population and metadata.
            )
        )  # Finish incremental metric recovery.
        latest_cache.update(cache_dict)  # Expose all durably recovered rows to the caller.
        filename_outcomes = {"recovered": 0, "no_exact_artifact": 0, "incompatible": 0, "ambiguous": 0}  # Count rows.
        for row_index in recovered_df.index[
            incomplete_mask
        ]:  # Restrict provenance maintenance to the same incomplete loaded rows.
            row_entry = recovered_df.loc[row_index].to_dict()  # Build the exact production identity input.
            provenance_identity = (
                str(Path(str(csv_path)).expanduser().resolve()),
                run_index,
                str(row_entry.get("experiment_id", "")),
                str(row_entry.get("classifier_type", "")),
                _runtime.build_cache_identity_from_row(row_entry),
            )  # Bind one provenance attempt to full persisted row and canonical resume identity.
            if (
                not _runtime.has_serialized_value(row_entry.get("exported_model_filename"))
                and provenance_identity not in _runtime.HISTORICAL_MODEL_PROVENANCE_ATTEMPTS
            ):  # Attempt unresolved metadata at most once per execution.
                _runtime.HISTORICAL_MODEL_PROVENANCE_ATTEMPTS.add(
                    provenance_identity
                )  # Record the attempt before filesystem discovery.
                pending_df, row_outcomes = (
                    _runtime.backfill_exported_model_filenames(  # Resolve this row's basename alone.
                        recovered_df.loc[[row_index]].copy(),
                        csv_path,
                        run_config,  # Pass one historical row.
                        _runtime.HISTORICAL_MODEL_ARTIFACT_METADATA,  # Reuse cached artifact metadata.
                    )
                )  # Finish metadata-only recovery.
                for outcome_name, count in row_outcomes.items():  # Accumulate metadata-only outcome counts.
                    filename_outcomes[outcome_name] += count  # Preserve established summary categories.
                proven_filename = pending_df.at[row_index, "exported_model_filename"]  # Read proven basename.
                if _runtime.has_serialized_value(proven_filename):  # Require proven basename.
                    if recovered_df["exported_model_filename"].dtype != "object":  # Convert column.
                        recovered_df["exported_model_filename"] = recovered_df[  # Preserve text dtype.
                            "exported_model_filename"
                        ].astype(
                            "object"
                        )  # Convert column.  # Finish dtype conversion.
                    recovered_df.at[row_index, "exported_model_filename"] = proven_filename  # Set basename.
                    result_entry = _historical_cache_entry(
                        recovered_df, row_index
                    )  # Filename evidence does not prove new inputs.
                    _runtime.persist_cache_result_entry(
                        csv_path, result_entry, cache_dict, config=run_config
                    )  # Commit row.
                    _runtime.synchronize_historical_recovery_to_final(
                        csv_path, result_entry, run_config
                    )  # Sync final row.
                    latest_cache[_runtime.build_cache_identity_from_row(result_entry)] = (
                        result_entry  # Expose durable value.
                    )
        persisted_count = outcomes["recovered"] + filename_outcomes["recovered"]  # Count writes.
        if persisted_count:  # Emit one concise summary per maintained run.
            print(
                f"{_runtime.BackgroundColors.GREEN}[MODEL RECOVERY] Updated"
                f" {_runtime.BackgroundColors.CYAN}{persisted_count}{_runtime.BackgroundColors.GREEN} loaded cache"
                f" row(s) for run {_runtime.BackgroundColors.CYAN}{run_index}{_runtime.BackgroundColors.GREEN}; metric"
                " recoveries:"
                f" {_runtime.BackgroundColors.CYAN}{outcomes['recovered']}{_runtime.BackgroundColors.GREEN}; filename"
                " recoveries:"
                f" {_runtime.BackgroundColors.CYAN}{filename_outcomes['recovered']}{_runtime.Style.RESET_ALL}"
            )  # Report cache-aware maintenance outcome.
    return latest_cache  # Return synchronized loaded rows without retaining model feature matrices.


def persist_best_result_artifacts(
    result_entry,
    y_true,
    y_pred,
    label_classes,
    cache_ref_file,
    config,
    *,
    _runtime,
):
    """
    Persist scientific evaluation artifacts for one new-best result.

    :param result_entry: Persisted result row containing metrics and identity.
    :param y_true: Exact true labels used by metric calculation.
    :param y_pred: Exact predictions used by metric calculation.
    :param label_classes: Original class names in fitted encoder order.
    :param cache_ref_file: Dataset reference used by existing cache placement.
    :param config: Active runtime configuration dictionary.
    :return: Final artifact directory path.
    """

    y_true_array = _runtime.np.asarray(y_true)  # Normalize exact evaluated true labels without changing values.
    y_pred_array = _runtime.np.asarray(y_pred)  # Normalize exact evaluated predictions without recomputation.
    class_names = [
        str(value) for value in _runtime.np.asarray(label_classes).tolist()
    ]  # Preserve fitted label-encoder ordering as readable names.
    encoded_labels = list(range(len(class_names)))  # Match LabelEncoder integer order used by evaluation.
    if (
        y_true_array.ndim != 1 or y_pred_array.ndim != 1 or len(y_true_array) != len(y_pred_array)
    ):  # Validate aligned one-dimensional evaluation vectors.
        raise ValueError(
            "New-best artifact labels and predictions must be aligned one-dimensional arrays"
        )  # Reject scientifically invalid artifact inputs.
    if not class_names:  # Reject missing class ordering.
        raise ValueError("New-best artifact class ordering is empty")  # Prevent uninterpretable matrices and reports.
    observed_labels = set(
        _runtime.np.unique(_runtime.np.concatenate((y_true_array, y_pred_array))).tolist()
    )  # Resolve all encoded values present in exact evaluation data.
    if not observed_labels.issubset(
        set(encoded_labels)
    ):  # Require every observed encoded value to map to a fitted class.
        raise ValueError(
            "New-best artifact labels lack mappings for encoded values:"
            f" {sorted(observed_labels - set(encoded_labels))}"
        )  # Surface incompatible label metadata.

    raw_matrix = _runtime.confusion_matrix(
        y_true_array, y_pred_array, labels=encoded_labels
    )  # Build raw matrix from exact evaluation vectors and fixed class order.
    normalized_matrix = _runtime.confusion_matrix(
        y_true_array, y_pred_array, labels=encoded_labels, normalize="true"
    )  # Normalize each true-class row using sklearn convention.
    report = _runtime.classification_report(
        y_true_array,
        y_pred_array,
        labels=encoded_labels,
        target_names=class_names,
        output_dict=True,
        zero_division=_runtime.cast(Any, 0),
    )  # Build complete report from exact evaluation vectors.
    cache_directory = Path(
        _runtime.get_cache_file_path(cache_ref_file, config=config)
    ).parent  # Reuse experiment run's existing Cache_Results directory.
    directory_name = _runtime.build_best_artifact_directory_name(
        result_entry
    )  # Resolve deterministic required directory identity.
    final_directory = cache_directory / directory_name  # Place bundle beside its authoritative run cache.
    _runtime.validate_output_path(
        str(cache_directory), str(final_directory.resolve())
    )  # Prevent runtime identity from escaping Cache_Results.
    temporary_directory = Path(
        _runtime.tempfile.mkdtemp(prefix=f".{directory_name}.", dir=str(cache_directory))
    )  # Stage complete bundle in same parent for atomic publication.
    artifact_identity = _runtime.normalize_metadata_for_json(
        {"directory_name": directory_name, "result": result_entry}
    )  # Preserve full persisted result identity for collision validation.

    try:  # Publish only a complete and internally consistent bundle.
        _runtime.write_confusion_matrix_artifact_files(
            temporary_directory, "", raw_matrix, normalized_matrix, class_names, normalized_float_format="%.12g"
        )  # Reuse matrix rendering while preserving established new-best filenames and CSV precision.
        report_frame = _runtime.pd.DataFrame(
            _runtime.cast(dict, report)
        ).transpose()  # Convert sklearn report mapping into tabular machine-readable form.
        report_frame["Hardware"] = result_entry.get("Hardware")
        report_frame.to_csv(
            temporary_directory / "classification_report.csv", index_label="label"
        )  # Persist per-class and aggregate report rows.
        with open(
            temporary_directory / "classification_report.json", "w", encoding="utf-8"
        ) as report_file:  # Open staged JSON report destination.
            _runtime.json.dump(
                _runtime.normalize_metadata_for_json(report), report_file, indent=2, sort_keys=True, allow_nan=False
            )  # Persist deterministic JSON report content.
        label_mapping = {
            "confusion_matrix_order": class_names,
            "classification_report_order": class_names,
            "encoded_to_class": [
                {"encoded_label": encoded_label, "class_label": class_name}
                for encoded_label, class_name in zip(encoded_labels, class_names)
            ],
        }  # Record exact matrix, report, and encoder ordering.
        with open(
            temporary_directory / "class_label_mapping.json", "w", encoding="utf-8"
        ) as mapping_file:  # Open staged label mapping destination.
            _runtime.json.dump(
                label_mapping, mapping_file, indent=2, sort_keys=True, allow_nan=False
            )  # Persist deterministic label interpretation metadata.
        metadata = {
            "artifact_identity": artifact_identity,
            "metrics": {
                field: result_entry.get(field)
                for field in (
                    "accuracy",
                    "weighted_precision",
                    "weighted_recall",
                    "weighted_f1_score",
                    "macro_f1_score",
                    "per_class_f1_scores",
                    "fpr",
                    "fnr",
                )
            },
            "experiment": {
                field: result_entry.get(field)
                for field in (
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
                    "data_augmentation_enabled",
                    "n_features",
                    "n_samples_train",
                    "n_samples_test",
                    "cv_method",
                    "hyperparameters",
                    "features_list",
                    "hpo_parameter_sources",
                )
            },
            "timings_seconds": {
                field: result_entry.get(field) for field in ("elapsed_time_s", *_runtime.PHASE_RUNTIME_COLUMNS)
            },
            "configuration": {
                "evaluation": {
                    field: config.get("evaluation", {}).get(field)
                    for field in ("random_state", "test_size", "cv_folds", "n_jobs", "feature_extraction_n_jobs")
                },
                "methods": config.get("stacking", {}).get("methods", {}),
            },
            "confusion_matrix_normalization": (
                "Each row is divided by its true-class support; zero-support rows remain zero."
            ),
            "class_labels_file": "class_label_mapping.json",
        }  # Store canonical metrics, identity, timing, and reproducibility configuration.
        with open(
            temporary_directory / "experiment_metrics_metadata.json", "w", encoding="utf-8"
        ) as metadata_file:  # Open staged experiment metadata destination.
            _runtime.json.dump(
                _runtime.normalize_metadata_for_json(metadata), metadata_file, indent=2, sort_keys=True, allow_nan=False
            )  # Persist deterministic metadata without invented values.
        if final_directory.exists():  # Avoid mixing or overwriting an existing deterministic bundle.
            metadata_path = (
                final_directory / "experiment_metrics_metadata.json"
            )  # Resolve existing bundle identity source.
            with open(metadata_path, "r", encoding="utf-8") as existing_file:  # Read existing identity before reuse.
                existing_metadata = _runtime.json.load(existing_file)  # Parse existing bundle metadata.
            if (
                existing_metadata.get("artifact_identity") != artifact_identity
            ):  # Detect rounded-name collision or incomplete foreign content.
                raise FileExistsError(
                    f"Best-result artifact directory identity collision: {final_directory}"
                )  # Preserve both scientific results without mixing files.
            _runtime.shutil.rmtree(
                temporary_directory
            )  # Remove redundant owned staging directory after exact identity match.
            return str(final_directory)  # Reuse already complete identical bundle deterministically.
        _runtime.os.replace(
            temporary_directory, final_directory
        )  # Publish complete staged directory atomically within Cache_Results.
        _runtime.sync_cache_parent_directory(str(final_directory))  # Synchronize new directory entry where supported.
        return str(final_directory)  # Return published bundle path.
    finally:  # Remove only this call's unpublished staging directory.
        if temporary_directory.exists():  # Avoid touching successfully published final directory.
            _runtime.shutil.rmtree(temporary_directory)  # Delete incomplete or redundant owned staging files.


def persist_per_run_confusion_matrix_counts(
    result_entry,
    raw_matrix,
    class_names,
    cache_directory,
    *,
    _runtime,
):
    """
    Atomically publish one experiment's four per-run confusion-matrix artifacts.

    :param result_entry: Persisted result row containing authoritative experiment identity.
    :param raw_matrix: Exact raw confusion-matrix counts in validated class order.
    :param class_names: Readable class labels in validated order.
    :param cache_directory: Existing Cache_Results directory associated with result storage.
    :return: Deterministic filename prefix of the published artifact set.
    """

    run_index = _runtime.parse_persisted_experiment_run_value(
        result_entry.get("experiment_run"), "confusion-matrix experiment_run"
    )  # Use authoritative persisted run metadata.
    safe_class_names = [
        str(class_name) for class_name in class_names
    ]  # Preserve validated label order as readable CSV and PNG text.
    matrix = _runtime.np.asarray(raw_matrix)  # Normalize exact count evidence without changing its values.
    if (
        matrix.ndim != 2
        or matrix.shape != (len(safe_class_names), len(safe_class_names))
        or not safe_class_names
        or len(set(safe_class_names)) != len(safe_class_names)
    ):  # Require one square uniquely labeled matrix.
        raise ValueError("Confusion matrix shape or class ordering is invalid")  # Reject uninterpretable evidence.
    if (
        not _runtime.np.isfinite(matrix).all()
        or (matrix < 0).any()
        or not _runtime.np.equal(matrix, _runtime.np.floor(matrix)).all()
    ):  # Require nonnegative exact counts.
        raise ValueError("Raw confusion matrix contains invalid counts")  # Reject normalized or corrupted evidence.
    integer_matrix = matrix.astype(_runtime.np.int64)  # Persist count values as integers.
    supports = integer_matrix.sum(axis=1, keepdims=True)  # Compute each true-class normalization denominator.
    normalized_matrix = _runtime.np.divide(
        integer_matrix.astype(float),
        supports,
        out=_runtime.np.zeros_like(integer_matrix, dtype=float),
        where=supports != 0,
    )  # Match sklearn normalize="true" including zero-support rows.
    resolved_cache_directory = cache_directory.resolve()  # Normalize the authoritative Cache_Results location.
    resolved_cache_directory.mkdir(parents=True, exist_ok=True)  # Preserve existing cache path creation behavior.
    legacy_directory = resolved_cache_directory / f"Run-{run_index}"  # Locate the legacy directory.
    run_directory = resolved_cache_directory / f"Run-{run_index}-Confusion-Matrix"  # Locate the canonical directory.
    _runtime.validate_output_path(
        str(resolved_cache_directory), str(run_directory.resolve())
    )  # Prevent structured run metadata from escaping Cache_Results.
    filename_prefix = _runtime.build_confusion_matrix_artifact_prefix(
        result_entry
    )  # Build readable complete experiment identity.
    lock_path = (
        resolved_cache_directory / ".confusion_matrix_artifacts.lock"
    )  # Coordinate publication across workers and program instances.
    lock_file = _runtime.acquire_stacking_artifact_lock(
        str(lock_path), exclusive=True
    )  # Serialize validation and four-file publication.
    temporary_directory = None  # Track only this call's staging directory.
    try:  # Reuse exact existing artifacts or replace one incomplete set transactionally.
        if run_directory.is_symlink():  # Reject canonical links that could redirect artifact writes.
            raise ValueError(f"Confusion-matrix directory is a symlink: {run_directory}")  # Reject redirected writes.
        if (  # Migrate only an unambiguous legacy directory.
            legacy_directory.is_dir()  # Require a real legacy directory.
            and not legacy_directory.is_symlink()  # Reject symlinked legacy paths.
            and not run_directory.exists()  # Preserve existing canonical paths.
        ):  # Finish the safe migration condition.
            legacy_directory.rename(run_directory)  # Preserve all historical artifacts under the canonical name.
            _runtime.sync_cache_parent_directory(
                str(run_directory)
            )  # Synchronize the directory rename where supported.
            print(  # Log the completed legacy-directory migration.
                f"{_runtime.BackgroundColors.GREEN}[CONFUSION MATRIX MIGRATION] "  # Format the migration label.
                f"{legacy_directory} to {run_directory}{_runtime.Style.RESET_ALL}"  # Name both directories.
            )  # Emit the migration message.
        run_directory.mkdir(parents=True, exist_ok=True)  # Create only the canonical per-run directory when absent.
        if _runtime.confusion_matrix_artifact_set_is_current(
            run_directory, filename_prefix, integer_matrix, normalized_matrix, safe_class_names
        ):  # Avoid duplicate rendering and writes.
            return filename_prefix  # Return stable identity for an already complete exact set.
        temporary_directory = Path(
            _runtime.tempfile.mkdtemp(prefix=f".{filename_prefix}.", dir=str(run_directory))
        )  # Stage all four files on the destination filesystem.
        staged_paths = _runtime.write_confusion_matrix_artifact_files(
            temporary_directory, f"{filename_prefix}-", integer_matrix, normalized_matrix, safe_class_names
        )  # Fully generate the set before publishing any final name.
        final_paths = [
            run_directory / staged_path.name for staged_path in staged_paths
        ]  # Resolve only this deterministic experiment's four destinations.
        for final_path in final_paths:  # Remove stale members so interruption cannot leave a mixed four-file set.
            if final_path.is_file():  # Limit replacement cleanup to an existing owned artifact filename.
                final_path.unlink()  # Remove the stale member immediately before atomic per-file publication.
        for staged_path in staged_paths:  # Publish only after every staged file succeeded.
            _runtime.os.replace(
                staged_path, run_directory / staged_path.name
            )  # Atomically replace each corresponding final artifact.
        _runtime.sync_cache_parent_directory(
            str(run_directory / staged_paths[-1].name)
        )  # Synchronize the completed run-directory publication metadata.
        return filename_prefix  # Return the stable experiment artifact identity.
    finally:  # Release synchronization and remove unpublished staging content.
        if (
            temporary_directory is not None and temporary_directory.exists()
        ):  # Remove only this call's staging directory.
            _runtime.shutil.rmtree(temporary_directory)  # Delete incomplete or consumed staged files.
        lock_file.close()  # Release the process-safe Cache_Results artifact lock.


def persist_per_run_confusion_matrix_artifacts(
    result_entry,
    y_true,
    y_pred,
    label_classes,
    cache_ref_file,
    config,
    *,
    _runtime,
):
    """
    Persist per-run confusion matrices from one already evaluated prediction vector.

    :param result_entry: Persisted result row containing authoritative experiment identity.
    :param y_true: Exact true labels used by metric calculation.
    :param y_pred: Exact predictions already generated by the experiment.
    :param label_classes: Original class names in fitted encoder order, or None for explicit encoded labels.
    :param cache_ref_file: Dataset reference used by existing cache placement.
    :param config: Active runtime configuration dictionary.
    :return: Deterministic filename prefix of the published artifact set.
    """

    y_true_array = _runtime.np.asarray(y_true)  # Normalize exact evaluated labels without recomputation.
    y_pred_array = _runtime.np.asarray(y_pred)  # Normalize exact predictions without invoking the model.
    if (
        y_true_array.ndim != 1
        or y_pred_array.ndim != 1
        or len(y_true_array) != len(y_pred_array)
        or len(y_true_array) == 0
    ):  # Require aligned nonempty evaluation vectors.
        raise ValueError(
            "Confusion-matrix labels and predictions must be aligned nonempty one-dimensional arrays"
        )  # Reject scientifically invalid inputs.
    if label_classes is not None:  # Prefer the fitted encoder's validated mapping when available.
        class_names = [
            str(value) for value in _runtime.np.asarray(label_classes).tolist()
        ]  # Preserve original label order.
        labels = list(range(len(class_names)))  # Match fitted LabelEncoder integer semantics.
        observed_labels = set(
            _runtime.np.unique(_runtime.np.concatenate((y_true_array, y_pred_array))).tolist()
        )  # Resolve encoded values actually evaluated.
        if not class_names or not observed_labels.issubset(
            set(labels)
        ):  # Require every encoded value to have an original-label mapping.
            raise ValueError(
                "Confusion-matrix labels are incompatible with fitted encoder classes"
            )  # Refuse guessed decoding.
    else:  # Preserve exact encoded labels when no validated original mapping exists.
        labels = _runtime.np.unique(
            _runtime.np.concatenate((y_true_array, y_pred_array))
        ).tolist()  # Use deterministic numeric or lexical encoded-value order.
        class_names = [str(value) for value in labels]  # Expose evaluated encoded labels explicitly.
    raw_matrix = _runtime.confusion_matrix(
        y_true_array, y_pred_array, labels=labels
    )  # Compute exact counts from the same vectors used for metrics.
    run_index = _runtime.parse_persisted_experiment_run_value(
        result_entry.get("experiment_run"), "confusion-matrix experiment_run"
    )  # Resolve authoritative artifact run placement.
    cache_directory = Path(
        _runtime.get_cache_file_path(cache_ref_file, config=config, experiment_run=run_index)
    ).parent  # Reuse configured combined, separate, and alternate cache placement.
    return _runtime.persist_per_run_confusion_matrix_counts(
        result_entry, raw_matrix, class_names, cache_directory
    )  # Publish the four-file set without another prediction.
