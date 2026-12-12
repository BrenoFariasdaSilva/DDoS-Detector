"""Model retention implementation for stacking.

The structural runtime interface lists only the collaborators used by this
domain. The entry point remains their owner; lookups stay live so callbacks,
mutable process state, and tests retain their existing semantics.
"""

from collections.abc import Callable
from typing import Any, Protocol
from utils.stacking.artifact_inputs import describe_synthetic_source


class ModelRetentionRuntime(Protocol):
    """Structural contract for live domain collaborators."""

    Path: Any
    __file__: Any
    acquire_stacking_artifact_lock: Callable[..., Any]
    build_cache_identity_from_row: Callable[..., Any]
    build_confusion_matrix_artifact_prefix: Callable[..., Any]
    build_filename_safe_dataset_identity: Callable[..., Any]
    completed_classifier_requires_retention: Callable[..., Any]
    confusion_matrix_artifact_set_is_current: Callable[..., Any]
    copy: Any
    discover_result_storage_files: Callable[..., Any]
    extract_stacking_model_artifact_context: Callable[..., Any]
    fcntl: Any
    get_cache_backup_path: Callable[..., Any]
    get_cache_file_path: Callable[..., Any]
    get_stacking_output_dir: Callable[..., Any]
    get_stacking_results_file_path: Callable[..., Any]
    hashlib: Any
    json: Any
    load_confusion_matrix_recovery: Callable[..., Any]
    load_exact_artifact_json: Callable[..., Any]
    load_validated_confusion_matrix_counts: Callable[..., Any]
    math: Any
    normalize_artifact_identity_value: Callable[..., Any]
    normalize_metadata_for_json: Callable[..., Any]
    np: Any
    os: Any
    parse_historical_feature_names: Callable[..., Any]
    parse_persisted_experiment_run_value: Callable[..., Any]
    pd: Any
    read_validated_cache_file: Callable[..., Any]
    read_validated_final_results_file: Callable[..., Any]
    resolve_canonical_dataset_identity: Callable[..., Any]
    resolve_result_metric_float: Callable[..., Any]
    resolve_stacking_model_artifact_paths: Callable[..., Any]
    stacking_model_artifact_pair_is_valid: Callable[..., Any]
    stacking_model_context_matches_result: Callable[..., Any]
    sync_cache_parent_directory: Callable[..., Any]
    validate_cache_result_payload: Callable[..., Any]
    validate_recovered_aggregate_fingerprint: Callable[..., Any]
    validate_retirement_context: Callable[..., Any]
    validate_retirement_matrix_evidence: Callable[..., Any]
    write_stacking_pca_artifact_atomically: Callable[..., Any]


def acquire_model_retention_session_lock(
    exclusive,
    *,
    _runtime: ModelRetentionRuntime,
):
    """Coordinate maintenance with updated top-level runs in this checkout.

    An exclusive maintenance lock is deliberately nonblocking. Older versions,
    direct library callers and external model readers must be stopped manually.
    Do not remove the lock file: that would split flock coordination.
    """
    lock_path = _runtime.Path(_runtime.__file__).resolve().parent / "Logs" / ".stacking-model-retention.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = open(lock_path, "a+", encoding="utf-8")
    try:
        _runtime.fcntl.flock(
            lock.fileno(), (_runtime.fcntl.LOCK_EX if exclusive else _runtime.fcntl.LOCK_SH) | _runtime.fcntl.LOCK_NB
        )
        return lock
    except BaseException:
        lock.close()
        raise


def validate_retirement_matrix_evidence(
    row,
    cache_directory,
    class_names,
    *,
    _runtime: ModelRetentionRuntime,
):
    """Require all four artifacts and an exact count-derived metric fingerprint."""
    run = _runtime.parse_persisted_experiment_run_value(row.get("experiment_run"))
    directory = cache_directory / f"Run-{run}-Confusion-Matrix"
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("canonical per-run confusion-matrix directory unavailable")
    prefix = _runtime.build_confusion_matrix_artifact_prefix(row)
    paths = [
        directory / f"{prefix}-{suffix}"
        for suffix in (
            "confusion_matrix_raw.csv",
            "confusion_matrix_raw.png",
            "confusion_matrix_normalized_true.csv",
            "confusion_matrix_normalized_true.png",
        )
    ]
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("complete non-symlink confusion-matrix artifact set required")
    counts = _runtime.load_validated_confusion_matrix_counts(paths[0], class_names)
    if int(counts.sum()) != row.get("n_samples_test"):
        raise ValueError("confusion-matrix sample count differs from the saved result")
    support = counts.sum(axis=1, keepdims=True)
    normalized = _runtime.np.divide(
        counts.astype(float), support, out=_runtime.np.zeros_like(counts, dtype=float), where=support != 0
    )
    if not _runtime.confusion_matrix_artifact_set_is_current(directory, prefix, counts, normalized, class_names):
        raise ValueError("confusion-matrix artifacts are incomplete or inconsistent")
    macro, per_class, fingerprint = _runtime.load_confusion_matrix_recovery(paths[0], class_names)
    _runtime.validate_recovered_aggregate_fingerprint(row, fingerprint)
    saved_macro = _runtime.resolve_result_metric_float(row, "macro_f1_score")
    if saved_macro is None or not _runtime.math.isclose(saved_macro, macro, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("macro F1 is missing or inconsistent")
    saved_per_class = _runtime.normalize_artifact_identity_value(row.get("per_class_f1_scores"))
    derived_per_class = _runtime.json.loads(per_class)
    if not isinstance(saved_per_class, list) or len(saved_per_class) != len(derived_per_class):
        raise ValueError("per-class F1 is missing or inconsistent")
    for saved, derived in zip(saved_per_class, derived_per_class):
        if (
            not isinstance(saved, dict)
            or str(saved.get("class_label")) != str(derived["class_label"])
            or not _runtime.math.isclose(
                float(saved["f1_score"]), float(derived["f1_score"]), rel_tol=1e-12, abs_tol=1e-12
            )
        ):
            raise ValueError("per-class F1 is inconsistent")


def validate_retirement_context(
    row,
    reference,
    metadata,
    config,
    *,
    _runtime: ModelRetentionRuntime,
):
    """Prove exact row-to-artifact identity without deserializing a fitted model."""
    context = _runtime.extract_stacking_model_artifact_context(metadata)
    mode = row.get("experiment_mode")
    feature_slot = f"{row['feature_set']} - {row['hyperparameter_mode']}"
    if mode == "original_only":
        if not _runtime.stacking_model_context_matches_result(row, reference, metadata, context):
            raise ValueError("original classifier provenance does not match the result")
    elif mode == "original_training_augmented_training":
        ratio = float(row["augmentation_ratio"])
        if not _runtime.math.isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError("invalid augmentation ratio")
        feature_slot += f" - TrainAugmented@{int(ratio * 100)}%"
        if context.get("artifact_type") == "stacking_augmented_training_classifier":
            # Worker artifacts hash additional synthetic and split provenance.
            for key in ("experiment_mode", "augmentation_ratio", "synthetic_source_files", "original_split_identity"):
                context[key] = metadata[key]
            if "synthetic_identity_version" in metadata:
                if metadata["synthetic_identity_version"] != 1:
                    raise ValueError("unsupported synthetic population identity")
                context["synthetic_identity_version"] = metadata["synthetic_identity_version"]
                context["augmentation_policy"] = metadata["augmentation_policy"]
                for key in ("synthetic_selection_sha256", "synthetic_rows"):
                    if key in metadata:
                        context[key] = metadata[key]
            if (
                context["experiment_mode"] != mode
                or context["augmentation_ratio"] != ratio
                or context["training_data"] != "original_training_plus_synthetic"
                or not context["synthetic_source_files"]
                or not context["original_split_identity"]
            ):
                raise ValueError("worker augmented provenance is incomplete or differs")
            if context["feature_set"] != feature_slot.rsplit(" - TrainAugmented@", 1)[0]:
                raise ValueError("worker feature identity differs")
        elif (
            context.get("artifact_type") == "stacking_original_trained_classifier"
            and context.get("training_data") == "original_only"
        ):
            # The supplied sequential implementation uses a legacy baseline-shaped
            # context with a ratio suffix. Require that exact historical convention.
            if context.get("feature_set") != feature_slot:
                raise ValueError("sequential augmented feature/ratio identity differs")
        else:
            raise ValueError("unknown augmented classifier artifact format")
        hp = {"Default Hyperparameters": "default", "Optimized Hyperparameters": "optimized"}.get(
            row["hyperparameter_mode"]
        )
        params = _runtime.normalize_artifact_identity_value(row.get("hyperparameters"))
        if not isinstance(params, dict):
            raise ValueError("missing effective model parameters")
        params = dict(params)
        params.pop("effective_training_configuration", None)
        if (
            context.get("schema_version") != 1
            or context.get("dataset_path") != str(_runtime.Path(reference).resolve())
            or context.get("execution_mode") != row.get("execution_mode")
            or context.get("experiment_run") != row.get("experiment_run")
            or context.get("model_name") != row.get("model_name")
            or context.get("model_class", "").rsplit(".", 1)[-1] != row.get("model")
            or context.get("hyperparameter_mode") != hp
            or hp is None
            or context.get("model_params") != _runtime.normalize_metadata_for_json(params)
            or context.get("model_feature_names") != _runtime.parse_historical_feature_names(row)
            or context.get("attack_types")
            != _runtime.normalize_artifact_identity_value(row.get("attack_types_combined"))
        ):
            raise ValueError("augmented classifier provenance does not match the result")
        if row.get("execution_mode") not in ("combined_files", "separate_files"):
            raise ValueError("unsupported execution mode")
        if row.get("classifier_type") != (
            "Stacking" if row.get("model_name") == "StackingClassifier" else "Individual"
        ):
            raise ValueError("classifier type differs")
        if len(context["model_feature_names"]) != row.get("n_features"):
            raise ValueError("model feature count differs")
        combined = row.get("execution_mode") == "combined_files"
        source_entries = context.get("source_files")
        if not isinstance(source_entries, list) or not source_entries:
            raise ValueError("missing original source provenance")
        for index, source in enumerate(source_entries):
            source_path = _runtime.Path(source["path"]).resolve(strict=True)
            stat = source_path.stat()
            if (
                source.get("index") != index
                or not source_path.is_file()
                or source.get("size") != stat.st_size
                or source.get("mtime_ns") != stat.st_mtime_ns
            ):
                raise ValueError("original source provenance differs")
            resolved_reference = _runtime.Path(reference).resolve()
            if (combined and resolved_reference not in source_path.parents) or (
                not combined and (len(source_entries) != 1 or source_path != resolved_reference)
            ):
                raise ValueError("source path differs from the dataset reference")
        for source in context.get("synthetic_source_files", []):
            source_path = _runtime.Path(source["path"]).resolve(strict=True)
            if context.get("synthetic_identity_version") == 1:
                if describe_synthetic_source(source_path) != source:
                    raise ValueError("synthetic population identity differs")
                continue
            stat = source_path.stat()
            if (
                not source_path.is_file()
                or source.get("size") != stat.st_size
                or source.get("mtime_ns") != stat.st_mtime_ns
            ):
                raise ValueError("synthetic source provenance differs")
        expected_source = f"TrainingAugmented@{int(ratio * 100)}%" + ("_CombinedFiles" if combined else "")
        if (
            row.get("dataset") != _runtime.resolve_canonical_dataset_identity(reference, combined)
            or row.get("data_source") != expected_source
            or not row.get("data_augmentation_enabled")
        ):
            raise ValueError("augmented result identity differs")
    else:
        raise ValueError("legacy or unsupported experiment may still share a model")
    digest = _runtime.hashlib.sha256(
        _runtime.json.dumps(context, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    if metadata.get("artifact_identity") != digest:
        raise ValueError("artifact context digest differs")
    dataset_name = (
        _runtime.build_filename_safe_dataset_identity(_runtime.resolve_canonical_dataset_identity(reference, True))
        if row["execution_mode"] == "combined_files"
        else _runtime.os.path.basename(_runtime.os.path.dirname(reference))
    )
    paths = _runtime.resolve_stacking_model_artifact_paths(
        dataset_name, reference, row["model_name"], feature_slot, context, config
    )
    if _runtime.Path(paths["model_path"]).name != row.get("exported_model_filename") or metadata.get(
        "model_artifact"
    ) != row.get("exported_model_filename"):
        raise ValueError("model basename does not match the exact deterministic identity")
    return context, paths


def prune_completed_classifier_models(
    reference,
    config,
    *,
    apply,
    _runtime: ModelRetentionRuntime,
):
    """Offline, explicit, fail-closed pruning of previously exported binaries.

    Caller must hold the exclusive session lock and stop older/other readers.
    Only uniquely linked, fully evaluated models with matching primary/backup
    rows and validated confusion matrices qualify. Preserve original metadata
    under a retired name and keep every CSV, backup, PCA and AutoML artifact.
    """
    if _runtime.completed_classifier_requires_retention(config, "original_only"):
        raise ValueError(
            "Pruning requires model retention, historical recovery, skip-train and explainability to be disabled"
        )
    reference_path = _runtime.Path(reference).expanduser()
    resolved_reference = reference_path.resolve(strict=True)
    reference = str(
        reference_path.absolute()
    )  # Preserve cache identity's lexical path convention; provenance checks resolve separately.
    if not (resolved_reference.is_dir() or resolved_reference.is_file()):
        raise ValueError("Pruning requires a dataset directory or source file")
    from utils.stacking.statistics_cache import discover_logical_cache_runs, parse_logical_run_filename

    first_run_path = _runtime.Path(_runtime.get_cache_file_path(reference, config=config, experiment_run=1))
    cache_directory = first_run_path.parent
    if cache_directory.is_symlink():
        raise ValueError("Refusing symlinked cache directory")
    first_run = parse_logical_run_filename(first_run_path.name)
    assert first_run is not None
    discovered = [
        (path, record["run"])
        for record in discover_logical_cache_runs(cache_directory)
        if record["family"] == first_run[0]
        for path in (record["primary"], _runtime.Path(f"{record['primary']}.bak"))
        if path.is_file() or path.is_symlink()
    ]
    run_numbers = sorted({run for _, run in discovered})
    summary = {"eligible": 0, "deleted": 0, "bytes": 0, "retained": 0}
    # Include every discovered primary and backup reference in the ambiguity
    # index. If any snapshot cannot be parsed, do not delete anything.
    all_references: dict[str, set[tuple[int, tuple]]] = {}
    verified_rows = []
    snapshots = {}
    for path, run in discovered:
        if path.is_symlink():
            raise ValueError(f"Refusing symlinked result storage: {path}")
        frame, rows = _runtime.read_validated_cache_file(str(path), config=config, expected_experiment_run=run)
        if frame.attrs["cache_source_counts"]["read"] != len(rows):
            raise ValueError(f"Refusing ambiguous duplicate cache rows: {path}")
        snapshots[str(path)] = rows
        for key, row in rows.items():
            filename = row.get("exported_model_filename")
            if isinstance(filename, str) and filename:
                all_references.setdefault(filename, set()).add((run, key))
    # The final CSV family can contain a legacy shared-model reference absent
    # from current cache snapshots. Treat those references as consumers too.
    final_config = _runtime.copy.deepcopy(config)
    if _runtime.Path(reference).is_dir():
        final_config.setdefault("stacking", {})["results_filename"] = final_config.get("stacking", {}).get(
            "combined_files_results_filename", "Stacking_Classifiers_CombinedFiles_Results.csv"
        )
    final_legacy = _runtime.get_stacking_results_file_path(
        reference, config=final_config, experiment_run=1, legacy=True
    )
    for final_path, run, _ in _runtime.discover_result_storage_files(str(final_legacy)):
        if final_path.is_symlink():
            raise ValueError(f"Refusing symlinked final result storage: {final_path}")
        frame = _runtime.read_validated_final_results_file(
            str(final_path), config=final_config, expected_experiment_run=run
        )
        if len(_runtime.pd.read_csv(final_path)) != len(frame):
            raise ValueError(f"Refusing ambiguous duplicate final result rows: {final_path}")
        for _, final_row in frame.iterrows():
            filename = final_row.get("exported_model_filename")
            if isinstance(filename, str) and filename:
                key = _runtime.build_cache_identity_from_row(final_row)
                all_references.setdefault(filename, set()).add((run, key))
    for run in run_numbers:
        cache_path = _runtime.get_cache_file_path(reference, config=config, experiment_run=run)
        primary, backup = snapshots.get(cache_path), snapshots.get(_runtime.get_cache_backup_path(cache_path))
        if primary is None or backup is None:
            print(f"[MODEL PRUNE] Run {run}: retained; matching primary and backup are required.")
            continue
        for key, row in primary.items():
            if row == backup.get(key) and isinstance(row.get("exported_model_filename"), str):
                verified_rows.append((run, key, row))
    root = _runtime.Path(_runtime.get_stacking_output_dir(reference, config)) / "Models"
    if root.is_symlink():
        raise ValueError("Refusing symlinked Models directory")
    seen = set()
    for run, key, row in verified_rows:
        filename = row["exported_model_filename"]
        if filename in seen:
            continue
        seen.add(filename)
        try:
            if (
                _runtime.Path(filename).name != filename
                or not filename.endswith("_model.joblib")
                or all_references.get(filename) != {(run, key)}
            ):
                raise ValueError("unsafe basename or shared/ambiguous result reference")
            _runtime.validate_cache_result_payload(row, config=config)
            candidates = (
                [
                    directory / filename
                    for directory in root.iterdir()
                    if directory.is_dir() and (directory / filename).exists()
                ]
                if root.is_dir()
                else []
            )
            if len(candidates) != 1:
                raise ValueError("no unique existing classifier binary")
            model_path = candidates[0]
            metadata_path = model_path.with_name(filename[: -len("_model.joblib")] + "_meta.json")
            retired_path = metadata_path.with_suffix(".retired.json")
            if (
                model_path.parent.is_symlink()
                or model_path.is_symlink()
                or metadata_path.is_symlink()
                or not model_path.is_file()
                or not metadata_path.is_file()
                or retired_path.is_symlink()
            ):
                raise ValueError("unsafe, incomplete or already retired artifact pair")
            # A model writer or loader also uses this exact directory lock.
            with _runtime.acquire_stacking_artifact_lock(str(model_path.parent / ".artifacts.lock"), exclusive=True):
                pending_path = model_path.parent / f".{filename}.pending.json"
                if pending_path.exists() or pending_path.is_symlink():
                    raise ValueError("unresolved model export transaction")
                metadata = _runtime.load_exact_artifact_json(metadata_path)
                if retired_path.exists() and (
                    not retired_path.is_file() or _runtime.load_exact_artifact_json(retired_path) != metadata
                ):
                    raise ValueError("existing retirement receipt differs from the current artifact")
                context, paths = _runtime.validate_retirement_context(row, reference, metadata, config)
                if (
                    _runtime.Path(paths["model_path"]) != model_path.resolve()
                    or _runtime.Path(paths["metadata_path"]) != metadata_path.resolve()
                ):
                    raise ValueError("artifact is outside its exact expected directory")
                class_names = [str(label) for label in context["label_classes"]]
                _runtime.validate_retirement_matrix_evidence(row, cache_directory, class_names)
                if not _runtime.stacking_model_artifact_pair_is_valid(paths, context):
                    raise ValueError("model/metadata size or SHA-256 validation failed")
                size = model_path.stat().st_size
                summary["eligible"] += 1
                if apply:
                    # Keep a small immutable provenance record. Publish it first;
                    # interruption cannot erase both model and metadata evidence.
                    if not retired_path.exists():
                        _runtime.write_stacking_pca_artifact_atomically(metadata, str(retired_path), "json")
                    _runtime.sync_cache_parent_directory(str(retired_path))
                    model_path.unlink()
                    _runtime.sync_cache_parent_directory(str(model_path))
                    summary["deleted"] += 1
                    summary["bytes"] += size
                    metadata_path.unlink()
                    _runtime.sync_cache_parent_directory(str(metadata_path))
                else:
                    summary["bytes"] += size
                print(f"[MODEL PRUNE] {'Deleted' if apply else 'Would delete'} {model_path} ({size / 1024**3:.3f} GiB)")
        except Exception as exc:
            summary["retained"] += 1
            print(f"[MODEL PRUNE] Not fully retired: {filename}: {exc}")
    print(
        f"[MODEL PRUNE] {'APPLY' if apply else 'PREVIEW'} | {summary['eligible']} eligible | {summary['deleted']}"
        f" deleted | {summary['bytes'] / 1024**3:.3f} GiB {'released logically' if apply else 'eligible'} |"
        f" {summary['retained']} candidate(s) not fully retired"
    )
    return summary


def completed_classifier_requires_retention(
    config: dict, experiment_mode: str, *, requires_model_artifact: bool = False
) -> bool:
    """Fail closed for unknown modes or configured fitted-model consumers.

    The current grid fits each augmented ratio independently. Legacy augmented
    testing and explicit artifact reconstruction retain their required models.
    AutoML's separate best-model export is deliberately outside this policy.
    """
    stacking_cfg = config.get("stacking", {})
    return (
        experiment_mode not in {"original_only", "original_training_augmented_training"}
        or requires_model_artifact
        or stacking_cfg.get("keep_trained_models", False) is not False
        or stacking_cfg.get("model_recovery", False)
        or config.get("execution", {}).get("skip_train_if_model_exists", False)
        or (experiment_mode == "original_only" and config.get("explainability", {}).get("enabled", False))
    )
