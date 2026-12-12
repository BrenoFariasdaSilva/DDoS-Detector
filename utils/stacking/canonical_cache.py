"""One legacy CSV cache, matched by saved scientific configuration."""

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import re


def digest(value):
    """Hash a canonical JSON value without machine or execution bookkeeping."""
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def canonical_config(config):
    """Keep configured cache roots while removing known artifact-only namespaces."""
    settings = config.get("stacking", {})
    directory = Path(settings.get("_canonical_results_dir", settings.get("results_dir", "Stacking")))
    while directory.name.startswith(("Synthetic-v1-", "HPO-v1-", "HPO-legacy-")):
        directory = directory.parent
    return {**config, "stacking": {**settings, "results_dir": str(directory)}}


def cache_path(reference, config, runtime, *, legacy=False, experiment_run=None):
    """Resolve the canonical filename without creating directories or lock files."""
    config = canonical_config(config)
    settings = config.get("stacking", {})
    prefix = settings.get("cache_prefix", "CACHE_")
    if runtime.resolve_path_represents_directory(str(reference)):
        name = runtime.build_filename_safe_dataset_identity(
            runtime.resolve_canonical_dataset_identity(str(reference), True)
        )
        prefix = prefix.rstrip("_-") + "-"
    else:
        name = Path(reference).stem
    root = Path(runtime.resolve_dataset_root_path(str(reference))).resolve()
    results = Path(settings.get("results_dir", "Stacking"))
    if results.is_absolute():
        raise ValueError("results_dir must be relative")
    directory = (root / results / settings.get("cache_results_subdir", "Cache_Results")).resolve()
    directory.relative_to(root)
    run = runtime.get_current_experiment_run(config) if experiment_run is None else experiment_run
    return directory / runtime.build_experiment_run_filename(
        f"{prefix}{name}-Stacking_Classifiers_Results.csv", run, legacy=legacy
    )


def base_identity(row):
    """Identify a saved scientific configuration independently of its measurements."""
    fields = (
        "dataset",
        "experiment_seed",
        "experiment_run",
        "execution_mode",
        "experiment_mode",
        "data_source",
        "augmentation_ratio",
        "feature_set",
        "model_name",
        "model",
        "classifier_type",
        "hyperparameters_enabled",
        "n_features",
        "n_samples_train",
        "n_samples_test",
        "features_list",
        "hyperparameters",
        "attack_types_combined",
    )
    result = {}
    for field in fields:
        value = row.get(field)
        if isinstance(value, str) and field in ("features_list", "hyperparameters", "attack_types_combined"):
            try:
                value = json.loads(value)
            except ValueError:
                pass
        if field == "hyperparameters" and isinstance(value, dict):
            from utils.stacking.cache_identity import scientific_parameters

            value = scientific_parameters(value)
        result[field] = value
    return digest(result)


def methodology_status(row, key, task, config=None):
    """Check explicit evaluation and class evidence without inventing missing mappings."""
    method = row.get("cv_method")
    if method is not None and not (isinstance(method, float) and method != method):
        compact = re.sub(r"\s+", "", str(method))
        expected = re.sub(r"\s+", "", task.get("expected_cv_method") or "StratifiedKFold(n_splits=10)")
        if compact not in ("", "StratifiedKFold", expected):
            return "incompatible_cv_method"
    scores = row.get("per_class_f1_scores")
    if scores is None or (isinstance(scores, float) and scores != scores) or (isinstance(scores, str) and scores == ""):
        return "compatible"
    try:
        if isinstance(scores, str):
            scores = json.loads(scores)
        if not isinstance(scores, list) or not scores:
            return "invalid_or_corrupt"
        labels = [str(item["class_label"]) for item in scores]
        if len(labels) != len(set(labels)):
            return "incompatible_class_labels"
        expected_labels = task.get("expected_class_labels")
        if expected_labels is None and len(key) > 4 and key[4] != "None":
            expected_labels = json.loads(key[4])
        if expected_labels is None:
            return "compatible"
        wanted = {str(value) for value in expected_labels}
        if set(labels) == wanted:
            return "compatible"
        try:
            ordinals = [int(float(label)) for label in labels if float(label).is_integer()]
            numeric = len(ordinals) == len(labels) and set(ordinals) == set(range(len(labels)))
        except (ValueError, OverflowError):
            numeric = False
        if numeric and len(labels) == len(wanted):
            return "compatible"
        return "incompatible_class_labels"
    except (ValueError, TypeError, KeyError):
        return "invalid_or_corrupt"


def source_paths(reference, config, runtime):
    """Discover one dataset/run's legitimate snapshots, including old artifact namespaces."""
    current = cache_path(reference, config, runtime)
    paths = [(current, "canonical"), (Path(str(current) + ".bak"), "canonical_backup")]
    if runtime.get_current_experiment_run(config) == 1:
        old = cache_path(reference, config, runtime, legacy=True)
        paths.extend([(old, "legacy"), (Path(str(old) + ".bak"), "legacy_backup")])
    root = current.parent.parent
    if current.parent.is_dir():
        paths.extend((p, "dated_snapshot") for p in sorted(current.parent.glob(current.name + "*.backup_*")))
    if root.is_dir():
        pending = [root]
        for _ in range(3):
            found = []
            for parent in pending:
                for directory in sorted(parent.iterdir()):
                    if directory.is_dir() and directory.name.startswith(("Synthetic-v1-", "HPO-v1-", "HPO-legacy-")):
                        found.append(directory)
                        file = directory / current.parent.name / current.name
                        paths.extend([(file, "artifact_namespace"), (Path(str(file) + ".bak"), "artifact_backup")])
            pending = found
    return list(dict.fromkeys(paths))


@contextmanager
def snapshot_lock(path, runtime):
    """Read an existing writer lock without creating files during inspection."""
    primary = str(path).split(".backup_", 1)[0].removesuffix(".bak")
    lock = Path(runtime.get_cache_lock_path(primary))
    if not lock.is_file():
        yield
        return
    with lock.open("rb") as stream:
        runtime.fcntl.flock(stream.fileno(), runtime.fcntl.LOCK_SH)
        try:
            yield
        finally:
            runtime.fcntl.flock(stream.fileno(), runtime.fcntl.LOCK_UN)


def read_snapshot(path, config, runtime):
    """Read a stable snapshot; no receipts or input scans are required."""
    before = path.read_bytes()
    frame, rows = runtime.read_validated_cache_file(
        str(path), config=config, expected_experiment_run=runtime.get_current_experiment_run(config)
    )
    if before != path.read_bytes():
        raise RuntimeError("Cache changed during reading")
    counts = frame.attrs.get("cache_source_counts", {"read": len(frame), "valid": len(frame), "invalid": 0})
    return before, rows, counts


def reconcile(reference, config, runtime, current=None):
    """Read all saved configurations; withhold contradictory results without deleting them."""
    from utils.stacking.cache_identity import (
        ResumeCache,
        register_result,
        result_variant,
        merge_measurements,
        coalesce_cache,
        UnsupportedCacheSchemaError,
    )

    output = ResumeCache()
    output.context_config = config
    output.reconciliation = []
    output.artifact_summaries = []
    seen: dict[tuple, dict] = {}
    blocked: set[tuple] = set()
    read_errors = []
    for path, kind in source_paths(reference, config, runtime):
        if not path.is_file():
            continue
        try:
            with snapshot_lock(path, runtime):
                _, rows, counts = read_snapshot(path, config, runtime)
            output.artifact_summaries.append({"path": str(path), "kind": kind, **counts})
            for key, row in rows.items():
                identity = (key[:8], result_variant(row)[:-1])
                status = "completed"
                if identity in seen:
                    status = (
                        "duplicate_equivalent" if merge_measurements(seen[identity], row) else "conflicting_duplicate"
                    )
                    if status == "conflicting_duplicate":
                        blocked.add(identity)
                else:
                    seen[identity] = dict(row)
                    register_result(output, key[:8], seen[identity])
                output.reconciliation.append({"path": str(path), "kind": kind, "row": row, "status": status})
        except UnsupportedCacheSchemaError:
            raise
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, MemoryError) as error:
            _exit_if_coordinator_memory_exhaustion()
            read_errors.append(error)
            print(f"[CACHE] No valid cache data could be recovered from {path}: {error}")
            output.reconciliation.append(
                {"path": str(path), "kind": kind, "status": "invalid_or_corrupt", "error": str(error)}
            )
    if current:
        for key, row in current.items():
            register_result(output, key[:8], row)
    if not output:
        for read_error in read_errors:
            if isinstance(read_error, PermissionError):
                raise read_error
    return coalesce_cache(output, blocked)


def report_reconciliation(cache, tasks, skip_summary):
    """Report available configurations without changing the requested skip policy."""
    for source in getattr(cache, "artifact_summaries", []):
        print("[CACHE SOURCE] " + json.dumps(source, sort_keys=True))
