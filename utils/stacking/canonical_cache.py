"""Resolve one numbered cache and reconcile its saved scientific configurations."""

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


def cache_path(reference, config, runtime, *, experiment_run=None):
    """Resolve the canonical filename without creating directories or lock files."""
    from utils.stacking.cache_schema import cache_columns

    cache_columns(config)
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
    result_root = root / results
    resolved_results = result_root.resolve()
    resolved_results.relative_to(root)
    directory = result_root / settings.get("cache_results_subdir", "Cache_Results")
    directory.resolve().relative_to(resolved_results)
    run = (
        runtime.get_current_experiment_run(config)
        if experiment_run is None
        else runtime.validate_experiment_runs(experiment_run, "stacking.experiment_run")
    )
    return directory / runtime.build_experiment_run_filename(f"{prefix}{name}-Stacking_Classifiers_Results.csv", run)


def base_identity(row):
    """Identify a saved scientific configuration independently of its measurements."""
    fields = (
        "dataset",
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


def methodology_status(row, key, task):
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


def reconcile(reference, config, runtime):
    """Read the numbered primary and backup once and withhold contradictory identities."""
    from utils.stacking.cache_identity import (
        ResumeCache,
        coalesce_cache,
        merge_measurements,
        register_result,
        result_variant,
    )
    from utils.stacking.cache_schema import cache_columns
    from utils.stacking.cache_storage import read_cache_pair

    cache_columns(config)
    primary = runtime.get_cache_file_path(reference, config=config)
    run = runtime.get_current_experiment_run(config)
    with runtime.cache_file_lock(primary, exclusive=False):
        snapshots, failures = read_cache_pair(primary, config, run, runtime.read_validated_cache_file)

    output = ResumeCache()
    output.reconciliation = []
    output.artifact_summaries = []
    seen: dict[tuple, dict] = {}
    blocked: set[tuple] = set()
    for kind, (path, frame, rows) in snapshots.items():
        counts = frame.attrs["cache_source_counts"]
        output.artifact_summaries.append({"path": str(path), "kind": kind, **counts})
        for key, row in rows.items():
            identity = (key[:8], result_variant(row)[:-1])
            status = "completed"
            if identity in seen:
                if merge_measurements(seen[identity], row):
                    status = "backup_copy" if kind == "canonical_backup" else "duplicate_equivalent"
                else:
                    status = "conflicting_duplicate"
                    blocked.add(identity)
            else:
                seen[identity] = dict(row)
                register_result(output, key[:8], seen[identity])
            output.reconciliation.append({"path": str(path), "kind": kind, "row": row, "status": status})
    for kind, (path, error) in failures.items():
        print(f"[CACHE RECOVERY] Using the valid sibling of {path}: {error}")
        output.reconciliation.append(
            {"path": str(path), "kind": kind, "status": "invalid_or_corrupt", "error": str(error)}
        )
    return coalesce_cache(output, blocked)


def report_reconciliation(cache, tasks, skip_summary):
    """Report available configurations without changing the requested skip policy."""
    for source in getattr(cache, "artifact_summaries", []):
        print("[CACHE SOURCE] " + json.dumps(source, sort_keys=True))
