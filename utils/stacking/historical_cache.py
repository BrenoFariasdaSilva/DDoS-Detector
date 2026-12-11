"""Reconcile scoped historical snapshots using content-bound execution receipts.

Receipts are evidence exported by a trusted execution, never an override for
missing historical provenance. CSVs alone cannot establish source equivalence.
"""

from contextlib import contextmanager
from hashlib import sha256
import json
import io
from collections import Counter, OrderedDict
from threading import RLock
import copy
import sys
from importlib.metadata import version
from functools import lru_cache
from pathlib import Path

from utils.atomic_file import atomic_write
from utils.filesystem_sync import flush_and_sync, sync_directory
from utils.stacking.cache_identity import ResumeCache, register_result, result_variant, validated_rows
from utils.stacking.synthetic_provenance import assert_synthetic_namespace


def canonical_digest(value):
    """Hash the exact canonical namespace descriptor."""
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=2048)
def source_digest(path, revision):
    """Cache only unchanged scientific source revisions."""
    return sha256(Path(path).read_bytes()).hexdigest()


def execution_signature(config):
    """Conservatively bind recovery to settings, source code and numerical libraries."""

    operational = {
        "telegram",
        "logging",
        "plotting",
        "sound",
        "resource_monitor",
        "progress",
        "export",
        "paths",
        "verbose",
        "play_sound",
        "process_name",
        "logs_dir",
        "log_file",
        "results_dir",
        "cache_prefix",
        "cache_results_subdir",
        "model_recovery",
        "keep_trained_models",
        "memory_management",
        "oom_recovery",
        "feature_set_workers",
        "sort_pending_by_elapsed_time",
        "sort_pending_by_metrics",
        "experiment_runs",
        "disable_explainability",
        "explainability",
        "skip_combinations",
        "only_combinations",
        "compiled_skip_combinations",
        "compiled_only_combinations",
        "skip_combinations_source",
        "only_combinations_source",
        "n_jobs",
        "device",
        "torch_threads",
        "data_loader_workers",
        "prediction_batch_size",
    }

    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items() if not str(k).startswith("_") and k not in operational}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        return value if isinstance(value, (str, int, float, bool, type(None))) else str(value)

    root = Path(__file__).resolve().parents[2]
    paths = [root / "stacking.py", *sorted((root / "utils").rglob("*.py"))]
    sources = {
        str(path.relative_to(root)): source_digest(
            str(path),
            (
                path.stat().st_dev,
                path.stat().st_ino,
                path.stat().st_ctime_ns,
                path.stat().st_mtime_ns,
                path.stat().st_size,
            ),
        )
        for path in paths
    }
    libraries = {
        name: version(name)
        for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "xgboost", "lightgbm", "optuna")
    }
    return canonical_digest(
        {"settings": clean(config), "sources": sources, "libraries": libraries, "python": list(sys.version_info[:3])}
    )


def cache_path(reference, config, runtime, *, legacy=False):
    """Resolve the established filename without creating an output directory."""
    settings = config.get("stacking", {})
    prefix = settings.get("cache_prefix", "CACHE_")
    if runtime.resolve_path_represents_directory(str(reference)):
        name = runtime.build_filename_safe_dataset_identity(
            runtime.resolve_canonical_dataset_identity(str(reference), True)
        )
        prefix = prefix.rstrip("_-") + "-"
    else:
        name = Path(reference).stem
    dataset_root = Path(runtime.resolve_dataset_root_path(str(reference)))
    results = Path(settings.get("results_dir", "Stacking"))
    if results.is_absolute():
        raise ValueError("results_dir must be relative")
    root = (dataset_root / results).resolve()
    root.relative_to(dataset_root.resolve())
    directory = root / settings.get("cache_results_subdir", "Cache_Results")
    directory.resolve().relative_to(root.resolve())
    filename = runtime.build_experiment_run_filename(
        f"{prefix}{name}-Stacking_Classifiers_Results.csv", runtime.get_current_experiment_run(config), legacy=legacy
    )
    return directory / filename


def receipt_matches(path, config, run):
    """Require evidence produced with these bytes, run and complete execution contract."""
    try:
        receipt = json.loads(Path(str(path) + ".provenance.json").read_text())
        descriptor = config.get("stacking", {}).get("_synthetic_identity")
        return (
            descriptor is not None
            and receipt.get("version") == 1
            and canonical_digest(receipt.get("identity")) == canonical_digest(descriptor)
            and receipt.get("experiment_run") == run
            and receipt.get("execution_signature") == execution_signature(config)
            and receipt.get("cache_sha256") == sha256(Path(path).read_bytes()).hexdigest()
            and Path(config["stacking"]["results_dir"]).name == "Synthetic-v1-" + canonical_digest(descriptor)
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def publication_is_proven(path, config, run):
    """Prevent a new write from certifying earlier rows with unknown execution provenance."""
    sources = [Path(str(path) + suffix) for suffix in ("", ".bak")]
    return all(receipt_matches(source, config, run) for source in sources if source.is_file())


def publish_receipts(cache_path, config, run):
    """Bind published snapshots to the scientific descriptor while the writer lock is held."""
    identity = config.get("stacking", {}).get("_synthetic_identity")
    if identity is None:
        return
    for suffix in ("", ".bak"):
        source = Path(str(cache_path) + suffix)
        receipt = {
            "version": 1,
            "identity": identity,
            "experiment_run": run,
            "cache_sha256": sha256(source.read_bytes()).hexdigest(),
            "execution_signature": execution_signature(config),
        }

        def write(staged):
            with open(staged, "w", encoding="utf-8") as stream:
                json.dump(receipt, stream, sort_keys=True, allow_nan=False)
                flush_and_sync(stream)

        atomic_write(str(source) + ".provenance.json", write)
        sync_directory(source.parent)


@contextmanager
def snapshot_lock(path, runtime):
    """Use existing writer synchronization without creating files during inspection."""
    primary = str(path).split(".backup_", 1)[0].removesuffix(".bak")
    lock = Path(runtime.get_cache_lock_path(primary))
    if lock.is_file():
        with lock.open("rb") as stream:
            runtime.fcntl.flock(stream.fileno(), runtime.fcntl.LOCK_SH)
            try:
                yield
            finally:
                runtime.fcntl.flock(stream.fileno(), runtime.fcntl.LOCK_UN)
    else:
        yield  # Published snapshots are replaced atomically; revisions are checked below.


def source_paths(reference, config, runtime):
    """Select only this dataset's current and historical cache family."""
    settings = config.get("stacking", {})
    current = cache_path(reference, config, runtime)
    result = [(current, "current"), (Path(str(current) + ".bak"), "current_backup")]
    directory = Path(settings.get("results_dir", "Stacking"))
    if directory.name.startswith("Synthetic-v1-"):
        root_config = {**config, "stacking": {**settings, "results_dir": str(directory.parent)}}
        root = cache_path(reference, root_config, runtime)
        result.extend([(root, "historical"), (Path(str(root) + ".bak"), "historical_backup")])
        if runtime.get_current_experiment_run(config) == 1:
            legacy = cache_path(reference, root_config, runtime, legacy=True)
            result.extend([(legacy, "historical_legacy"), (Path(str(legacy) + ".bak"), "historical_legacy_backup")])
        if root.parent.is_dir():
            result.extend((p, "historical_snapshot") for p in sorted(root.parent.glob(root.name + "*.backup_*")))
    return list(dict.fromkeys(result))


_SNAPSHOTS: OrderedDict = OrderedDict()
_SNAPSHOT_LOCK = RLock()


def revision(path):
    """Observe a publication revision without reading its contents."""
    try:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return None


def read_snapshot(path, config, runtime, run):
    """Reuse bounded unchanged snapshots while detecting source or receipt replacement."""
    receipt = Path(str(path) + ".provenance.json")
    observed = (revision(path), revision(receipt))
    key = (str(path.resolve()), observed, run, execution_signature(config))
    with _SNAPSHOT_LOCK:
        cached = _SNAPSHOTS.get(key)
        if cached is not None:
            _SNAPSHOTS.move_to_end(key)
            return copy.deepcopy(cached)
        before = path.read_bytes()
        frame, rows = runtime.read_validated_cache_file(str(path), config=config, expected_experiment_run=run)
        raw = runtime.normalize_stacking_metric_columns(runtime.pd.read_csv(io.BytesIO(before)))
        if "top_features" in raw:
            raw["features_list"] = raw.get("features_list", raw["top_features"]).fillna(raw["top_features"])
        valid = validated_rows(raw, run, runtime, str(path))
        proof = receipt_matches(path, config, run) if receipt.is_file() else None
        if observed != (revision(path), revision(receipt)):
            raise RuntimeError("cache changed during reconciliation")
        value = (before, frame, rows, len(raw), len(valid), proof)
        _SNAPSHOTS[key] = copy.deepcopy(value)
        while len(_SNAPSHOTS) > 32:
            _SNAPSHOTS.popitem(last=False)
        return value


def reconcile(reference, config, runtime, current=None):
    """Read a stable, non-destructive inventory and return only proven resume rows."""
    assert_synthetic_namespace(config)
    run = runtime.get_current_experiment_run(config)
    output = ResumeCache()
    output.synthetic_namespace = bool(config.get("stacking", {}).get("_synthetic_source_snapshot"))
    ledger = []
    summaries = []
    seen: dict[tuple, str] = {}
    for path, kind in source_paths(reference, config, runtime):
        if current is not None and kind.startswith("current"):
            continue
        if not path.is_file():
            summaries.append(
                {
                    "path": str(path),
                    "kind": kind,
                    "status": "missing",
                    "read": 0,
                    "valid": 0,
                    "invalid": 0,
                    "duplicates": 0,
                }
            )
            continue
        try:
            with snapshot_lock(path, runtime):
                before, frame, rows, raw_count, valid_count, receipt_proof = read_snapshot(path, config, runtime, run)
                digest = sha256(before).hexdigest()
                summaries.append(
                    {
                        "path": str(path),
                        "kind": kind,
                        "read": raw_count,
                        "valid": valid_count,
                        "invalid": raw_count - valid_count,
                        "duplicates": valid_count - len(frame),
                    }
                )
                proof = kind.startswith("current") or receipt_proof is True
                reason = "unverified_provenance" if receipt_proof is None else "incompatible_scientific_identity"
                for key, row in rows.items():
                    identity = (key[:8], result_variant(row))
                    measurements = json.dumps(
                        runtime.normalize_metadata_for_json(
                            list(
                                row.get(field)
                                for field in (
                                    "accuracy",
                                    "weighted_precision",
                                    "weighted_recall",
                                    "weighted_f1_score",
                                    "fpr",
                                    "fnr",
                                    "macro_f1_score",
                                    "per_class_f1_scores",
                                    "cv_method",
                                )
                            )
                        ),
                        sort_keys=True,
                        allow_nan=False,
                    )
                    status = "compatible" if proof else reason
                    if proof and identity in seen:
                        status = "duplicate_equivalent" if seen[identity] == measurements else "conflicting_duplicate"
                        if status == "conflicting_duplicate":
                            # Retain the current namespace but never choose between historical disagreements.
                            if not any(
                                k[:8] == key[:8] and result_variant(v) == identity[1]
                                for k, v in (current or {}).items()
                            ):
                                output = ResumeCache(
                                    {
                                        k: v
                                        for k, v in output.items()
                                        if not (k[:8] == key[:8] and result_variant(v) == identity[1])
                                    }
                                )
                    elif proof:
                        seen[identity] = measurements
                        register_result(output, key[:8], row)
                    ledger.append(
                        {
                            "path": str(path),
                            "kind": kind,
                            "row_id": canonical_digest([digest, str(key)]),
                            "identity": str(identity),
                            "status": status,
                            "row": row,
                        }
                    )
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
            ledger.append({"path": str(path), "kind": kind, "status": "invalid_or_corrupt", "error": str(error)})
    if current is not None:
        for key, row in current.items():
            register_result(output, key[:8], row)
    output.synthetic_namespace = bool(config.get("stacking", {}).get("_synthetic_source_snapshot"))
    output.reconciliation = ledger
    output.artifact_summaries = summaries
    return output


def historical_results(reference, config, runtime, current):
    """Add verifiable historical snapshots to the current run without adopting files."""
    if "_synthetic_identity" not in config.get("stacking", {}):
        return current
    result = reconcile(reference, config, runtime, current)
    return result


def report_reconciliation(cache, tasks, skip_summary):
    """Explain source inventory separately from exact recovered eligible task counts."""
    ledger = getattr(cache, "reconciliation", [])
    if not ledger:
        return
    eligible = {
        (t["feature_set"], bool(t["hyperparameters_enabled"]), t.get("augmentation_ratio"), t["classifier_name"])
        for t in tasks
    }
    skipped = {tuple(record["combination"]) for record in skip_summary.get("skipped_combinations", [])}
    counts: Counter[str] = Counter()
    for entry in ledger:
        row = entry.get("row")
        status = entry["status"]
        if row is not None:
            ratio = row.get("augmentation_ratio") if row.get("experiment_mode") != "original_only" else None
            combination = (row["feature_set"], bool(row["hyperparameters_enabled"]), ratio, row["model_name"])
            relation = "skipped" if combination in skipped else "eligible" if combination in eligible else "outside"
            if status not in ("duplicate_equivalent", "conflicting_duplicate"):
                status = status + "_" + relation
        counts[status] += 1
    for source in getattr(cache, "artifact_summaries", []):
        print("[CACHE SOURCE] " + json.dumps(source, sort_keys=True))
    summary = "Historical normalized source rows " + json.dumps(dict(sorted(counts.items())))
    skip_summary["_cache_reconciliation"] = [summary]
    print("[CACHE RECONCILIATION] " + summary)
    print(
        "[CACHE PROOF] Historical reuse requires a trusted execution receipt binding cache bytes, run, "
        "input population, settings, scientific code and dependency versions. Missing proof never permits a hit."
    )


def main(argv=None):
    """Inspect one scoped run without training, notifications or filesystem mutations."""
    import argparse
    import stacking as runtime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--results-dir",
        required=True,
        help="Exact relative results directory, including Synthetic-v1-* when applicable",
    )
    parser.add_argument("--experiment-run", type=int, default=1)
    args = parser.parse_args(argv)
    config = runtime.get_default_config()
    loaded = runtime.load_config_file(args.config)
    for key, value in loaded.items():
        config[key] = {**config.get(key, {}), **value} if isinstance(value, dict) else value
    config = runtime.build_experiment_run_config(config, args.experiment_run)
    config["stacking"]["results_dir"] = args.results_dir
    result = reconcile(args.dataset_path, config, runtime)
    print(
        json.dumps(
            {
                "artifacts": getattr(result, "artifact_summaries", []),
                "rows": [{k: v for k, v in entry.items() if k != "row"} for entry in result.reconciliation],
                "limitation": "Inventory only. No active plan or historical execution proof was supplied.",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
