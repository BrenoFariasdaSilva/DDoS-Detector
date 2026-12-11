"""Compatibility imports, scoped inventory and inspection of older execution receipts."""

from contextlib import contextmanager
from hashlib import sha256
import json
from collections import Counter
import sys
from importlib.metadata import version
from functools import lru_cache
from pathlib import Path

from utils.atomic_file import atomic_write
from utils.filesystem_sync import flush_and_sync, sync_directory
from utils.stacking import canonical_cache as _canonical_cache

_SNAPSHOTS = _canonical_cache._SNAPSHOTS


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
    """Resolve the canonical cache location without filesystem mutations."""
    return _canonical_cache.cache_path(reference, config, runtime, legacy=legacy)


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
    """Preserve the historical inventory import with canonical source discovery."""
    return _canonical_cache.source_paths(reference, config, runtime)


def reconcile(reference, config, runtime, current=None):
    """Delegate read-only reconciliation to the shared production policy."""
    return _canonical_cache.reconcile(reference, config, runtime, current)


def historical_results(reference, config, runtime, current):
    """Preserve the previous loader import while honoring canonical recovery policy."""
    return reconcile(reference, config, runtime, current)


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
        "[CACHE POLICY] Verified input contexts and explicitly trusted legacy rows remain distinct. "
        "Legacy trust never overrides known scientific contradictions."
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
    parser.add_argument("--json", action="store_true", help="Print detailed normalized source records")
    args = parser.parse_args(argv)
    config = runtime.get_default_config()
    loaded = runtime.load_config_file(args.config)
    for key, value in loaded.items():
        config[key] = {**config.get(key, {}), **value} if isinstance(value, dict) else value
    config = runtime.build_experiment_run_config(config, args.experiment_run)
    config["stacking"]["results_dir"] = args.results_dir
    result = reconcile(args.dataset_path, config, runtime)
    if args.json:
        print(
            json.dumps(
                {
                    "artifacts": result.artifact_summaries,
                    "rows": [{k: v for k, v in entry.items() if k != "row"} for entry in result.reconciliation],
                    "limitation": "Inventory only; use stacking.py --cache-recovery-only for exact plan accounting.",
                },
                sort_keys=True,
            )
        )
    else:
        for source in result.artifact_summaries:
            print(f"[CACHE SOURCE] {source['kind']} | {source['path']} | valid={source['valid']}")
        counts = Counter(entry["status"] for entry in result.reconciliation)
        print("[CACHE INVENTORY] " + " | ".join(f"{name}={count}" for name, count in sorted(counts.items())))
        print("Inventory only; use stacking.py --cache-recovery-only for exact plan accounting.")


if __name__ == "__main__":
    main()
