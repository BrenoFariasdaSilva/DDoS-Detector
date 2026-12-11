"""Lightweight migration commands and normal-startup integration.

The standalone command delegates to the same migration engine as normal startup.
It does not import the experiment entry point or construct classifier objects.
"""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import copy
import json
from pathlib import Path
import sys
from typing import Any

import yaml


def positive_run(value: str) -> int:
    """Parse an explicit positive run index without changing its meaning to a count."""
    try:
        run = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("experiment runs must be positive integers") from error
    if run < 1 or str(run) != value:
        raise argparse.ArgumentTypeError("experiment runs must be positive integers")
    return run


def parser() -> argparse.ArgumentParser:
    """Build the standalone interface without importing any migration dependencies."""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--dataset-path", required=True, help="Dataset directory or input file whose canonical caches are inspected"
    )
    result.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "config.yaml"))
    result.add_argument(
        "--experiment-runs",
        nargs="+",
        type=positive_run,
        help="Specific run indices, for example 1 3; omitted selects all discovered runs",
    )
    modes = result.add_mutually_exclusive_group()
    modes.add_argument(
        "--dry-run", action="store_const", dest="mode", const="preview", help="Preview changes without writes (default)"
    )
    modes.add_argument(
        "--apply", action="store_const", dest="mode", const="apply", help="Apply validated compatible schema migrations"
    )
    modes.add_argument(
        "--verify-only",
        action="store_const",
        dest="mode",
        const="verify",
        help="Verify current schema and primary/backup consistency without writes",
    )
    result.set_defaults(mode="preview")
    result.add_argument("--format", choices=("summary", "json"), default="summary")
    return result


def _merge(base: dict, overrides: dict) -> dict:
    """Merge configuration mappings without importing the training configuration pipeline."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path) -> dict:
    """Load current path/schema defaults and the selected YAML without training imports."""
    from utils.stacking.defaults import get_default_stacking_config

    source = Path(path)
    loaded = yaml.safe_load(source.read_text()) or {}
    if not isinstance(loaded, dict):
        raise ValueError("Migration configuration must be a YAML mapping")
    config = _merge({"stacking": get_default_stacking_config(HPO_DEFAULT_POLICY="exact_or_single")}, loaded)
    if not isinstance(config.get("stacking"), dict):
        raise ValueError("stacking configuration must be a mapping")
    config["stacking"].pop("trust_legacy_cache", None)
    return config


def render(report: dict, *, format_name: str = "summary") -> None:
    """Keep primary experiments separate from physical backup and dated snapshot audit."""
    if format_name == "json":
        print(json.dumps(report, sort_keys=True, allow_nan=False))
        return
    print("STACKING CACHE MIGRATION")
    print(f"Dataset {report['dataset']} | Mode {report['mode']} | Schema {report['schema_version']}")
    print("Run   Primary   Migratable   Already current   Rejected   Migrated")
    for row in report["runs"]:
        print(
            f"{row['run']:<5} {row['primary_records']:<9} {row['migratable_records']:<12} {row['already_current']:<17}"
            f" {row['rejected_records']:<10} {row['migrated_records']}"
        )
        if row.get("error"):
            print(f"  Failure {row['error']}")
    summary = report["summary"]
    print(f"Total primary experiments: {summary['primary_records']}")
    print(f"Migration required: {'Yes' if summary['migration_required'] else 'No'}")
    print(f"Migrated records: {summary['migrated_records']}")
    print(f"Already current records: {summary['already_current']}")
    print(f"Scientific result values modified: {summary['scientific_values_modified']}")
    print(f"Files that would change: {summary['files_would_change']}")
    print(f"Files modified: {summary['files_modified']}")
    print("Training operations: 0")
    print(f"Duration: {report['duration_seconds']:.6f}s")
    if report.get("diagnostics"):
        print(f"Source diagnostics: {len(report['diagnostics'])} entries (included in --format json)")
    print("BACKUP AND HISTORICAL SOURCE AUDIT")
    for row in report["runs"]:
        print(
            f"  Run {row['run']} | backup records={row['backup_records']} | unique identities={row['unique_records']} |"
            f" equivalent copies={row['equivalent_copies']} | additional identities={row['additional_identities']} |"
            f" incompatible methodology={row['incompatible']} | corrupt={row['corrupt']} | conflicts={row['conflicts']}"
        )
        exclusions: Counter[tuple] = Counter()
        for exclusion in row.get("exclusions", []):
            exclusions[(exclusion["path"], exclusion["reason"])] += exclusion["records"]
        for (path, reason), records in exclusions.items():
            print(f"  Excluded {path} | reason={reason} | records={records}")
        for file in row["files"]:
            before, after = file["before"], file["after"]
            added = sorted(set(after["columns"]) - set(before["columns"]))
            removed = sorted(set(before["columns"]) - set(after["columns"]))
            print(f"  File {file['path']} | changed={file['changed']} | would_change={file['would_change']}")
            print(
                f"    schema={before['schema_version']} -> {after['schema_version']} | rows={before['rows']} ->"
                f" {after['rows']} | columns={len(before['columns'])} -> {len(after['columns'])} |"
                f" bytes={before['size_bytes']} -> {after['size_bytes']}"
            )
            print(
                f"    added={json.dumps(added)} | removed={json.dumps(removed)} |"
                f" renamed={json.dumps(file.get('renamed_columns', {}), sort_keys=True)} |"
                f" coalesced={json.dumps(file.get('coalesced_columns', {}), sort_keys=True)}"
            )
            print(
                f"    sha256={before['sha256']} -> {after['sha256']} | metrics_preserved={file['metrics_preserved']} |"
                f" backup_consistent={file['backup_consistent']}"
            )


def successful(report: dict) -> bool:
    """Reject failed, unsafe or incomplete verification without bypassing engine errors."""
    if not report["summary"].get("metrics_preserved", True):
        return False
    for row in report["runs"]:
        if row.get("error") or row.get("conflicts", 0):
            return False
        if report["mode"] == "verify" and row.get("migration_required", False):
            return False
        if report["mode"] in ("apply", "verify") and any(not file["backup_consistent"] for file in row["files"]):
            return False
    return True


def ensure_startup_migration(reference: str, config: dict, runtime: Any) -> dict | None:
    """Apply discovered schema changes once before normal cache-aware planning."""
    if config.get("execution", {}).get("cache_recovery_only", False):
        return None
    from utils.stacking.cache_migration import migrate_dataset
    from utils.stacking.canonical_cache import cache_path

    scope = str(cache_path(reference, config, runtime, experiment_run=1).resolve())
    completed = config.setdefault("stacking", {}).setdefault("_migration_completed_scopes", [])
    if scope in completed:
        return None
    report = migrate_dataset(reference, config, mode="apply", runtime=runtime)
    render(report)
    if not successful(report):
        raise RuntimeError("Canonical cache migration did not complete safely")
    completed.append(scope)
    return report


def main(argv: list[str] | None = None) -> int:
    """Run the standalone command; preview is read-only unless application is explicit."""
    args = parser().parse_args(argv)
    try:
        from utils.stacking.cache_migration import migrate_dataset

        config = load_config(args.config)
        dataset = Path(args.dataset_path)
        if not dataset.exists():
            raise ValueError(f"Dataset path does not exist: {dataset}")
        runs = sorted(set(args.experiment_runs)) if args.experiment_runs is not None else None
        diagnostics = io.StringIO()
        with redirect_stdout(diagnostics):
            report = migrate_dataset(str(dataset), config, mode=args.mode, runs=runs)
        if diagnostics.getvalue():
            report["diagnostics"] = diagnostics.getvalue().splitlines()
        render(report, format_name=args.format)
        return 0 if successful(report) else 1
    except Exception as error:
        if args.format == "json":
            print(json.dumps({"error": str(error), "mode": args.mode}, sort_keys=True))
        else:
            print(f"[CACHE MIGRATION FAILED] {error}", file=sys.stderr)
        return 2
