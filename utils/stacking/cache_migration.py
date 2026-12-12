"""Versioned, owner-authorized migration of canonical Stacking result snapshots.

Migration does not establish historical provenance. The original-only
association can bind observed inputs on a normal matching execution. Augmented
measurements require independent historical input evidence. The codec, locks
and atomic publisher are shared by standalone and automatic startup migration.
"""

from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any
import copy
import json
import time

import pandas as pd

from utils.stacking import canonical_cache
from utils.stacking.cache_schema import validate_columns, validate_hpo_sources
from utils.stacking.cache_identity import (
    ResumeCache,
    result_variant,
    register_result,
    merge_measurements,
    measurement_token,
    measurement_values,
    coalesce_cache,
    UnsupportedCacheSchemaError,
)

SCHEMA_VERSION = 2
CURRENT_MODES = {"original_only", "original_training_augmented_training"}


def schema_version(row):
    value = row.get("cache_schema_version")
    if value is None or (isinstance(value, float) and value != value):
        return 0
    if isinstance(value, bool):
        raise ValueError("Unsupported cache schema version: boolean")
    numeric = float(value)
    if not numeric.is_integer() or numeric < 0 or numeric > SCHEMA_VERSION:
        raise ValueError(f"Unsupported cache schema version: {value}")
    return int(numeric)


def _reject_with_evidence(row, evidence, proof, reason, receipt=None):
    rejected = dict(row)
    rejected["cache_schema_version"] = SCHEMA_VERSION
    if proof is None or proof.get("status") == "historical":
        rejected["cache_provenance"] = json.dumps(
            {
                "version": 1,
                "status": "historical",
                "identity": canonical_cache.base_identity(row),
                "available_evidence": evidence,
                "prior_provenance": proof,
                "known_incompatibility": reason,
                "receipt_evidence": receipt or {},
            },
            sort_keys=True,
            allow_nan=False,
        )
    else:
        preserved = copy.deepcopy(proof)
        preserved["known_incompatibility"] = reason
        preserved["receipt_evidence"] = receipt or {}
        rejected["cache_provenance"] = json.dumps(preserved, sort_keys=True, allow_nan=False)
    return rejected, "incompatible_scientific_identity"


def migrate_row(row, config):
    """Return a current row and its migration decision without inventing evidence."""
    migrated = dict(row)
    before_version = schema_version(row)
    proof = canonical_cache.metadata(row)
    receipt = row.get("_legacy_context", {})
    augmented = row.get("experiment_mode") == "original_training_augmented_training"
    receipt_changed = False
    if proof and proof.get("known_incompatibility"):
        migrated["cache_schema_version"] = SCHEMA_VERSION
        return migrated, "incompatible_scientific_identity"
    if proof and receipt and not augmented:
        recorded = proof.get("context", proof.get("scope", proof.get("available_evidence", {})))
        available = proof.get("available_evidence", {})
        for key, value in receipt.items():
            if any(
                context.get(key) is not None and canonical_cache.digest(context[key]) != canonical_cache.digest(value)
                for context in (recorded, available)
            ):
                return _reject_with_evidence(row, available, proof, "conflicting_known_evidence", receipt)
        enriched = copy.deepcopy(proof)
        enriched["available_evidence"] = {**available, **receipt}
        if proof["status"] == "migrated":
            for field in proof.get("unbound_inputs", []):
                if field in receipt:
                    enriched["scope"][field] = receipt[field]
            enriched["unbound_inputs"] = [field for field in proof.get("unbound_inputs", []) if field not in receipt]
        receipt_changed = canonical_cache.digest(enriched) != canonical_cache.digest(proof)
        proof = enriched
        migrated["cache_provenance"] = json.dumps(proof, sort_keys=True, allow_nan=False)
    if proof and proof.get("identity") not in (None, canonical_cache.base_identity(row)):
        migrated["cache_schema_version"] = SCHEMA_VERSION
        return migrated, "incompatible_scientific_identity"
    if before_version == SCHEMA_VERSION and proof and proof.get("status") in ("verified", "migrated", "legacy_trusted"):
        if proof.get("identity") != canonical_cache.base_identity(row):
            return migrated, "incompatible_scientific_identity"
        return migrated, "migratable" if receipt_changed else "already_current"
    migrated["cache_schema_version"] = SCHEMA_VERSION
    if proof and proof["status"] in ("verified", "migrated", "legacy_trusted"):
        return migrated, "migratable"
    context = canonical_cache.scientific_context(config, row)
    if proof and proof.get("known_incompatibility"):
        return migrated, "incompatible_scientific_identity"
    # A sidecar can be attached to an existing CSV after its measurements were
    # made. Preserve its claims for audit, without granting augmented reuse.
    evidence = {} if augmented else copy.deepcopy(receipt)
    for key, value in (proof or {}).get("available_evidence", {}).items():
        if not augmented and key in receipt and canonical_cache.digest(receipt[key]) != canonical_cache.digest(value):
            return _reject_with_evidence(
                row,
                (proof or {}).get("available_evidence", {}),
                proof,
                "conflicting_known_evidence",
                row.get("_legacy_context"),
            )
        evidence[key] = copy.deepcopy(value)
    if proof and proof["status"] == "historical":
        # A historical identity, when present, binds the recorded row itself.
        if proof.get("identity") not in (None, canonical_cache.base_identity(row)):
            return migrated, "incompatible_scientific_identity"
    if proof and proof["status"] == "legacy_trusted":
        scope = copy.deepcopy(proof["scope"])
    else:
        scope = {key: value for key, value in context.items() if value is not None}
        # Applying a schema migration does not establish the historical inputs.
        scope.pop("pca_policy", None)
        if augmented:
            scope.pop("original", None)
            scope.pop("synthetic", None)
        for key, value in evidence.items():
            if (
                key in context
                and context[key] is not None
                and canonical_cache.digest(context[key]) != canonical_cache.digest(value)
            ):
                return _reject_with_evidence(row, evidence, proof, "recorded_evidence_contradicts_association")
            if key in context:
                scope[key] = value
    required = ["original"]
    if row.get("experiment_mode") != "original_only":
        required.append("synthetic")
    if row.get("feature_set") == "PCA Components":
        required.append("pca_policy")
    unbound = [key for key in required if not scope.get(key)]
    for key in unbound:
        scope.pop(key, None)
    migrated["cache_provenance"] = json.dumps(
        {
            "version": 1,
            "status": "migrated",
            "identity": canonical_cache.base_identity(row),
            "scope": scope,
            "available_evidence": evidence,
            "unbound_inputs": unbound,
            "association_kind": "owner_authorized_schema_migration",
            "decision_id": canonical_cache.digest([canonical_cache.base_identity(row), scope, evidence]),
            "historical_record_id": canonical_cache.digest(
                [canonical_cache.base_identity(row), measurement_token(row)]
            ),
            "historical_provenance": "available_evidence_only",
            "prior_provenance": proof,
            **({"receipt_evidence": receipt} if augmented and receipt else {}),
        },
        sort_keys=True,
        allow_nan=False,
    )
    return migrated, "migratable"


def run_config(config, run):
    """Translate the documented run seed offset without deriving an active seed twice."""
    result = copy.deepcopy(config)
    active = config.get("stacking", {}).get("experiment_run", 1)
    result.setdefault("stacking", {})["experiment_run"] = run
    seed = config.get("evaluation", {}).get("random_state", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("evaluation.random_state must be an integer")
    result.setdefault("evaluation", {})["random_state"] = seed if run == active else (seed + run - active) % (2**32 - 1)
    return result


def _read_file_info(path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": None, "rows": 0, "columns": [], "size_bytes": 0, "sha256": None}
    data = path.read_bytes()
    info = {"schema_version": 0, "rows": 0, "columns": [], "size_bytes": len(data), "sha256": sha256(data).hexdigest()}
    try:
        frame = pd.read_csv(path, float_precision="round_trip")
        info.update(rows=len(frame), columns=list(frame.columns))
        if "cache_schema_version" in frame and not frame.empty:
            info["schema_version"] = min(schema_version(row) for row in frame.to_dict("records"))
    except (ValueError, OSError, pd.errors.ParserError, UnicodeError) as error:
        info["readable"] = False
        if "Unsupported cache schema" in str(error):
            info["schema_error"] = str(error)
    return info


@lru_cache(maxsize=64)
def _file_info_revision(path, revision):
    return _read_file_info(Path(path))


def _file_info(path) -> dict[str, Any]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return {"schema_version": None, "rows": 0, "columns": [], "size_bytes": 0, "sha256": None}
    revision = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    result = copy.deepcopy(_file_info_revision(str(path), revision))
    observed = path.stat()
    if revision != (observed.st_dev, observed.st_ino, observed.st_size, observed.st_mtime_ns, observed.st_ctime_ns):
        raise RuntimeError("Cache changed while inspecting migration metadata")
    return result


def _read_source(path, primary, config, runtime):
    from utils.stacking.historical_cache import snapshot_lock

    source_primary = Path(str(path).split(".backup_", 1)[0].removesuffix(".bak")).resolve()
    lock = nullcontext() if source_primary == primary.resolve() else snapshot_lock(path, runtime)
    with lock:
        frame, _ = runtime.read_validated_cache_file(
            str(path), config=config, expected_experiment_run=runtime.get_current_experiment_run(config)
        )
        _, rows, _ = canonical_cache.read_snapshot(path, config, runtime)
    return frame, rows


def discover_runs(reference, config, runtime):
    """Find run-specific canonical or legitimate namespace snapshots, without a grid filter."""
    import re

    first = canonical_cache.cache_path(reference, config, runtime, experiment_run=1)
    base = first.name.removesuffix("_Run_1.csv")
    found = set()
    root = first.parent.parent
    pending = [(root, 0)]
    directories = []
    while pending:
        parent, depth = pending.pop()
        directory = parent / first.parent.name
        if directory.is_dir():
            directories.append(directory)
        if parent.is_dir() and depth < 3:
            pending.extend(
                (child, depth + 1)
                for child in parent.iterdir()
                if child.is_dir() and child.name.startswith(("Synthetic-v1-", "HPO-v1-", "HPO-legacy-"))
            )
    for directory in directories:
        for path in directory.glob(base + "*"):
            match = re.fullmatch(re.escape(base) + r"_Run_(\d+)\.csv(?:\.bak|.*\.backup_.*)?", path.name)
            if match:
                found.add(int(match.group(1)))
            elif path.name in (base + ".csv", base + ".csv.bak"):
                found.add(1)
    return sorted(found)


def _association_group(row):
    """Index structural identity and required scores, leaving optional evidence to the shared matcher."""
    values = measurement_values(row)
    required = {
        field: value
        for field, value in values.items()
        if field not in ("macro_f1_score", "per_class_f1_scores", "cv_method")
    }
    return canonical_cache.base_identity(row), canonical_cache.digest(required)


def _known_contexts(row):
    proof = canonical_cache.metadata(row) or {}
    return [
        context
        for context in (
            row.get("_legacy_context", {}) if row.get("experiment_mode") == "original_only" else {},
            proof.get("available_evidence", {}),
            proof.get("context", proof.get("scope", {})),
        )
        if context
    ]


def _contexts_match(available, recorded):
    """Every available scientific claim must be present and agree; unknown fields add no claim."""
    for context in available:
        for field, value in context.items():
            if value is None:
                continue
            established = [known[field] for known in recorded if known.get(field) is not None]
            if not established or any(
                canonical_cache.digest(item) != canonical_cache.digest(value) for item in established
            ):
                return False
    return True


def _equivalent_authority(raw, authorities):
    """Return compatible enrichment under an existing association, never an unbound fallback."""
    available = _known_contexts(raw)
    matches = []
    for authoritative, contexts in authorities:
        if _contexts_match(available, contexts):
            enriched = dict(authoritative)
            if merge_measurements(enriched, raw):
                matches.append(enriched)
    if not matches:
        return False, None
    # Unknown evidence cannot assign new optional measurements to one of several
    # distinct populations. Preserve that source in the audit without reopening
    # an authorized decision which has already been bound.
    if len({canonical_cache.provenance_token(item) for item in matches}) != 1:
        return True, None
    return True, matches[0]


def _decision_lineage(row):
    proof = canonical_cache.metadata(row) or {}
    if proof.get("status") == "migrated":
        return canonical_cache.base_identity(row), proof["decision_id"]
    return None


def _conflicting_decisions(rows):
    """An input binding cannot turn one authorized decision into two different results."""
    known = {}
    conflicts = set()
    for row in rows:
        lineage = _decision_lineage(row)
        if lineage is None:
            continue
        if lineage not in known:
            known[lineage] = dict(row)
        elif not merge_measurements(known[lineage], row):
            conflicts.add(lineage)
    return conflicts


def _decision_conflict_keys(cache, lineages):
    return {(key[:8], result_variant(row)[:-1]) for key, row in cache.items() if _decision_lineage(row) in lineages}


def _plan_run(reference, config, runtime):
    run = runtime.get_current_experiment_run(config)
    primary = canonical_cache.cache_path(reference, config, runtime)
    paths = canonical_cache.source_paths(reference, config, runtime)
    info = {
        "run": run,
        "primary_records": 0,
        "backup_records": 0,
        "unique_records": 0,
        "equivalent_copies": 0,
        "additional_identities": 0,
        "incompatible": 0,
        "corrupt": 0,
        "conflicts": 0,
        "migratable_records": 0,
        "migrated_records": 0,
        "already_current": 0,
        "rejected_records": 0,
        "migration_required": False,
        "files": [],
        "exclusions": [],
        "rollback_sources": [],
        "rollback_artifacts": [],
    }
    frames = []
    current: dict[tuple, tuple[dict, str]] = {}
    original_rows = []
    audit_rows: list[tuple[str, dict]] = []
    physical_identities = []
    authoritative: dict[tuple, list[tuple[dict, list[dict]]]] = {}
    on_disk = ResumeCache()
    for path, kind in paths:
        if not path.is_file():
            continue
        before = _file_info(path)
        if before.get("schema_error"):
            raise ValueError(before["schema_error"])
        if before['rows'] and {'feature_set', 'model_name'}.issubset(before['columns']):
            validate_columns(before['columns'], runtime.get_cache_results_csv_columns(config), path)
        if 'hpo_parameter_sources' in before['columns']:
            validate_hpo_sources(
                pd.read_csv(path, usecols=['hpo_parameter_sources'], keep_default_na=False)['hpo_parameter_sources']
            )
        if kind == "canonical":
            info["primary_records"] = before["rows"]
        elif kind == "canonical_backup":
            info["backup_records"] = before["rows"]
        try:
            frame, receipt_rows = _read_source(path, primary, config, runtime)
        except (ValueError, OSError, TypeError, RuntimeError, UnicodeError) as error:
            info["corrupt"] += max(1, before["rows"])
            if kind in ("canonical", "canonical_backup"):
                info["rollback_sources"].append(str(path))
            info["exclusions"].append(
                {"path": str(path), "reason": "invalid_or_corrupt", "records": before["rows"], "error": str(error)}
            )
            continue
        receipt_evidence = {key[:8]: row.get("_legacy_context", {}) for key, row in receipt_rows.items()}
        counts = frame.attrs.get("cache_source_counts", {})
        info["corrupt"] += counts.get("invalid", 0)
        if counts.get("invalid", 0) and kind in ("canonical", "canonical_backup"):
            info["rollback_sources"].append(str(path))
        for raw in frame.to_dict("records"):
            physical_identities.append((runtime.build_cache_identity_from_row(raw), result_variant(raw)))
        if kind == "dated_snapshot":
            audit_rows.extend((str(path), row) for row in frame.to_dict("records"))
            continue
        rows = []
        for raw in frame.to_dict("records"):
            raw["_legacy_context"] = receipt_evidence.get(runtime.build_cache_identity_from_row(raw), {})
            if raw.get("experiment_mode") not in CURRENT_MODES:
                info["incompatible"] += 1
                if kind in ("canonical", "canonical_backup"):
                    info["rollback_sources"].append(str(path))
                info["exclusions"].append({"path": str(path), "reason": "obsolete_methodology", "records": 1})
                continue
            migrated, decision = migrate_row(raw, config)
            group = _association_group(raw)
            raw_proof = canonical_cache.metadata(raw) or {}
            if kind in ("canonical", "canonical_backup"):
                authoritative.setdefault(group, []).append((migrated, _known_contexts(migrated)))
            elif (
                not raw_proof.get("known_incompatibility")
                and raw_proof.get("identity") in (None, canonical_cache.base_identity(raw))
                and (
                    raw_proof.get("status") in (None, "historical", "legacy_trusted")
                    or (raw_proof.get("status") == "migrated" and raw_proof.get("unbound_inputs"))
                )
            ):
                equivalent, enriched = _equivalent_authority(raw, authoritative.get(group, ()))
                if equivalent:
                    if enriched is not None:
                        rows.append(enriched)
                    else:
                        info["exclusions"].append(
                            {
                                "path": str(path),
                                "reason": "ambiguous_optional_enrichment",
                                "records": 1,
                                "audit_only": True,
                            }
                        )
                    continue
            original_rows.append(raw)
            register_result(on_disk, runtime.build_cache_identity_from_row(raw), raw)
            rows.append(migrated)
            key = (runtime.build_cache_identity_from_row(raw), result_variant(raw))
            current.setdefault(key, (raw, decision))
        if rows:
            frames.append(pd.DataFrame(rows))
    seen_audit = set()
    for audit_path, raw in audit_rows:
        audit_identity = (runtime.build_cache_identity_from_row(raw), result_variant(raw))
        if audit_identity in seen_audit:
            continue
        seen_audit.add(audit_identity)
        if raw.get("experiment_mode") not in CURRENT_MODES:
            info["incompatible"] += 1
            info["exclusions"].append(
                {"path": audit_path, "reason": "obsolete_methodology", "records": 1, "audit_only": True}
            )
        elif (runtime.build_cache_identity_from_row(raw), result_variant(raw)) not in current:
            info["additional_identities"] += 1
    for _, decision in current.values():
        if decision == "already_current":
            info["already_current"] += 1
        elif decision == "migratable":
            info["migratable_records"] += 1
        else:
            info["rejected_records"] += 1
    frame = (
        runtime.prepare_cache_dataframe(pd.concat(frames, ignore_index=True), config=config)
        if frames
        else pd.DataFrame(columns=runtime.get_cache_results_csv_columns(config))
    )
    lineages = _conflicting_decisions(frame.to_dict("records"))
    if lineages:
        for index, raw in frame.iterrows():
            if _decision_lineage(raw) in lineages:
                proof = copy.deepcopy(canonical_cache.metadata(raw))
                proof["known_incompatibility"] = proof.get("known_incompatibility") or "conflicting_migrated_decision"
                proof["migration_decision_conflict"] = True
                frame.loc[index, "cache_provenance"] = json.dumps(proof, sort_keys=True, allow_nan=False)
    info["unique_records"] = len(frame)
    info["new_duplicate_records"] = len(frame) - len(
        {(runtime.build_cache_identity_from_row(item), result_variant(item)) for item in frame.to_dict("records")}
    )
    info["equivalent_copies"] = len(physical_identities) - len(set(physical_identities))
    cache = runtime.deserialize_cache_dataframe(frame) if not frame.empty else ResumeCache()
    coalesce_cache(cache, _decision_conflict_keys(cache, lineages))
    coalesce_cache(on_disk, _decision_conflict_keys(on_disk, _conflicting_decisions(on_disk.values())))
    info["conflicts"] = len(cache.conflicts)
    if info["conflicts"]:
        info["error"] = "Genuinely conflicting scientific measurements remain preserved and excluded from recovery"
    if frame.empty and (info["primary_records"] or info["backup_records"] or info["corrupt"]):
        info["error"] = "No compatible validated cache records are available"
    info["migration_required"] = bool(info["migratable_records"])
    info["metrics_preserved"] = _values_preserved(original_rows, frame.to_dict("records"))
    cache.migration_on_disk = on_disk
    return primary, frame, cache, info


def _preserve_excluded_original(path, runtime):
    """Keep a single content-addressed rollback source outside active discovery."""
    if not path.is_file():
        return
    data = path.read_bytes()
    destination = (
        path.parent.parent / "Cache_Migration_Originals" / (path.name + "." + sha256(data).hexdigest() + ".original")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.read_bytes() == data:
        return str(destination)
    descriptor, temporary = runtime.tempfile.mkstemp(dir=destination.parent, prefix=".original-", suffix=".tmp")
    try:
        with runtime.os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            runtime.sync_cache_file_data(stream)
        runtime.os.replace(temporary, destination)
        runtime.sync_cache_parent_directory(str(destination))
    finally:
        runtime.remove_cache_temporary_file(temporary)
    return str(destination)


def _migrate_reference(dataset, config, *, mode="preview", runs=None, runtime=None, plan=None):
    """Preview, apply or verify one shared bulk transaction per discovered run."""
    if mode not in ("preview", "apply", "verify"):
        raise ValueError(f"Unknown migration mode: {mode}")
    started = time.monotonic()
    if runtime is None:
        from utils.stacking.cache_runtime import CacheRuntime

        runtime = CacheRuntime(config)
    discovered = discover_runs(dataset, config, runtime) if runs is None else sorted(set(runs))
    report = {
        "dataset": str(Path(dataset).resolve()),
        "mode": mode,
        "schema_version": SCHEMA_VERSION,
        "runs": [],
        "summary": {},
        "duration_seconds": 0.0,
    }
    for run in discovered:
        runtime.validate_experiment_runs(run)
        current_config = run_config(config, run)
        if not any(path.is_file() for path, _ in canonical_cache.source_paths(dataset, current_config, runtime)):
            continue
        path = canonical_cache.cache_path(dataset, current_config, runtime)
        from utils.stacking.historical_cache import snapshot_lock

        lock = runtime.cache_file_lock(str(path), exclusive=True) if mode == "apply" else snapshot_lock(path, runtime)
        with lock:
            path, frame, cache, info = plan if plan is not None else _plan_run(dataset, current_config, runtime)
            serialized = frame.to_csv(index=False).encode() if not frame.empty else None
            before_files = [_file_info(source) for source in (path, Path(str(path) + ".bak"))]
            needs_write = serialized is not None and any(
                item["sha256"] != sha256(serialized).hexdigest() for item in before_files
            )
            info["migration_required"] = info["migration_required"] or needs_write
            if mode == "apply" and needs_write and not info["metrics_preserved"]:
                raise ValueError("Migration would change known scientific result or timing values")
            if mode == "apply" and needs_write:
                preserved = set()
                for source in dict.fromkeys(info["rollback_sources"]):
                    path_to_preserve = Path(source)
                    content = _file_info(path_to_preserve)["sha256"]
                    if content not in preserved:
                        info["rollback_artifacts"].append(_preserve_excluded_original(path_to_preserve, runtime))
                        preserved.add(content)
                runtime.persist_cache_dataframe_atomically(
                    str(path), frame, None, None, config=current_config, expected_experiment_run=run
                )
                info["migrated_records"] = info["migratable_records"]
            for source, before in zip((path, Path(str(path) + ".bak")), before_files):
                after: dict[str, Any] = (
                    _file_info(source)
                    if mode in ("apply", "verify")
                    else {
                        "schema_version": SCHEMA_VERSION,
                        "rows": len(frame),
                        "columns": list(frame.columns),
                        "size_bytes": len(serialized or b""),
                        "sha256": sha256(serialized).hexdigest() if serialized else before["sha256"],
                    }
                )
                info["files"].append(
                    {
                        "path": str(source),
                        "before": before,
                        "after": after,
                        "metrics_preserved": info["metrics_preserved"],
                        "backup_consistent": (
                            (
                                path.is_file()
                                and Path(str(path) + ".bak").is_file()
                                and _file_info(path)["sha256"] == _file_info(Path(str(path) + ".bak"))["sha256"]
                            )
                            if mode in ("apply", "verify")
                            else True
                        ),
                        "would_change": needs_write,
                        "changed": mode == "apply" and needs_write,
                        "added_columns": [column for column in after["columns"] if column not in before["columns"]],
                        "removed_columns": [column for column in before["columns"] if column not in after["columns"]],
                        "renamed_columns": {
                            old: new
                            for old, new in (
                                ("precision", "weighted_precision"),
                                ("recall", "weighted_recall"),
                                ("f1_score", "weighted_f1_score"),
                            )
                            if old in before["columns"] and old not in after["columns"] and new not in before["columns"]
                        },
                        "coalesced_columns": {
                            old: new
                            for old, new in (
                                ("precision", "weighted_precision"),
                                ("recall", "weighted_recall"),
                                ("f1_score", "weighted_f1_score"),
                            )
                            if old in before["columns"] and new in before["columns"]
                        },
                    }
                )
            if mode == "verify" and needs_write:
                info["error"] = "Canonical schema or backup consistency requires migration"
            info["family"] = path.name.removesuffix(f"_Run_{run}.csv")
            report["runs"].append(info)
    summary = {
        name: sum(item[name] for item in report["runs"])
        for name in (
            "primary_records",
            "migratable_records",
            "migrated_records",
            "already_current",
            "rejected_records",
            "new_duplicate_records",
        )
    }
    files = [file for item in report["runs"] for file in item["files"]]
    summary.update(
        files_modified=sum(file["changed"] for file in files),
        files_would_change=sum(file["would_change"] for file in files),
        migration_required=any(item["migration_required"] for item in report["runs"]),
        scientific_values_modified=0,
        metrics_preserved=all(item["metrics_preserved"] for item in report["runs"]),
    )
    report["summary"] = summary
    report["duration_seconds"] = time.monotonic() - started
    return report


def preview_cache(reference, config, runtime=None):
    """Return the exact in-memory migration used by read-only recovery diagnostics."""
    if runtime is None:
        from utils.stacking.cache_runtime import CacheRuntime

        runtime = CacheRuntime(config)
    from utils.stacking.historical_cache import snapshot_lock

    path = canonical_cache.cache_path(reference, config, runtime)
    with snapshot_lock(path, runtime):
        plan = _plan_run(reference, config, runtime)
    _, _, cache, info = plan
    cache.context_config = config
    cache.synthetic_namespace = True
    cache.reconciliation = []
    cache.artifact_summaries = []
    cache.migration_report = _migrate_reference(
        reference, config, mode="preview", runs=[runtime.get_current_experiment_run(config)], runtime=runtime, plan=plan
    )
    cache.migration_report["migration_required"] = cache.migration_report["summary"]["migration_required"]
    cache.migration_on_disk.context_config = config
    cache.migration_on_disk.synthetic_namespace = True
    return cache


def _semantic_value(value):
    if value is None or (isinstance(value, float) and value != value):
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = float(value)
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _values_preserved(original, migrated):
    """Check every known source field against preserved values of that row identity.

    The shared conservative deduplicator separately retains contradictory complete
    measurements. This field audit also protects historical timing/extra metadata
    which deliberately does not form a scientific cache lookup key.
    """
    index: dict[tuple, set] = {}
    ignored = {"cache_provenance", "cache_schema_version", "_legacy_context", "_cache_origin"}
    for row in migrated:
        key = canonical_cache.base_identity(row)
        normalized_row = {**row, **measurement_values(row)}
        for field, value in normalized_row.items():
            if field not in ignored:
                normalized = _semantic_value(value)
                if normalized is not None:
                    claims = index.setdefault((key, field), set())
                    claims.add(normalized)
                    if field == "cv_method":
                        # A fully specified method also preserves the method-only
                        # claim. The inverse would discard known fold evidence.
                        shorthand = {"cv_method": "StratifiedKFold"}
                        if merge_measurements(shorthand, {"cv_method": value}):
                            if measurement_values(shorthand)["cv_method"] == value:
                                claims.add(_semantic_value("StratifiedKFold"))
    for row in original:
        key = canonical_cache.base_identity(row)
        normalized_row = {**row, **measurement_values(row)}
        for field, value in normalized_row.items():
            if field not in ignored:
                normalized = _semantic_value(value)
                if normalized is not None and normalized not in index.get((key, field), set()):
                    return False
    return True


def bind_migrated_result(reference, row, config, *, _runtime):
    """Bind unknown inputs once, under the writer lock, before reporting recovery."""
    proof = canonical_cache.metadata(row)
    if proof is None or proof["status"] != "migrated":
        raise ValueError("Only migrated results can establish a migration association")
    path = canonical_cache.cache_path(reference, config, _runtime)
    with _runtime.cache_file_lock(str(path), exclusive=True):
        frames = []
        for source in (path, Path(str(path) + ".bak")):
            if source.is_file():
                try:
                    frame, _ = _runtime.read_validated_cache_file(str(source), config=config)
                    frames.append(frame)
                except UnsupportedCacheSchemaError:
                    raise
                except (OSError, ValueError, TypeError):
                    continue
        if not frames:
            raise RuntimeError("Migrated association has no committed canonical record")
        current = _runtime.prepare_cache_dataframe(pd.concat(frames, ignore_index=True), config=config)
        observed = canonical_cache.scientific_context(config, row)
        changed = False
        adopted = None
        for index, existing in current.iterrows():
            candidate = existing.to_dict()
            recorded = canonical_cache.metadata(candidate)
            if (
                recorded is None
                or recorded["status"] != "migrated"
                or recorded.get("decision_id") != proof.get("decision_id")
            ):
                continue
            if canonical_cache.base_identity(candidate) != canonical_cache.base_identity(row):
                continue
            if canonical_cache.acceptance(candidate, config) != "migrated":
                raise ValueError("Migrated result is already associated with different scientific inputs")
            if not merge_measurements(dict(row), candidate):
                raise ValueError("Migrated association has conflicting scientific measurements")
            if adopted is not None and not merge_measurements(dict(adopted), candidate):
                raise ValueError("Migrated association has conflicting persisted measurements")
            pending = recorded.get("unbound_inputs", [])
            if pending:
                if any(not observed.get(field) for field in pending):
                    raise ValueError("Normal recovery cannot bind unavailable input provenance")
                recorded = copy.deepcopy(recorded)
                for field in pending:
                    recorded["scope"][field] = observed[field]
                recorded["unbound_inputs"] = []
                recorded["binding_kind"] = "first_matching_normal_execution"
                current.loc[index, "cache_provenance"] = json.dumps(recorded, sort_keys=True, allow_nan=False)
                changed = True
            adopted = {**candidate, "cache_provenance": recorded, "_cache_origin": str(path.resolve())}
        if adopted is None:
            raise RuntimeError("Migrated association decision disappeared before recovery")
        changed = changed or len(frames) != 2 or any(not current.equals(frame) for frame in frames)
        if changed:
            _runtime.persist_cache_dataframe_atomically(str(path), current, None, None, config=config)
        # Return the production deserializer's list/dict representation, and prove
        # the association is recoverable from both committed files before success.
        primary_frame, committed = _runtime.read_validated_cache_file(str(path), config=config)
        backup_frame, _ = _runtime.read_validated_cache_file(str(path) + ".bak", config=config)
        if not primary_frame.equals(backup_frame):
            raise RuntimeError("Migrated input association was not mirrored durably")
        coalesce_cache(committed)
        for candidate in committed.values():
            recorded = canonical_cache.metadata(candidate)
            if (
                recorded
                and recorded.get("decision_id") == proof.get("decision_id")
                and canonical_cache.base_identity(candidate) == canonical_cache.base_identity(row)
            ):
                if canonical_cache.acceptance(candidate, config) != "migrated" or recorded.get("unbound_inputs"):
                    raise RuntimeError("Committed migrated association is not recoverable")
                return {**candidate, "_cache_origin": str(path.resolve())}
        raise RuntimeError("Committed migrated association is missing or conflicting")


def _references(dataset, config, runtime):
    """Enumerate result families in this dataset's scoped cache directories only."""
    if not runtime.resolve_path_represents_directory(str(dataset)):
        return [str(dataset)]
    reference = str(dataset)
    root = runtime.resolve_dataset_root_path(reference)
    first = canonical_cache.cache_path(reference, config, runtime, experiment_run=1)
    pending = [(first.parent.parent, 0)]
    references = {reference}
    prefix = config.get("stacking", {}).get("cache_prefix", "CACHE_")
    while pending:
        parent, depth = pending.pop()
        directory = parent / first.parent.name
        if directory.is_dir():
            for path in directory.glob(prefix + "*-Stacking_Classifiers_Results*.csv*"):
                stem = path.name[len(prefix) :].split("-Stacking_Classifiers_Results", 1)[0]
                if stem and "/" not in stem and "\\" not in stem:
                    references.add(str(root / (stem + ".csv")))
        if parent.is_dir() and depth < 3:
            pending.extend(
                (child, depth + 1)
                for child in parent.iterdir()
                if child.is_dir() and child.name.startswith(("Synthetic-v1-", "HPO-v1-", "HPO-legacy-"))
            )
    families: dict[str, str] = {}
    for value in [reference, *sorted(references - {reference})]:
        families.setdefault(str(canonical_cache.cache_path(value, config, runtime, experiment_run=1)), value)
    return list(families.values())


def migrate_dataset(dataset, config, *, mode="preview", runs=None, runtime=None):
    """Migrate every legitimate result family under the selected dataset directory."""
    if runtime is None:
        from utils.stacking.cache_runtime import CacheRuntime

        runtime = CacheRuntime(config)
    started = time.monotonic()
    reports = [
        _migrate_reference(reference, config, mode=mode, runs=runs, runtime=runtime)
        for reference in _references(dataset, config, runtime)
    ]
    report = {
        "dataset": str(Path(dataset).resolve()),
        "mode": mode,
        "schema_version": SCHEMA_VERSION,
        "runs": [run for item in reports for run in item["runs"]],
        "summary": {},
        "duration_seconds": time.monotonic() - started,
    }
    numeric = (
        "primary_records",
        "migratable_records",
        "migrated_records",
        "already_current",
        "rejected_records",
        "files_modified",
        "files_would_change",
        "scientific_values_modified",
        "new_duplicate_records",
    )
    report["summary"] = {name: sum(item["summary"].get(name, 0) for item in reports) for name in numeric}
    report["summary"].update(
        migration_required=any(item["summary"]["migration_required"] for item in reports),
        metrics_preserved=all(item["summary"]["metrics_preserved"] for item in reports),
    )
    return report
