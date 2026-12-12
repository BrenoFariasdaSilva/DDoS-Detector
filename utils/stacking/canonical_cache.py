"""Canonical result storage and explicit, identity-scoped legacy authorization.

Scientific metadata travels in the same atomic CSV snapshot as its result. The
artifact namespace remains independent of the authoritative result-cache path.
"""

from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import json
import re
import copy
from collections import OrderedDict
from threading import RLock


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


def metadata(row):
    """Decode optional metadata without upgrading missing historical evidence."""
    value = row.get("cache_provenance")
    if value is None or (isinstance(value, float) and value != value) or value == "":
        return None
    if isinstance(value, str):
        value = json.loads(value)
    if (
        not isinstance(value, dict)
        or value.get("version") != 1
        or value.get("status") not in ("verified", "legacy_trusted", "historical", "migrated")
    ):
        raise ValueError("Invalid cache provenance")
    if value["status"] in ("verified", "legacy_trusted", "migrated"):
        context = value.get("context") if value["status"] == "verified" else value.get("scope")
        if not isinstance(context, dict) or not isinstance(value.get("identity"), str):
            raise ValueError("Invalid cache provenance context or identity")
    if value["status"] == "migrated":
        if (
            not isinstance(value.get("available_evidence"), dict)
            or not isinstance(value.get("unbound_inputs"), list)
            or any(field not in ("original", "synthetic", "pca_policy") for field in value["unbound_inputs"])
            or len(value["unbound_inputs"]) != len(set(value["unbound_inputs"]))
            or not isinstance(value.get("decision_id"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", value["decision_id"])
            or value.get("association_kind") != "owner_authorized_schema_migration"
        ):
            raise ValueError("Invalid migrated cache association")
    if value["status"] == "historical" and not isinstance(value.get("available_evidence"), dict):
        raise ValueError("Invalid historical cache evidence")
    json.dumps(value, allow_nan=False)
    return value


def scientific_context(config, row):
    """Describe available scientific inputs, excluding operational settings."""
    settings = config.get("stacking", {})
    identity = settings.get("_synthetic_identity", {})
    evaluation = config.get("evaluation", {})
    result = {
        "contract": "stacking-evaluation-v1",
        "original": identity.get("original", settings.get("_cache_original_sources")),
        "seed": evaluation.get("random_state", 42),
        "preprocessing": {
            "numeric_only": True,
            "drop_nonfinite": True,
            "remove_zero_variance": True,
            "scaler": "StandardScaler",
            "test_size": 0.2,
            "stratified": True,
            "target": "last_column",
        },
        "evaluation": {"random_state": evaluation.get("random_state", 42)},
    }
    if row.get("experiment_mode") != "original_only":
        result.update(
            synthetic=identity.get("synthetic"),
            allocation=identity.get(
                "allocation", {"policy": "proportional", **settings.get("augmentation_allocation", {})}
            ),
            selection=identity.get("selection", settings.get("augmentation_selection", "legacy")),
        )
    if row.get("feature_set") == "PCA Components":
        optimized_basis = bool(settings.get("hpo_context") or settings.get("_cache_scoped_hpo_active"))
        result["pca_policy"] = {
            "n_components": row.get("n_features"),
            "whiten": False,
            "svd_solver": "full" if optimized_basis else "auto",
            "random_state": 42 if optimized_basis else None,
        }
    basis = identity.get("features", [])
    indices = {"GA Features": 0, "PCA Components": 1, "RFE Features": 2, "Extra Trees Features": 3}
    index = indices.get(row.get("feature_set"))
    if isinstance(basis, list) and index is not None and len(basis) > index:
        result["feature_basis"] = basis[index]
    return result


def provenance_token(row):
    """Keep verified populations distinct from owner-authorized unknown provenance."""
    proof = metadata(row)
    return (
        "legacy"
        if proof is None or (proof["status"] == "historical" and not proof.get("available_evidence"))
        else digest(
            {
                "status": proof["status"],
                "context": proof.get("context", proof.get("scope", proof.get("available_evidence"))),
            }
        )
    )


def base_identity(row):
    """Bind authorization to all available structural fields, independently of scores."""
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


def computed_provenance(row, config):
    """Record execution evidence, withholding verified status if inputs are unknown."""
    context = scientific_context(config, row)
    audit = {
        "hpo_context": config.get("stacking", {}).get("hpo_context"),
        "hpo_legacy_context": config.get("stacking", {}).get("hpo_legacy_context"),
    }
    complete = bool(context.get("original")) and (
        row.get("experiment_mode") == "original_only" or bool(context.get("synthetic"))
    )
    if not complete:
        return {
            "version": 1,
            "status": "historical",
            "identity": base_identity(row),
            "available_evidence": {
                key: value
                for key, value in context.items()
                if value is not None and not (key in ("original", "synthetic") and not value)
            },
            "audit": {**audit, "origin": "computed_without_input_proof"},
        }
    return {"version": 1, "status": "verified", "identity": base_identity(row), "context": context, "audit": audit}


def legacy_authorization(row, config):
    """Persist explicit owner authorization without inventing historical provenance."""
    return {
        "version": 1,
        "status": "legacy_trusted",
        "identity": base_identity(row),
        "scope": scientific_context(config, row),
        "authorization": "stacking.trust_legacy_cache",
        "historical_provenance": "unavailable",
        "available_evidence": {**(metadata(row) or {}).get("available_evidence", {}), **row.get("_legacy_context", {})},
        "prior_recorded_context": (metadata(row) or {}).get("context", (metadata(row) or {}).get("scope")),
    }


def acceptance(row, config):
    """Distinguish unavailable provenance, owner authorization and contradictions."""
    try:
        proof = metadata(row)
    except (ValueError, TypeError):
        return "invalid_or_corrupt"
    trust = config.get("stacking", {}).get("trust_legacy_cache", True) is True
    if proof is not None and proof.get("known_incompatibility"):
        return "incompatible_scientific_identity"
    if proof is not None and proof["status"] == "migrated":
        if proof["identity"] != base_identity(row):
            return "incompatible_scientific_identity"
        expected = scientific_context(config, row)
        missing = False
        for context in (proof.get("available_evidence", {}), proof["scope"]):
            for key, recorded in context.items():
                if key not in expected:
                    continue
                if expected[key] is None:
                    missing = True
                elif digest(expected[key]) != digest(recorded):
                    return "incompatible_scientific_identity"
        if row.get("experiment_mode") == "original_training_augmented_training":
            # A migration association or a later input binding cannot attest to
            # the population that produced an earlier augmented measurement.
            evidence = proof["available_evidence"]
            required = {"original", "synthetic", "seed", "allocation", "selection"}
            if row.get("feature_set") == "PCA Components":
                required.add("pca_policy")
            if "prior_provenance" in proof:
                prior = proof["prior_provenance"]
                embedded = (
                    prior.get("available_evidence")
                    if isinstance(prior, dict) and prior.get("status") == "historical"
                    else None
                )
                if not isinstance(embedded, dict) or any(embedded.get(field) is None for field in required):
                    return "legacy_trusted" if trust else "unresolved_historical_provenance"
                if any(digest(embedded[field]) != digest(evidence.get(field)) for field in required):
                    return "incompatible_scientific_identity"
            if any(evidence.get(field) is None for field in required) or not all(
                evidence.get(field) for field in ("original", "synthetic")
            ):
                return "legacy_trusted" if trust else "unresolved_historical_provenance"
        if missing:
            return "legacy_trusted" if trust else "unresolved_provenance"
        return "migrated"
    if proof is not None and proof["status"] == "historical":
        if proof.get("identity") is not None and proof["identity"] != base_identity(row):
            return "incompatible_scientific_identity"
        evidence = proof.get("available_evidence", {})
        expected = scientific_context(config, row)
        if any(
            expected.get(key) is not None and digest(expected[key]) != digest(value) for key, value in evidence.items()
        ):
            return "incompatible_scientific_identity"
        if any(expected.get(key) is None and value is not None for key, value in evidence.items()):
            return "unresolved_provenance"
        return "legacy_trusted" if trust else "unverified_provenance"
    if proof is None:
        evidence = row.get("_legacy_context", {}) if row.get("experiment_mode") == "original_only" else {}
        expected = scientific_context(config, row)
        if any(expected.get(k) is not None and digest(expected[k]) != digest(v) for k, v in evidence.items()):
            return "incompatible_scientific_identity"
        if any(expected.get(k) is None and v is not None for k, v in evidence.items()):
            return "unresolved_provenance"
        return "legacy_trusted" if trust else "unverified_provenance"
    available = proof.get("available_evidence", {})
    if "seed" in available and available["seed"] != config.get("evaluation", {}).get("random_state", 42):
        return "incompatible_scientific_identity"
    if proof.get("identity") != base_identity(row):
        return "incompatible_scientific_identity"
    context = scientific_context(config, row)
    # A dry plan lacking input fingerprints cannot certify an existing population.
    recorded = proof.get("context") if proof["status"] == "verified" else proof.get("scope")
    if not isinstance(recorded, dict):
        return "invalid_or_corrupt"
    missing = False
    historical_missing = False
    for field in set(recorded) | set(context):
        old, new = recorded.get(field), context.get(field)
        if old is not None and new is not None and digest(old) != digest(new):
            return "incompatible_scientific_identity"
        if old is not None and new is None:
            missing = True
        if old is None and new is not None:
            historical_missing = True
    if (
        proof["status"] == "verified"
        and row.get("experiment_mode") == "original_training_augmented_training"
        and (historical_missing or not all(recorded.get(field) for field in ("original", "synthetic")))
    ):
        return "legacy_trusted" if trust else "unresolved_historical_provenance"
    if missing:
        return "legacy_trusted" if trust else "unresolved_provenance"
    if historical_missing:
        return "legacy_trusted" if trust else "unverified_provenance"
    if proof["status"] == "legacy_trusted":
        return "legacy_trusted" if trust else "unverified_provenance"
    return "verified"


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
            authorized = (metadata(row) or {}).get("status") == "migrated"
            return "compatible" if authorized or config is None else "unresolved_class_mapping"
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


_SNAPSHOTS: OrderedDict = OrderedDict()
_SNAPSHOT_LOCK = RLock()


def read_snapshot(path, config, runtime):
    """Reuse immutable bounded snapshots, invalidating replacement or receipt changes."""

    def revision(source):
        try:
            stat = source.stat()
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        except FileNotFoundError:
            return None

    receipt = Path(str(path) + ".provenance.json")
    observed = revision(path), revision(receipt)
    key = (
        str(path.resolve()),
        observed,
        runtime.get_current_experiment_run(config),
        id(runtime.read_validated_cache_file),
    )
    with _SNAPSHOT_LOCK:
        if key in _SNAPSHOTS:
            _SNAPSHOTS.move_to_end(key)
            return copy.deepcopy(_SNAPSHOTS[key])
        before = path.read_bytes()
        frame, rows = runtime.read_validated_cache_file(
            str(path), config=config, expected_experiment_run=runtime.get_current_experiment_run(config)
        )
        if receipt.is_file():
            evidence = json.loads(receipt.read_text())
            if evidence.get("cache_sha256") == sha256(before).hexdigest() and evidence.get(
                "experiment_run"
            ) == runtime.get_current_experiment_run(config):
                descriptor = evidence.get("identity", {})
                for row in rows.values():
                    available = {k: descriptor[k] for k in ("original", "seed") if k in descriptor}
                    if row.get("experiment_mode") != "original_only":
                        available.update(
                            {k: descriptor[k] for k in ("synthetic", "allocation", "selection") if k in descriptor}
                        )
                    row["_legacy_context"] = available
        if observed != (revision(path), revision(receipt)):
            raise RuntimeError("Cache changed during reconciliation")
        counts = frame.attrs.get(
            "cache_source_counts", {"read": len(frame), "valid": len(frame), "invalid": 0, "duplicates": 0}
        )
        _SNAPSHOTS[key] = copy.deepcopy((before, rows, counts))
        while len(_SNAPSHOTS) > 64:
            _SNAPSHOTS.popitem(last=False)
        return before, rows, counts


def reconcile(reference, config, runtime, current=None):
    """Read and deduplicate scoped snapshots with no writes or model operations."""
    from utils.stacking.cache_identity import (
        ResumeCache,
        register_result,
        result_variant,
        merge_measurements,
        coalesce_cache,
    )
    from utils.stacking.synthetic_provenance import assert_synthetic_namespace

    assert_synthetic_namespace(config)
    from utils.stacking.historical_cache import snapshot_lock

    output = ResumeCache()
    output.context_config = config
    output.synthetic_namespace = True
    output.reconciliation = []
    output.artifact_summaries = []
    seen: dict[tuple, dict] = {}
    blocked: set[tuple] = set()
    sources = source_paths(reference, config, runtime)
    for path, kind in sources:
        if current is not None and kind.startswith("canonical"):
            continue
        if not path.is_file():
            continue
        try:
            source_primary = Path(str(path).split(".backup_", 1)[0].removesuffix(".bak")).resolve()
            current_primary = cache_path(reference, config, runtime).resolve()
            lock = (
                nullcontext()
                if current is not None and source_primary == current_primary
                else snapshot_lock(path, runtime)
            )
            with lock:
                before, rows, counts = read_snapshot(path, config, runtime)
            output.artifact_summaries.append({"path": str(path), "kind": kind, **counts})
            for key, row in rows.items():
                row["_cache_origin"] = str(path.resolve())
                identity = (key[:8], result_variant(row)[:-1])
                status = acceptance(row, config)
                if identity in seen:
                    status = (
                        "duplicate_equivalent" if merge_measurements(seen[identity], row) else "conflicting_duplicate"
                    )
                    if status == "conflicting_duplicate":
                        blocked.add(identity)
                else:
                    seen[identity] = dict(row)
                    register_result(output, key[:8], seen[identity])
                output.reconciliation.append(
                    {
                        "path": str(path),
                        "kind": kind,
                        "row": row,
                        "row_id": digest([sha256(before).hexdigest(), str(key)]),
                        "status": status,
                    }
                )
        except (OSError, ValueError, TypeError, RuntimeError, KeyError) as error:
            output.reconciliation.append(
                {"path": str(path), "kind": kind, "status": "invalid_or_corrupt", "error": str(error)}
            )
    if current is not None:
        output.artifact_summaries.extend(getattr(current, "artifact_summaries", []))
        current_path = cache_path(reference, config, runtime)
        for key, row in current.items():
            row["_cache_origin"] = str(current_path.resolve())
            register_result(output, key[:8], row)
            output.reconciliation.append(
                {
                    "path": str(current_path),
                    "kind": "canonical_union",
                    "row": row,
                    "row_id": digest([str(key), base_identity(row)]),
                    "status": acceptance(row, config),
                }
            )
    conflicting_decisions = {
        base_identity(row) for row in output.values() if (metadata(row) or {}).get("migration_decision_conflict")
    }
    blocked.update(
        (key[:8], result_variant(row)[:-1])
        for key, row in output.items()
        if base_identity(row) in conflicting_decisions
    )
    coalesce_cache(output, blocked)
    if current is not None and not config.get("execution", {}).get("cache_recovery_only", False):

        def authorize(row):
            status = acceptance(row, config)
            if status == "migrated":
                from utils.stacking.cache_migration import bind_migrated_result

                bound = bind_migrated_result(reference, row, config, _runtime=runtime)
                row.update(bound)
                return
            if status == "legacy_trusted":
                proof = metadata(row)
                if proof is None or proof["status"] != "legacy_trusted":
                    authorized = dict(row)
                    authorized["cache_provenance"] = legacy_authorization(row, config)
                    runtime.persist_cache_result_entry(reference, authorized, None, config=config)
                    row.update(authorized)
                return
            if status != "verified":
                return
            canonical = str(cache_path(reference, config, runtime).resolve())
            if row.get("_cache_origin") != canonical:
                authorized = dict(row)
                runtime.persist_cache_result_entry(reference, authorized, None, config=config)
                authorized["_cache_origin"] = canonical
                row.update(authorized)

        output.authorize_legacy = authorize
    return output
