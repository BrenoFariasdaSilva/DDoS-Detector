"""Read-only recovery planning using the production grid and cache matcher.

Original-only cache rows can supply legacy population metadata when independent
input summaries are unavailable. This is structural evidence, never input proof.
Feature-selection artifacts and estimator settings remain independently checked.
"""

from collections import defaultdict
from contextlib import redirect_stdout
import copy
import csv
from functools import partial
import inspect
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

from utils.hpo_stacking import MODE
from utils.stacking import canonical_cache, feature_artifact_loading, run_configuration
from utils.stacking.cache_identity import ResumeCache, bind_task_models, parameters_match
from utils.stacking.dataset_hpo import deferred_scoped_candidates
from utils.stacking.grid_planning import select_configured_grid
from utils.stacking.planning import models_for_feature
from utils.stacking.synthetic_inputs import find_data_augmentation_file
from utils.stacking.synthetic_provenance import (
    describe_source_bytes,
    describe_synthetic_source,
    input_identity,
    original_identity,
    source_revisions,
)

FIELDS = (
    "canonical",
    "skipped",
    "eligible",
    "historical_candidates",
    "verified",
    "migrated",
    "legacy_trusted",
    "on_disk_recovered",
    "after_migration_recovered",
    "recovered",
    "planned_recovered",
    "historical_variants",
    "pending",
    "unresolved",
    "incompatible",
    "incompatible_tasks",
    "corrupt",
    "corrupt_sources",
    "conflicting",
    "duplicates",
)


def _quiet_runtime(runtime):
    """Bind metadata readers to inert notification seams without mutating global runtime state."""
    facade = SimpleNamespace(**vars(runtime))
    facade.send_exception_via_telegram = lambda *args, **kwargs: None
    facade.send_telegram_message = lambda *args, **kwargs: None
    facade.get_models = runtime.classifier_catalog.enabled_stacking_prototypes
    facade.verify_filepath_exists = lambda path: Path(path).exists()
    facade.verbose_output = lambda *args, **kwargs: None
    facade.get_files_to_process = partial(
        runtime.dataset_discovery.get_files_to_process,
        BackgroundColors=runtime.BackgroundColors,
        CONFIG=runtime.CONFIG,
        send_exception_via_telegram=facade.send_exception_via_telegram,
        verbose_output=facade.verbose_output,
        verify_filepath_exists=facade.verify_filepath_exists,
    )
    facade.order_files_by_size_descending = partial(
        runtime.dataset_discovery.order_files_by_size_descending,
        BackgroundColors=runtime.BackgroundColors,
        CONFIG=runtime.CONFIG,
        send_exception_via_telegram=facade.send_exception_via_telegram,
    )
    facade.find_data_augmentation_file = partial(
        find_data_augmentation_file,
        BackgroundColors=runtime.BackgroundColors,
        CONFIG=runtime.CONFIG,
        resolve_format_extension=runtime.resolve_format_extension,
        send_exception_via_telegram=facade.send_exception_via_telegram,
        verbose_output=facade.verbose_output,
    )
    for name, function in vars(feature_artifact_loading).items():
        if inspect.isfunction(function) and "_runtime" in inspect.signature(function).parameters:
            setattr(facade, name, partial(function, _runtime=facade))
    module = runtime.classifier_hyperparameters
    for name in ("extract_hyperparameter_optimization_results", "build_optimized_hyperparameter_models"):
        function = getattr(module, name)
        callbacks = {
            key: getattr(facade, key)
            for key, parameter in inspect.signature(function).parameters.items()
            if parameter.kind == inspect.Parameter.KEYWORD_ONLY
        }
        setattr(facade, name, partial(function, **callbacks))
    return facade


def _references(config, runtime):
    """Resolve explicit inputs without preparing any matrices or creating output paths."""
    execution = config.get("execution", {})
    value = execution.get("dataset_path") or execution.get("csv_file")
    if not value:
        raise ValueError("--cache-recovery-only requires --dataset-path or --csv")
    path = Path(value).expanduser()
    if not path.exists():
        raise ValueError(f"Dataset path does not exist: {path}")
    if path.is_dir() and execution.get("csv_file"):
        selected = Path(execution["csv_file"]).expanduser()
        if not selected.is_file() or not selected.resolve().is_relative_to(path.resolve()):
            raise ValueError(f"CSV input is missing or outside the requested dataset: {selected}")
        path = selected
    if path.is_file():
        config["execution"]["csv_file"] = str(path)
    elif not path.is_dir():
        raise ValueError(f"Dataset input must be a regular file or directory: {path}")
    mode = execution.get("execution_mode", "combined_files")
    refs = []
    if mode in ("combined_files", "both"):
        refs.append((str(path if path.is_dir() else path.parent), "combined_files"))
    if mode in ("separate_files", "both"):
        paths = _original_paths(str(path), "separate_files", config, _quiet_runtime(runtime))
        refs.extend((name, "separate_files") for name in paths)
        if not paths and mode == "separate_files":
            raise ValueError("No separate-file inputs found; supply an existing --csv or dataset file")
    return refs


def _original_paths(reference, mode, config, reader):
    if mode == "separate_files" and Path(reference).is_file():
        return [reference]
    override = config.get("execution", {}).get("csv_file")
    if override:
        return [str(Path(override).expanduser())]
    if Path(reference).is_file():
        return [reference]
    extension = reader.resolve_format_extension(config.get("stacking", {}).get("dataset_file_format", "csv"))
    files = reader.get_files_to_process(reference, file_extension=extension, config=config)
    return reader.order_files_by_size_descending(files, config=config)


def _source_paths(reference, mode, config, reader):
    original = _original_paths(reference, mode, config, reader)
    augmented = config.get("stacking", {}).get("methods", {}).get("augmentation", True) and config.get(
        "execution", {}
    ).get("test_data_augmentation", False)
    synthetic = [reader.find_data_augmentation_file(path, config=config) for path in original] if augmented else []
    return original, [path for path in synthetic if path]


def _observe_inputs(paths, reference, digests, *, emit):
    """Stream the ordered populations once, retaining descriptors and errors only."""
    observed, failures, revisions = {}, {}, {}
    for kind, files, describe in zip(
        ("original", "synthetic"), paths, (describe_source_bytes, describe_synthetic_source)
    ):
        try:
            if not files:
                failures[kind] = f"missing_{kind}_sources"
                continue
            before = source_revisions(files, synthetic=(kind == "synthetic"))
            if emit:
                size = sum(revision[2] for _, revision, _ in before)
                print(
                    f"[CACHE INPUT SCAN] {reference} | {kind} | {len(files)} files | {size} bytes | streaming SHA-256",
                    file=sys.stderr,
                    flush=True,
                )
            records = [describe(path, digests=digests) for path in files]
            if source_revisions(files, synthetic=(kind == "synthetic")) != before:
                raise RuntimeError(f"{kind.capitalize()} inputs changed during hashing: {reference}")
            observed[kind] = records
            revisions[kind] = before
        except (OSError, RuntimeError, ValueError) as error:
            failures[kind] = f"{kind}_source_{type(error).__name__}: {error}"
    return observed, failures, revisions


def _consistent(rows, getter):
    """Accept a metadata value only when all independent records agree."""
    values = {json.dumps(getter(row), sort_keys=True): getter(row) for row in rows}
    return next(iter(values.values())) if len(values) == 1 else None


def _population(reference, rows, mode, runtime):
    """Infer bounded legacy schema and split cardinality from original-only measurements."""
    originals = [
        row
        for row in rows
        if row.get("experiment_mode") == "original_only"
        and not runtime.is_lstm_classifier_name(row.get("model_name"))
        and row.get("execution_mode") == mode
        and os.path.abspath(str(row.get("dataset", ""))) == os.path.abspath(reference)
    ]
    full = [row for row in originals if row.get("feature_set") == "Full Features"]
    names = _consistent(full, lambda row: row["features_list"]) if full else None
    count = _consistent(originals, lambda row: int(row["n_samples_train"]) + int(row["n_samples_test"]))
    attacks = (
        _consistent(
            originals,
            lambda row: sorted(
                json.loads(row["attack_types_combined"])
                if isinstance(row.get("attack_types_combined"), str)
                else row.get("attack_types_combined") or []
            ),
        )
        if mode == "combined_files"
        else None
    )
    if names is None and Path(reference).is_file() and Path(reference).suffix.lower() == ".csv":
        names = runtime.feature_columns_without_lstm_metadata(
            [
                column
                for column in runtime.pd.read_csv(reference, nrows=0).columns
                if column not in ("attack_type", "Label", "label")
            ]
        )
    return names or [], count, attacks


def _features(reference, config, names, runtime):
    """Use the same saved selector artifacts and normalization as normal execution."""
    if not names:
        features = config.get("stacking", {}).get("feature_sets_config", {})
        enabled = [
            ("Full Features", "use_full"),
            ("Extra Trees Features", "use_extra_trees"),
            ("GA Features", "use_ga"),
            ("PCA Components", "use_pca"),
            ("RFE Features", "use_rfe"),
        ]
        modes = [name for name, key in enabled if features.get(key, True)]
        if not config.get("stacking", {}).get("methods", {}).get("feature_selection", True):
            modes = ["Full Features"]
        return modes, {name: {"feature_names": [], "feature_count": 0} for name in modes}, None
    if not config.get("stacking", {}).get("methods", {}).get("feature_selection", True):
        return ["Full Features"], runtime.build_feature_process_metadata(names, None, None, None, None), [None] * 4
    reader = _quiet_runtime(runtime)
    artifact_reference = str(Path(reference) / "metadata.csv") if Path(reference).is_dir() else reference
    ga, pca, rfe, extra = reader.load_feature_selection_results(artifact_reference, config)
    if not config.get("stacking", {}).get("methods", {}).get("feature_selection", True):
        ga, pca, rfe, extra = None, None, None, None
    ga, rfe, extra = runtime.feature_matrix_preparation.sanitize_and_verify_feature_selections(
        ga,
        rfe,
        extra,
        names,
        config,
        CONFIG=config,
        sanitize_feature_names=partial(runtime.feature_names.sanitize_feature_names, scalar_string=True),
        send_exception_via_telegram=lambda *args: None,
        verbose_output=lambda *args, **kwargs: None,
        verify_selected_features_exist=runtime.verify_selected_features_exist,
    )
    modes = runtime.list_grid_feature_modes(ga, pca, rfe, extra, names, config=config)
    basis = runtime.normalize_metadata_for_json([ga, pca, rfe, extra])
    return modes, runtime.build_feature_process_metadata(names, ga, pca, rfe, extra), basis


def _row_detail(row, status, reason, source=None, *, config=None):
    """Keep detailed reports bounded to identity, source and decision fields."""
    fields = (
        "experiment_run",
        "execution_mode",
        "feature_set",
        "model_name",
        "augmentation_ratio",
        "hyperparameters_enabled",
    )
    from utils.stacking.cache_identity import scientific_parameters

    parameters = row.get("hyperparameters")
    identity = canonical_cache.base_identity(row) if "dataset" in row and parameters else None
    recorded = canonical_cache.provenance_token(row) if identity else None
    return {
        **{name: row.get(name) for name in fields},
        "status": status,
        "reason": reason,
        "source": source,
        "task_identity_sha256": identity,
        "recorded_provenance_sha256": recorded if recorded != "legacy" else None,
        "result_identity_sha256": canonical_cache.digest([identity, recorded]) if identity else None,
        "current_context_sha256": (
            canonical_cache.digest(canonical_cache.scientific_context(config, row)) if config is not None else None
        ),
        "effective_parameters_sha256": (
            canonical_cache.digest(scientific_parameters(parameters)) if parameters else None
        ),
    }


def _mismatch(task, row, config, runtime):
    """Explain available scientific contradictions without replacing the production matcher."""
    reasons = []
    policy = canonical_cache.acceptance(row, config)
    if policy not in ("verified", "migrated", "legacy_trusted"):
        reasons.append(policy)
    if policy == "incompatible_scientific_identity":
        proof = canonical_cache.metadata(row)
        recorded = (proof or {}).get("context") or (proof or {}).get("scope") or row.get("_legacy_context", {})
        current = canonical_cache.scientific_context(config, row)
        if isinstance(recorded, dict):
            reasons.extend(
                "provenance." + field
                for field, value in recorded.items()
                if value is not None
                and current.get(field) is not None
                and canonical_cache.digest(value) != canonical_cache.digest(current[field])
            )
    if os.path.abspath(row["dataset"]) != os.path.abspath(task["dataset"]):
        reasons.append("dataset_identity")
    if row.get("experiment_run") != task["experiment_run"]:
        reasons.append("experiment_run")
    if row.get("features_list") != task["expected_feature_names"]:
        reasons.append("ordered_features")
    if row.get("n_features") != task["expected_n_features"]:
        reasons.append("feature_count")
    if "expected_model" in task and not parameters_match(task, row):
        reasons.append("effective_estimator_parameters")
    if not runtime.is_lstm_classifier_name(task["classifier_name"]):
        for field in ("n_samples_train", "n_samples_test"):
            if task.get("expected_" + field) is not None and row.get(field) != task["expected_" + field]:
                reasons.append(field)
        if task.get("original_train_count") is not None:
            original = task["original_train_count"]
            if not original < row["n_samples_train"] <= original + round(original * task["augmentation_ratio"]):
                reasons.append("augmented_training_cardinality")
    return ",".join(reasons) or "conflicting_or_incomplete_result"


def _run(reference, mode, config, runtime, population_rows, cache, paths, observed, source_errors):
    """Apply the production plan and matcher to one logical run."""
    rows = list(cache.values())
    run_index = runtime.get_current_experiment_run(config)
    names, count, attacks = _population(reference, population_rows, mode, runtime)
    modes, metadata, basis = _features(paths[0][0] if paths[0] else reference, config, names, runtime)
    methods = config.get("stacking", {}).get("methods", {})
    reader = _quiet_runtime(runtime)
    config.setdefault("stacking", {})["_hpo_target_features"] = {
        name: entry["feature_names"] for name, entry in metadata.items()
    }
    config["stacking"]["_hpo_feature_modes"] = modes
    original = original_identity(observed["original"]) if "original" in observed else None
    config["stacking"]["_cache_original_sources"] = original
    hp_runs: list[tuple] = [(False, reader.get_models(config=config), {})]
    hpo_output = io.StringIO()
    # Per-file scoped HPO derives split indices and may select a different PCA basis
    # from the cleaned frame. The combined HPO reader needs only compact metadata.
    per_file_policy = (
        mode == "separate_files"
        and config["stacking"].get("hpo_artifact_policy", reader.HPO_DEFAULT_POLICY) in reader.HPO_SCOPED_POLICIES
    )
    scoped_pca = False
    deferred: dict[str, list[str]] = {}
    if methods.get("hyperparameter_optimization", True):
        optimized, parameters = {}, {}
        with redirect_stdout(hpo_output):
            if not per_file_policy:
                optimized, parameters = reader.build_optimized_hyperparameter_models(reference, config=config)
                deferred = config["stacking"].get("_cache_hpo_unresolved", {})
            elif (
                config.get("evaluation", {}).get("random_state", 42) == 42
                and config.get("evaluation", {}).get("test_size", 0.2) == 0.2
            ):
                selected_ids = config["stacking"].get("hpo_experiment_ids", [])
                if not isinstance(selected_ids, list) or any(not isinstance(value, str) for value in selected_ids):
                    raise ValueError("stacking.hpo_experiment_ids must be a list of experiment IDs")
                selected_rows = [
                    row
                    for row in reader.read_hpo_rows(reference, config)
                    if not selected_ids or row["experiment_id"] in selected_ids
                ]
                config["stacking"]["_cache_scoped_hpo_active"] = bool(selected_rows)
                candidates = deferred_scoped_candidates(
                    reference, config, hp_runs[0][1], config["stacking"]["_hpo_target_features"], selected_rows
                )
                scoped_pca = any(
                    strategy == "pca" and components != (basis[1] if basis is not None else None)
                    for _, strategy, components in candidates
                )
                exact = config["stacking"].get("hpo_artifact_policy") == "exact"
                for feature_mode in modes:
                    deferred[feature_mode] = [
                        name
                        for name in hp_runs[0][1]
                        if any(
                            candidate == name and (not exact or MODE[strategy] == feature_mode)
                            for candidate, strategy, _ in candidates
                        )
                    ]
        if any(deferred.values()):
            optimized = {
                "__hpo_by_feature__": {
                    mode: {
                        **models_for_feature(optimized, mode),
                        **{name: hp_runs[0][1][name] for name in deferred.get(mode, [])},
                    }
                    for mode in modes
                }
            }
        if optimized:
            hp_runs.append((True, optimized, parameters))
    augmented = methods.get("augmentation", True) and config.get("execution", {}).get("test_data_augmentation", False)
    ratios = config.get("stacking", {}).get("augmentation_ratios", []) if augmented else []
    grid = select_configured_grid(
        hp_runs,
        ratios,
        modes,
        methods.get("stacking", True),
        config,
        build_plan=runtime.build_evaluation_plan,
        retain_ensemble=runtime.retain_stacking_classifier_plan,
        apply_only=runtime.apply_only_combination_rules,
        format_only_summary=runtime.format_only_summary_line,
        apply_skip=runtime.apply_skip_combination_rules,
        get_run=runtime.get_current_experiment_run,
        warn=lambda message: None,
    )
    if paths[1] and any(item[2] is not None for item in grid.plan):
        config["stacking"]["_synthetic_identity"] = input_identity(config, original, observed.get("synthetic"), basis)
    tasks = runtime.build_feature_process_plan(
        grid.plan,
        metadata,
        count or 0,
        reference,
        mode,
        run_index,
        grid.skip_summary.get("global_ids"),
        grid.skip_summary.get("canonical_total"),
    )
    bind_task_models(
        tasks, {enabled: models for enabled, models, _ in hp_runs}, runtime.serialize_effective_estimator_parameters
    )
    summary: dict[str, Any] = dict.fromkeys(FIELDS, 0)
    summary.update(
        dataset=reference,
        mode=mode,
        run=run_index,
        seed=config.get("evaluation", {}).get("random_state", 42),
        canonical=grid.skip_summary["canonical_total"],
        skipped=grid.skip_summary["skipped"],
        eligible=len(tasks),
    )
    ledger = cache.reconciliation
    summary["duplicates"] = sum(entry["status"] == "duplicate_equivalent" for entry in ledger)
    summary["conflicting"] = sum(entry["status"] == "conflicting_duplicate" for entry in ledger)
    summary["corrupt_sources"] = sum(
        entry["status"] == "invalid_or_corrupt" and entry.get("row") is None for entry in ledger
    )
    summary["corrupt"] = sum(source.get("invalid", 0) for source in cache.artifact_summaries)
    summary["historical_candidates"] = len(rows)
    details = []
    on_disk_cache = getattr(cache, "migration_on_disk", cache)
    raw_index: dict[tuple, list] = defaultdict(list)
    for identity, row in on_disk_cache.items():
        raw_index[identity[:8]].append((identity, row))
    candidate_index: dict[tuple, list] = defaultdict(list)
    source_index: dict[tuple, str] = {}
    source_by_base: dict[str, str] = {}
    for identity, row in cache.items():
        candidate_index[identity[:8]].append((identity, row))
    for entry in ledger:
        if entry.get("row") is not None:
            row = entry["row"]
            token = (canonical_cache.digest(canonical_cache.base_identity(row)), canonical_cache.provenance_token(row))
            source_index.setdefault(token, entry["path"])
            source_by_base.setdefault(token[0], entry["path"])
    matched_identities = set()
    eligible_keys = set()
    summary["plan_complete"] = bool(names) and not any(deferred.values()) and (not ratios or bool(paths[1]))
    summary["configured_grid_upper_bound"] = not summary["plan_complete"]
    for task in tasks:
        key = runtime.build_resume_cache_key(
            mode,
            task["data_source_label"],
            task["experiment_mode"],
            task["augmentation_ratio"],
            attacks,
            task["feature_set"],
            task["classifier_name"],
            task["hyperparameters_enabled"],
        )
        eligible_keys.add(key)
        if not names:
            summary["unresolved"] += 1
            details.append(
                _row_detail(
                    {**task, "model_name": task["classifier_name"]},
                    "unresolved",
                    "input_schema_unavailable_configured_grid_upper_bound",
                )
            )
            continue
        selected = candidate_index.get(key, [])
        candidates = [row for _, row in selected]
        statuses = {canonical_cache.acceptance(row, config) for row in candidates}
        if statuses == {"incompatible_scientific_identity"}:
            summary["incompatible_tasks"] += 1
            reason = ";".join(sorted({_mismatch(task, row, config, runtime) for row in candidates}))
            details.append(_row_detail({**task, "model_name": task["classifier_name"]}, "incompatible", reason))
            continue
        pca_basis_unresolved = candidates and scoped_pca and task["feature_set"] == "PCA Components"
        if (task["hyperparameters_enabled"] and task["classifier_name"] in deferred.get(task["feature_set"], ())) or (
            pca_basis_unresolved
        ):
            summary["unresolved"] += 1
            details.append(
                _row_detail(
                    {**task, "model_name": task["classifier_name"]},
                    "unresolved",
                    "per_file_hpo_requires_independent_cleaned_split_evidence",
                )
            )
            continue
        if candidates and (
            count is None
            or not metadata[task["feature_set"]]["feature_names"]
            or (mode == "combined_files" and attacks is None)
        ):
            summary["unresolved"] += 1
            details.append(
                _row_detail(
                    {**task, "model_name": task["classifier_name"]},
                    "unresolved",
                    "missing_independent_population_or_feature_metadata",
                )
            )
            continue
        scoped = ResumeCache(selected)
        scoped.context_config = config
        scoped.synthetic_namespace = cache.synthetic_namespace
        scoped.conflicts = getattr(cache, "conflicts", set())
        match = runtime.feature_process_cache_result(task, scoped, attacks)
        if match is not None:
            matched_identities.add(canonical_cache.base_identity(match))
            status = canonical_cache.acceptance(match, config)
            summary[status] += 1
            summary["recovered"] += 1
            summary["after_migration_recovered"] += 1
            raw_selected = raw_index.get(key, [])
            raw_scoped = ResumeCache(raw_selected)
            raw_scoped.context_config = config
            raw_scoped.synthetic_namespace = getattr(on_disk_cache, "synthetic_namespace", True)
            raw_scoped.conflicts = getattr(on_disk_cache, "conflicts", set())
            if runtime.feature_process_cache_result(task, raw_scoped, attacks) is not None:
                summary["on_disk_recovered"] += 1
            base = canonical_cache.digest(canonical_cache.base_identity(match))
            source = source_index.get((base, canonical_cache.provenance_token(match))) or source_by_base.get(base)
            details.append(_row_detail(match, status, "production_cache_match", source, config=config))
        elif any(status.startswith("unresolved_") for status in statuses):
            summary["unresolved"] += 1
            reasons = set()
            for row in candidates:
                status = canonical_cache.acceptance(row, config)
                if status == "unresolved_historical_provenance":
                    reasons.add("missing_independent_historical_augmented_input_proof")
                elif status == "unresolved_provenance":
                    relevant = ("original",) if task["augmentation_ratio"] is None else ("original", "synthetic")
                    reasons.update(source_errors[kind] for kind in relevant if kind in source_errors)
                    if not any(kind in source_errors for kind in relevant):
                        reasons.add("current_scientific_context_incomplete")
            details.append(
                _row_detail(
                    {**task, "model_name": task["classifier_name"]},
                    "unresolved",
                    ";".join(sorted(reasons)),
                )
            )
        else:
            summary["pending"] += 1
            reason = (
                "no_matching_completed_result"
                if not candidates
                else ";".join(sorted({_mismatch(task, row, config, runtime) for row in candidates}))
            )
            details.append(_row_detail({**task, "model_name": task["classifier_name"]}, "pending", reason))
    summary["planned_recovered"] = summary["recovered"]
    from utils.stacking.historical_hpo import recover as recover_historical_hpo

    historical = recover_historical_hpo(reference, metadata, count or 0, modes, ratios, attacks, cache, config, runtime)
    if scoped_pca:
        historical = [row for row in historical if row["feature_set"] != "PCA Components"]
    historical_identities = {canonical_cache.base_identity(row) for row in historical}
    for row in historical:
        if canonical_cache.base_identity(row) in matched_identities:
            continue
        summary["historical_variants"] += 1
        summary["recovered"] += 1
        summary["after_migration_recovered"] += 1
        status = canonical_cache.acceptance(row, config)
        summary[status] += 1
        if any(
            canonical_cache.base_identity(raw) == canonical_cache.base_identity(row)
            and canonical_cache.acceptance(raw, config) in ("verified", "migrated", "legacy_trusted")
            for raw in on_disk_cache.values()
        ):
            summary["on_disk_recovered"] += 1
        details.append(_row_detail(row, "historical_variant", "recorded_effective_parameters_completed_only"))
    incompatible_ids = set()
    for entry in ledger:
        row = entry.get("row")
        if row is None:
            details.append(
                _row_detail(
                    {"experiment_run": run_index, "execution_mode": mode},
                    "rejected",
                    entry.get("error", entry["status"]),
                    entry["path"],
                )
            )
            continue
        key = runtime.build_cache_identity_from_row(row)
        status = entry["status"]
        if status not in ("duplicate_equivalent", "conflicting_duplicate", "invalid_or_corrupt"):
            status = canonical_cache.acceptance(row, config)
        if row.get("experiment_mode") not in ("original_only", "original_training_augmented_training"):
            reason = "incompatible_experiment_mode"
            incompatible_ids.add(canonical_cache.digest(canonical_cache.base_identity(row)))
        elif canonical_cache.base_identity(row) in historical_identities and key[:8] not in eligible_keys:
            details.append(
                _row_detail(
                    row, "historical_variant_source", "completed_configuration_outside_current_hpo_plan", entry["path"]
                )
            )
            continue
        elif key[:8] not in eligible_keys:
            reason = "excluded_by_current_plan"
        elif status == "incompatible_scientific_identity":
            reason = "known_scientific_contradiction"
            incompatible_ids.add(canonical_cache.digest(canonical_cache.base_identity(row)))
        elif status in ("duplicate_equivalent", "conflicting_duplicate", "invalid_or_corrupt"):
            reason = status
        else:
            details.append(
                _row_detail(row, "source_candidate", status + "_requires_production_task_match", entry["path"])
            )
            continue
        details.append(
            _row_detail(row, "rejected" if status != "duplicate_equivalent" else status, reason, entry["path"])
        )
    summary["incompatible"] = len(incompatible_ids)
    assert summary["eligible"] == sum(
        summary[field] for field in ("planned_recovered", "pending", "unresolved", "incompatible_tasks")
    )
    summary["hpo_sources"] = config.get("stacking", {}).get("hpo_sources_by_feature", {})
    summary["hpo_diagnostics"] = hpo_output.getvalue().splitlines()
    summary["sources"] = cache.artifact_summaries
    summary["migration"] = getattr(cache, "migration_report", None)
    summary["migration_required"] = bool((summary["migration"] or {}).get("migration_required", False))
    summary["metadata_policy"] = (
        "Original-only rows supply consistent legacy schema, class scope and split cardinality; selector artifacts and"
        " current estimator parameters are checked independently. Compatible historical rows without independent"
        " input proof are legacy_trusted by default; strict mode withholds them."
    )
    return summary, details


def run(config, runtime, *, emit=True):
    """Inspect all configured runs without starting the normal execution lifecycle."""
    config = copy.deepcopy(config)
    config.setdefault("execution", {})["cache_recovery_only"] = True
    config["execution"]["verbose"] = False
    for field in (
        "_synthetic_identity",
        "_synthetic_source_snapshot",
        "_original_source_snapshot",
        "_cache_original_sources",
        "_cache_hpo_unresolved",
        "_cache_scoped_hpo_active",
        "hpo_context",
        "hpo_legacy_context",
    ):
        config.setdefault("stacking", {}).pop(field, None)
    reports, details, scans = [], [], []
    digests: dict = {}
    with redirect_stdout(io.StringIO()):
        refs = _references(config, runtime)
        for reference, mode in refs:
            reader = _quiet_runtime(runtime)
            paths = _source_paths(reference, mode, config, reader)
            prepared = []
            snapshots = []
            runs = runtime.validate_experiment_runs(config.get("stacking", {}).get("experiment_runs", 1))
            for index in range(1, runs + 1):
                run_config = runtime.build_experiment_run_config(config, index)
                run_config["execution"]["execution_mode"] = mode
                from utils.stacking.cache_migration import preview_cache

                raw = canonical_cache.reconcile(reference, run_config, runtime)
                cache = preview_cache(reference, run_config, runtime)
                cache.migration_on_disk = raw
                if not getattr(cache, "reconciliation", None):
                    cache.reconciliation = raw.reconciliation
                if not getattr(cache, "artifact_summaries", None):
                    cache.artifact_summaries = raw.artifact_summaries
                prepared.extend(cache.values())
                snapshots.append((run_config, cache))
            strict = not config["stacking"].get("trust_legacy_cache", True)
            verify_existing = any((canonical_cache.metadata(row) or {}).get("status") == "verified" for row in prepared)
            scan_policy = "strict_scan" if strict else "verified_scan" if verify_existing else "legacy_trust_no_scan"
            if strict or verify_existing:
                observed, source_errors, revisions = _observe_inputs(paths, reference, digests, emit=emit)
            else:
                observed, source_errors, revisions = {}, {}, {}
            scans.append(
                {
                    "dataset": reference,
                    "mode": mode,
                    "policy": scan_policy,
                    "original": original_identity(observed.get("original", [])),
                    "synthetic": input_identity(config, None, observed.get("synthetic"), None)["synthetic"],
                    "bytes": sum(revision[2] for group in revisions.values() for _, revision, _ in group),
                    "errors": source_errors,
                }
            )
            for run_config, cache in snapshots:
                summary, records = _run(
                    reference, mode, run_config, runtime, prepared, cache, paths, observed, source_errors
                )
                reports.append(summary)
                details.extend(records)
            if paths != _source_paths(reference, mode, config, reader):
                raise RuntimeError(f"Input source inventory changed during cache recovery: {reference}")
            for kind, files in zip(("original", "synthetic"), paths):
                if kind in revisions and revisions[kind] != source_revisions(files, synthetic=(kind == "synthetic")):
                    raise RuntimeError(f"{kind.capitalize()} inputs changed during cache recovery: {reference}")
    totals = {field: sum(report[field] for report in reports) for field in FIELDS}
    result = {"runs": reports, "totals": totals, "details": details, "input_scans": scans}
    if emit:
        render(result, config.get("execution", {}).get("cache_recovery_format", "summary"))
    return result


def render(result, format_name="summary"):
    """Print concise human output or machine-readable details to standard output."""
    if format_name == "json":
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    elif format_name == "csv":
        writer = csv.DictWriter(
            sys.stdout,
            fieldnames=(
                "experiment_run",
                "execution_mode",
                "feature_set",
                "model_name",
                "augmentation_ratio",
                "hyperparameters_enabled",
                "status",
                "reason",
                "source",
                "task_identity_sha256",
                "recorded_provenance_sha256",
                "result_identity_sha256",
                "current_context_sha256",
                "effective_parameters_sha256",
            ),
        )
        writer.writeheader()
        writer.writerows(result["details"])
    else:
        for scan in result.get("input_scans", []):
            if scan.get("policy") == "legacy_trust_no_scan":
                print(f"  Input scan skipped under legacy trust: {scan['dataset']}")
            else:
                print(f"  Input scan {scan['dataset']} | stable bytes={scan['bytes']}")
            for error in scan["errors"].values():
                print(f"  Input scan limitation: {error}")
        for report in result["runs"]:
            for message in report.get("hpo_diagnostics", []):
                print(message)
            if report["historical_variants"]:
                print(f"[HPO - HISTORICAL] Run {report['run']} | completed variants={report['historical_variants']}")
            print(
                f"[CACHE RECOVERY] Run {report['run']} | Seed {report['seed']} | {report['mode']} | {report['dataset']}"
            )
            print("  " + " | ".join(f"{name}={report[name]}" for name in FIELDS))
            if not report["plan_complete"]:
                print(
                    "  Plan incomplete. The configured grid includes tasks whose current inputs or HPO plan are"
                    " unresolved."
                )
            print(
                f"  [CACHE - VERIFIED] {report['verified']} | [CACHE - MIGRATED] {report['migrated']} |"
                f" [CACHE - LEGACY TRUSTED] {report['legacy_trusted']} |"
                f" [CACHE - UNRESOLVED] {report['unresolved']}"
            )
            print(
                f"  Migration required: {'Yes' if report['migration_required'] else 'No'} | available on"
                f" disk={report['on_disk_recovered']} | expected after automatic"
                f" migration={report['after_migration_recovered']}"
            )
            for source in report["sources"]:
                print(f"  Source {source['kind']} {source['path']} | valid={source['valid']}")
        print("[CACHE TOTAL] " + " | ".join(f"{name}={result['totals'][name]}" for name in FIELDS))
        print(
            "[CACHE - REJECTED] See incompatible/corrupt/conflicting counts; detailed reasons are available with"
            " --cache-recovery-format json or csv."
        )
        print(
            "Corrupt rows and duplicate counts describe source records; corrupt_sources counts unreadable files."
            " planned_recovered counts eligible tasks; historical_variants counts additional completed configurations."
        )
        print(
            "Authorized schema migration preserves available structural evidence. It does not independently verify"
            " missing historical input provenance."
        )


def cli(runtime):
    """Merge normal arguments while keeping diagnostic errors out of notification paths."""
    try:
        args = runtime.parse_cli_args()
        defaults = runtime.get_default_config()
        path = Path(args.config) if args.config else Path(runtime.__file__).parent / "config.yaml"
        loaded = runtime.yaml.safe_load(path.read_text()) if path.is_file() else {}
        loaded = loaded or {}
        names = inspect.signature(run_configuration.merge_configs).parameters
        dependencies = {
            name: getattr(runtime, name)
            for name in names
            if name not in ("defaults", "file_config", "cli_args", "send_exception_via_telegram")
        }
        config = run_configuration.merge_configs(
            defaults, loaded, args, **dependencies, send_exception_via_telegram=lambda *a: None
        )
        run(config, runtime)
        return 0
    except Exception as error:
        print(f"[CACHE - REJECTED] {error}", file=sys.stderr)
        return 2
