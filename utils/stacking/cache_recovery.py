"""Read-only recovery planning using the production grid and cache matcher.

Original-only cache rows can supply recorded population metadata when independent
input summaries are unavailable. This is structural evidence, never input proof.
Feature-selection artifacts and estimator settings remain independently checked.
"""

from utils.stacking.extra_trees_resolution import ranking_scope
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
from utils.stacking import canonical_cache, feature_artifact_loading, run_configuration, run_selection
from utils.stacking.cache_identity import (
    apply_augmented_split_evidence,
    augmented_training_count_matches,
    bind_task_models,
    parameters_match,
)
from utils.stacking.dataset_hpo import deferred_scoped_candidates
from utils.stacking.grid_planning import ConfiguredGrid, select_configured_grid
from utils.stacking import run_forecast, phase_forecast
from utils.stacking.pending_sort import resolve_policy
from utils.stacking.planning import models_for_feature
from utils.stacking.runtime_planning import add_explicit_metadata
from utils.stacking.run_artifacts import preparing_inputs, read_artifact
from utils.stacking.run_resources import ensemble_group
from utils.stacking.synthetic_inputs import find_data_augmentation_file

FIELDS = (
    "canonical",
    "skipped",
    "eligible",
    "historical_candidates",
    "recovered",
    "planned_recovered",
    "historical_variants",
    "pending",
    "unresolved",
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


def _consistent(rows, getter):
    """Accept a metadata value only when all independent records agree."""
    values = {json.dumps(getter(row), sort_keys=True): getter(row) for row in rows}
    return next(iter(values.values())) if len(values) == 1 else None


def _population(reference, rows, mode, runtime, config=None):
    """Resolve original feature scope and split size from matching saved observations."""
    scoped = [
        row
        for row in rows
        if not runtime.is_lstm_classifier_name(row.get("model_name"))
        and row.get("execution_mode") == mode
        and os.path.abspath(str(row.get("dataset", ""))) == os.path.abspath(reference)
    ]
    originals = [row for row in scoped if row["experiment_mode"] == "original_only"]
    augmented = [row for row in scoped if row["experiment_mode"] == "original_training_augmented_training"]
    basis = originals or augmented
    full = [row for row in basis if row.get("feature_set") == "Full Features"]
    names = _consistent(full, lambda row: row["features_list"]) if full else None
    count = _consistent(originals, lambda row: int(row["n_samples_train"]) + int(row["n_samples_test"]))
    split_evidence = None
    if not originals and (test := _consistent(augmented, lambda row: int(row["n_samples_test"]))) is not None:
        # The production planner uses ceil(total * 0.2) and keeps the original
        # test set fixed during training-time augmentation.
        possible = [
            train
            for train in range(max(1, 4 * test - 4), 4 * test + 1)
            if all(
                augmented_training_count_matches(
                    {"original_train_count": train, "augmentation_ratio": row["augmentation_ratio"]},
                    row["n_samples_train"],
                )
                for row in augmented
            )
        ]
        if possible:
            split_evidence = test, (min(possible), max(possible))
    attacks = (
        _consistent(
            basis,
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
        from utils.stacking.target_resolution import resolve_target, validate_header

        validate_header(reference, ",")
        header = read_artifact(runtime.pd.read_csv, reference, nrows=0)
        header.columns = runtime.sanitize_feature_names(header.columns.str.strip())
        target = resolve_target(header, config or {}).column
        names = runtime.feature_columns_without_lstm_metadata([c for c in header.columns if c != target])
    return names or [], count, attacks, split_evidence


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


def _row_detail(row, status, reason, source=None, **kwargs):
    """Describe a saved configuration and its cache decision."""
    return {
        **{
            field: row.get(field)
            for field in (
                "experiment_run",
                "execution_mode",
                "feature_set",
                "model_name",
                "augmentation_ratio",
                "hyperparameters_enabled",
            )
        },
        "status": status,
        "reason": reason,
        "source": source,
    }


def _mismatch(task, row, key, runtime):
    """Explain available scientific contradictions without replacing the production matcher."""
    reasons = []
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
    methodology = canonical_cache.methodology_status(row, key, task)
    if methodology != "compatible":
        reasons.append(methodology)
    if not runtime.is_lstm_classifier_name(task["classifier_name"]):
        for field in ("n_samples_train", "n_samples_test"):
            if task.get("expected_" + field) is not None and row.get(field) != task["expected_" + field]:
                reasons.append(field)
        if not augmented_training_count_matches(task, row.get("n_samples_train")):
            reasons.append("augmented_training_cardinality")
    return ",".join(reasons) or "conflicting_or_incomplete_result"


def _bind_selected_ensembles(tasks, grid, maps, config, reader, deferred):
    """Bind the same unfitted ensemble as Scope.add before checking any cached row."""
    for task in tasks:
        if task["classifier_name"] != "StackingClassifier":
            continue
        group = ensemble_group(task, grid.plan, maps, config, reader)
        optimized = task["hyperparameters_enabled"]
        if optimized and any(name in group and name != "SVM" for name in deferred.get(task["feature_set"], ())):
            task["forecast_unresolved"] = "current_hpo_selection_requires_cleaned_split"
            continue
        model = reader.feature_matrix_preparation.build_evaluation_stacking_model(
            group, config, CONFIG=config, send_exception_via_telegram=reader.send_exception_via_telegram
        )
        bind_task_models(
            [task], {optimized: {"StackingClassifier": model}}, reader.serialize_effective_estimator_parameters
        )


def _project_order(
    tasks: list[dict],
    records: list[dict],
    grid: ConfiguredGrid,
    metadata: dict,
    count: int | None,
    cache: dict,
    payload: dict,
    runtime: Any,
    rerun: tuple[dict, dict | None] | None,
) -> str:
    """Rank eligible misses with the production ordering rules, without changing diagnostic row order."""
    pending, keys = [], []
    for task, key, detail in zip(tasks, grid.plan, records[: len(tasks)], strict=True):
        if detail["status"] == "recovered":
            continue
        if detail["status"] == "unresolved":
            task.setdefault("forecast_unresolved", detail["reason"])
        if rerun is not None and not rerun[0]:
            task["forecast_unresolved"] = "no recoverable cached rerun source"
        if not task.get("forecast_unresolved"):
            pending.append(task)
            keys.append(key)
    kind = "canonical"
    config = payload["config"]
    if rerun is not None:
        source, previous = rerun
        rerun_keys, _ = runtime.build_cached_rerun_evaluation_plan(
            grid.plan,
            source,
            tasks,
            payload["attack_types_combined"],
            ordering_cache=previous,
            destination_cache=cache,
        )
        # Both execution loops drain the first-seen feature/HP/ratio
        # group together, even if F1 ranking interleaves several groups.
        eligible = set(keys)
        groups: dict[tuple, list] = {}
        for key in rerun_keys:
            if key in eligible:
                groups.setdefault(key[:3], []).append(key)
        keys = [key for group in groups.values() for key in sorted(group, key=lambda k: k[3] == "StackingClassifier")]
        kind = "cached_f1"
    elif keys and resolve_policy(config).enabled:
        keys = runtime.order_sequential_tasks_by_metrics(keys, metadata, count or 0, cache, payload, grid.skip_summary)
        kind = "metrics"
    elif (
        keys
        and config["stacking"].get("sort_pending_by_elapsed_time")
        and (payload["execution_mode"] == "combined_files" or run_selection.selected_run_ids(config))
    ):
        keys = runtime.order_sequential_combined_tasks_by_runtime(pending, cache, payload)
        kind = "elapsed_time"
    positions = {key: i for i, key in enumerate(keys, 1)}
    for task, key in zip(tasks, grid.plan, strict=True):
        task["forecast_position"] = positions.get(key)
        if rerun is not None and key not in positions and not task.get("forecast_unresolved"):
            task["forecast_excluded"] = "outside cached rerun or destination already covered"
    return kind


def _run(reference, mode, config, runtime, population_rows, cache, paths, rerun=None):
    """Apply the production plan and matcher to one logical run."""
    from utils.stacking.synthetic_cache import admit, scope

    cache.synthetic_scope = scope(config, *paths)
    rows = list(cache.values())
    run_index = runtime.get_current_experiment_run(config)
    names, count, attacks, split_evidence = _population(reference, population_rows, mode, runtime, config)
    population_known = count is not None or split_evidence is not None
    with ranking_scope(mode, paths[0], forecast=True) as provenance:
        modes, metadata, basis = _features(paths[0][0] if paths[0] else reference, config, names, runtime)
    methods = config.get("stacking", {}).get("methods", {})
    reader = _quiet_runtime(runtime)
    config.setdefault("stacking", {})["_hpo_target_features"] = {
        name: entry["feature_names"] for name, entry in metadata.items()
    }
    config["stacking"]["_hpo_feature_modes"] = modes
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
    add_explicit_metadata(metadata, modes, names, config, runtime.sanitize_feature_name)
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
    apply_augmented_split_evidence(tasks, split_evidence)
    maps = {enabled: models for enabled, models, _ in hp_runs}
    bind_task_models(tasks, maps, runtime.serialize_effective_estimator_parameters)
    if run_selection.selected_run_ids(config):
        _bind_selected_ensembles(tasks, grid, maps, config, reader, deferred)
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
    summary["duplicates"] = sum(source.get("duplicates", 0) for source in cache.artifact_summaries)
    summary["conflicting"] = sum(entry["status"] == "conflicting_duplicate" for entry in ledger)
    summary["corrupt_sources"] = sum(entry["status"] == "invalid_or_corrupt" for entry in ledger)
    summary["corrupt"] = sum(source.get("invalid", 0) for source in cache.artifact_summaries)
    summary["historical_candidates"] = len(rows)
    details, matched = [], set()
    saved_candidates: dict[tuple, list[dict]] = {}
    for key, row in cache.items():
        saved_candidates.setdefault(key[:8], []).append(row)
    for task in tasks:
        if task["hyperparameters_enabled"] and task["classifier_name"] in deferred.get(task["feature_set"], ()):
            task["forecast_unresolved"] = "current_hpo_selection_requires_cleaned_split"
        if task["feature_set"] in provenance.unresolved:
            task["forecast_unresolved"] = "selector_requires_training_population"
        if not rows and not cache.conflicts:
            summary["pending"] += 1
            details.append(_row_detail({**task, "model_name": task["classifier_name"]}, "pending", "no_saved_results"))
            continue
        if not names or not population_known:
            summary["unresolved"] += 1
            details.append(_row_detail(task, "unresolved", "saved_population_metadata_unavailable"))
            continue
        if task.get("forecast_unresolved"):
            summary["unresolved"] += 1
            details.append(_row_detail(task, "unresolved", task["forecast_unresolved"]))
            continue
        match = runtime.feature_process_cache_result(task, cache, attacks)
        if match is not None:
            summary["recovered"] += 1
            matched.add(canonical_cache.base_identity(match))
            details.append(_row_detail(match, "recovered", "saved_configuration_match"))
        else:
            key = runtime.build_resume_cache_key(
                task["execution_mode"],
                task["data_source_label"],
                task["experiment_mode"],
                task["augmentation_ratio"],
                attacks,
                task["feature_set"],
                task["classifier_name"],
                task["hyperparameters_enabled"],
            )
            candidate_rows = saved_candidates.get(key)
            detail = {**task, "model_name": task["classifier_name"]}
            if candidate_rows:
                summary["incompatible_tasks"] += 1
                reasons = sorted({_mismatch(task, row, key, runtime) for row in candidate_rows})
                details.append(_row_detail(detail, "incompatible", " | ".join(reasons)))
            else:
                summary["pending"] += 1
                details.append(_row_detail(detail, "pending", "no_matching_completed_configuration"))
    summary["planned_recovered"] = summary["recovered"]
    from utils.stacking.historical_hpo import recover

    for row in recover(
        reference, metadata, count or 0, modes, ratios, attacks, cache, config, runtime, split_evidence=split_evidence
    ):
        identity = canonical_cache.base_identity(row)
        if identity not in matched and not (scoped_pca and row["feature_set"] == "PCA Components"):
            admit(row, cache.synthetic_scope)
            matched.add(identity)
            summary["historical_variants"] += 1
            summary["recovered"] += 1
            details.append(_row_detail(row, "recovered", "saved_effective_parameters"))
    summary["plan_complete"] = (
        bool(names and population_known) and not any(deferred.values()) and not provenance.unresolved
    )
    summary["configured_grid_upper_bound"] = not summary["plan_complete"]
    summary["sources"] = cache.artifact_summaries
    if provenance:
        if provenance["resolution"] == "individual-to-combined":
            provenance["membership_evidence"] = "discovered inputs only, preprocessing not replayed"
        summary["extra_trees_resolution"] = provenance
    summary["hpo_sources"] = config.get("stacking", {}).get("hpo_sources_by_feature", {})
    summary["hpo_diagnostics"] = hpo_output.getvalue().splitlines()
    assert summary["eligible"] == sum(
        summary[field] for field in ("planned_recovered", "pending", "unresolved", "incompatible_tasks")
    )
    payload = dict(config=config, file=reference, execution_mode=mode, attack_types_combined=attacks)
    # Preserve configured-grid recovery (including augmented-only hits).
    # The executable grid has no ratio groups without a discovered input.
    if not paths[1]:
        for task in tasks:
            if task["augmentation_ratio"] is not None:
                task["forecast_unresolved"] = "no synthetic source found for augmentation"
    order = _project_order(tasks, details, grid, metadata, count, cache, payload, runtime, rerun)
    projection = run_forecast.forecast(
        dict(summary, forecast_order=order),
        details,
        tasks,
        maps,
        names,
        count,
        attacks,
        config,
        runtime,
    )
    return summary, details, projection


def run(config, runtime, *, emit=True):
    """Inspect the normal experiment plan using the same read-only cache loader."""
    config = copy.deepcopy(config)
    config.setdefault("execution", {})["cache_recovery_only"] = True
    config["execution"]["verbose"] = False
    run_selection.apply_selection(config)
    targets = run_selection.experiment_run_ids(config)
    reruns = runtime.resolve_cached_rerun_count(config)
    reports, details, resources = [], [], []
    with redirect_stdout(io.StringIO()):
        references = _references(config, runtime)
        if reruns:
            targets = runtime.resolve_cached_rerun_target_runs(
                [name for name, _ in references],
                reruns,
                config=config,
                max_cached_experiments=runtime.resolve_max_cached_experiments(config),
            )
        for reference, mode in references:
            paths = _source_paths(reference, mode, config, _quiet_runtime(runtime))
            snapshots, population_rows = [], []
            # Other numbered caches supply population evidence, plus source
            # identities for explicit cached reruns. They cannot satisfy a
            # selected run or contribute to its destination recovery totals.
            archives = {}
            if reruns or run_selection.selected_run_ids(config):
                history = set(runtime.discover_cache_artifact_run_numbers(reference, config)) - set(targets)
                for index in sorted(history):
                    evidence = runtime.build_experiment_run_config(config, index)
                    evidence["execution"]["execution_mode"] = mode
                    archive = canonical_cache.reconcile(reference, evidence, runtime)
                    population_rows.extend(archive.values())
                    if reruns:
                        archives[index] = archive
            for index in targets:
                current = runtime.build_experiment_run_config(config, index)
                current["execution"]["execution_mode"] = mode
                cache = canonical_cache.reconcile(reference, current, runtime)
                population_rows.extend(cache.values())
                snapshots.append((current, cache))
                if reruns:
                    archives[index] = cache
            source: dict[tuple, dict] = {}
            for index in sorted(archives):
                for row in archives[index].values():
                    key = runtime.build_cached_rerun_identity_from_row(row)
                    source.pop(key, None)
                    source[key] = row
            forecasts = []
            with preparing_inputs():
                for current, cache in snapshots:
                    index = runtime.get_current_experiment_run(current)
                    previous = (archives.get(index - 1) or None) if index > 2 else None
                    summary, records, projection = _run(
                        reference,
                        mode,
                        current,
                        runtime,
                        population_rows,
                        cache,
                        paths,
                        (source, previous) if reruns else None,
                    )
                    reports.append(summary)
                    details.extend(records)
                    forecasts.append(projection)
            resources.extend(run_forecast.project(forecasts, reference, config, runtime))
    result = {
        "runs": reports,
        "resources": run_forecast.report(targets, resources),
        "totals": {field: sum(report[field] for report in reports) for field in FIELDS},
        "details": details,
    }
    if emit:
        render(result, config.get("execution", {}).get("cache_recovery_format", "summary"))
    return result


def render(result, format_name="summary"):
    """Print configuration-based recovery counts or detailed machine-readable output."""
    if format_name == "json":
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    elif format_name == "csv":
        fields = (
            "experiment_run",
            "execution_mode",
            "feature_set",
            "model_name",
            "augmentation_ratio",
            "hyperparameters_enabled",
            "status",
            "reason",
            "source",
            "resource_schema",
            "dataset",
            "selected_ids",
            "eligible",
            "planned_recovered",
            "pending",
            "resource_status",
            "expected_plan",
            "minimum_modeled_memory_bytes",
            "limiting_reason",
            "example_phase_bytes",
            "forecast_schema",
            "forecast_policy",
            "forecast_observation_id",
            "forecast_observation",
            *(f"forecast_{key}" for key in phase_forecast.CSV_FIELDS),
        )
        writer = csv.DictWriter(sys.stdout, fieldnames=fields)
        writer.writeheader()
        writer.writerows(run_forecast.csv_rows(result))
    else:
        for report in result["runs"]:
            print(
                f"[CACHE RECOVERY] Run {report['run']} | Seed {report['seed']} | {report['mode']} | {report['dataset']}"
            )
            if "extra_trees_resolution" in report:
                print("  Extra Trees " + json.dumps(report["extra_trees_resolution"], sort_keys=True))
            print("  " + " | ".join(f"{name}={report[name]}" for name in FIELDS))
        print("[RESOURCES] " + result["resources"]["assumptions"])
        run_forecast.print_observations(result["resources"])
        for entry in result["resources"]["runs"]:
            print(
                f"  Run {entry['run']} | {entry['status']} | {entry['plan']} | "
                f"minimum_modeled_memory_bytes={entry['minimum_modeled_memory_bytes']} | {entry.get('reason', '')}"
                f" | {entry['mode']} | {entry['dataset']}"
            )
            run_forecast.print_coverage(entry)
            for sample in entry["representatives"]:
                details = sample["details"]
                print(
                    f"    {details['feature_set']} / {details['classifier']} / {details['peak_phase']} "
                    f"| {sample['required_memory_bytes'] / 2**30:.2f} GiB | {sample['reason'] or 'preliminary'}"
                )
        print("[CACHE TOTAL] " + " | ".join(f"{name}={result['totals'][name]}" for name in FIELDS))


def cli(runtime):
    """Merge normal arguments while keeping diagnostic errors out of notification paths."""
    try:
        args = runtime.parse_cli_args()
        defaults = runtime.get_default_config()
        path = Path(args.config) if args.config else Path(runtime.__file__).parent / "config.yaml"
        loaded = run_selection.load_yaml(path.read_text()) if path.is_file() else {}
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
