"""Cache identity for Stacking."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from typing import Optional
from utils.stacking import result_serialization
from utils.stacking.planning import models_for_feature
import ast
import hashlib
import math
import os
import json
import re
import pandas as pd


class UnsupportedCacheSchemaError(ValueError):
    """A newer cache must never be overwritten by an older reader or backup."""


class ResumeCache(dict):
    """A run-local mapping with provenance supplied by the loader, never by CSV fields."""

    synthetic_namespace = False
    context_config: dict | None = None
    conflicts: set[tuple] = set()
    authorize_legacy: Callable | None = None
    reconciliation: list[dict]
    artifact_summaries: list[dict]
    migration_report: dict
    migration_on_disk: dict


def scientific_parameters(parameters):
    """Exclude execution controls and fitted audit metadata from the estimator inputs."""
    if isinstance(parameters, str):
        parameters = json.loads(parameters)
    ignored = {
        "effective_training_configuration",
        "n_jobs",
        "device",
        "torch_threads",
        "data_loader_workers",
        "prediction_batch_size",
    }
    return {key: value for key, value in parameters.items() if key.split("__")[-1] not in ignored}


def measurement_values(row):
    """Normalize scientific evidence without changing class labels or their order."""
    values = {
        name: None if isinstance(row.get(name), float) and math.isnan(row[name]) else row.get(name)
        for name in (
            "accuracy",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1_score",
            "macro_f1_score",
            "per_class_f1_scores",
            "cv_method",
            "fpr",
            "fnr",
        )
    }
    for field in (
        "accuracy",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1_score",
        "macro_f1_score",
        "fpr",
        "fnr",
    ):
        value = values[field]
        if value is not None:
            values[field] = float(value)
    if isinstance(values["per_class_f1_scores"], str):
        values["per_class_f1_scores"] = json.loads(values["per_class_f1_scores"])
    if isinstance(values["per_class_f1_scores"], list):
        values["per_class_f1_scores"] = [
            (
                {**score, "f1_score": float(score["f1_score"])}
                if isinstance(score, dict) and "f1_score" in score
                else score
            )
            for score in values["per_class_f1_scores"]
        ]
    if isinstance(values["cv_method"], str):
        values["cv_method"] = "".join(values["cv_method"].split()) or None
    return values


def measurement_token(row):
    """Compare scientific measurements independently of JSON formatting."""
    return hashlib.sha256(json.dumps(measurement_values(row), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _more_specific_cv(value, other):
    return (
        value == "StratifiedKFold"
        and isinstance(other, str)
        and re.fullmatch(r"StratifiedKFold\(n_splits=\d+\)", other)
    )


def merge_measurements(target, other):
    """Fill absent optional evidence only when every jointly known measurement agrees."""
    left, right = measurement_values(target), measurement_values(other)
    optional = {"macro_f1_score", "per_class_f1_scores", "cv_method"}
    for field, value in left.items():
        if field in optional and (value is None or right[field] is None):
            continue
        if field == "cv_method" and (_more_specific_cv(value, right[field]) or _more_specific_cv(right[field], value)):
            continue
        if json.dumps(value, sort_keys=True, allow_nan=False) != json.dumps(
            right[field], sort_keys=True, allow_nan=False
        ):
            return False
    for field in optional:
        if (left[field] is None and right[field] is not None) or (
            field == "cv_method" and _more_specific_cv(left[field], right[field])
        ):
            target[field] = other[field]
            if other.get("_cache_origin"):
                target["_cache_origin"] = other["_cache_origin"]
    left_source, right_source = target.get('hpo_parameter_sources'), other.get('hpo_parameter_sources')
    left_known = isinstance(left_source, str) and bool(left_source)
    right_known = isinstance(right_source, str) and bool(right_source)
    if left_known and right_known and json.loads(left_source) != json.loads(right_source):
        raise ValueError('Conflicting hpo_parameter_sources for equivalent cache results')
    if not left_known and right_known:
        target['hpo_parameter_sources'] = right_source
    return True


def result_variant(row):
    """Distinguish rows sharing the historical eight-field lookup key."""
    from utils.stacking.canonical_cache import provenance_token

    features = row.get("features_list")
    params = row.get("hyperparameters")
    return (
        str(row.get("dataset")),
        str(row.get("model")),
        str(row.get("classifier_type")),
        int(row.get("experiment_run", 1)),
        int(row["n_samples_train"]),
        int(row["n_samples_test"]),
        tuple(json.loads(features) if isinstance(features, str) else features),
        json.dumps(scientific_parameters(params), sort_keys=True, allow_nan=False),
        provenance_token(row),
        measurement_token(row),
    )


def register_result(cache, key, row):
    """Keep the latest row at the public key and preserve other scientific variants."""
    previous = cache.get(key)
    if previous is not None:
        old = result_variant(previous)
        new = result_variant(row)
        if old != new:
            cache[key + (old,)] = previous
            cache.pop(key + (new,), None)
    cache[key] = row


def coalesce_cache(cache, blocked=None):
    """Coalesce compatible evidence and withhold every genuinely conflicting identity."""
    blocked = set(blocked or ())
    observed: dict[tuple, tuple[tuple, dict]] = {}
    for key, row in cache.items():
        identity = (key[:8], result_variant(row)[:-1])
        if identity in observed:
            if not merge_measurements(observed[identity][1], row):
                blocked.add(identity)
        else:
            observed[identity] = (key[:8], dict(row))
    cache.conflicts = blocked
    cache.clear()
    for identity, (key, row) in observed.items():
        if identity not in blocked:
            register_result(cache, key, row)
    return cache


def bind_task_models(tasks, model_maps, serialize):
    """Record effective estimator inputs before dispatch, including feature-specific HPO."""
    for task in tasks:
        models = models_for_feature(model_maps.get(task["hyperparameters_enabled"], {}), task["feature_set"])
        model = models.get(task["classifier_name"])
        if model is not None and hasattr(model, "get_params"):
            task["expected_model"] = type(model).__name__
            task["expected_parameters"] = scientific_parameters(serialize(model))


def matching_grid_cache(tasks, cache, attacks, model_maps, runtime):
    """Pass only the exact preflight matches to the whole-ratio recovery shortcut."""
    if not tasks or not cache:
        return cache
    bind_task_models(tasks, model_maps, runtime.serialize_effective_estimator_parameters)
    matches = ResumeCache()
    matches.synthetic_namespace = getattr(cache, "synthetic_namespace", False)
    matches.context_config = getattr(cache, "context_config", None)
    matches.reconciliation = getattr(cache, "reconciliation", [])
    matches.artifact_summaries = getattr(cache, "artifact_summaries", [])
    for task in tasks:
        if task["classifier_name"] == "StackingClassifier":
            # The ensemble is constructed later, once its base estimators are known.
            continue
        row = runtime.feature_process_cache_result(task, cache, attacks)
        if row is not None:
            matches[runtime.build_cache_identity_from_row(row)] = row
    return matches


def parameters_match(task, row):
    """Account for estimator parameters set deterministically during training."""
    if task["expected_model"] != row.get("model"):
        return False
    expected = task["expected_parameters"].copy()
    actual = scientific_parameters(row["hyperparameters"])
    if row["model"] == "LSTMClassifier":
        expected.update(trusted_sequence_input=True, chronological_field="row_order", group_fields=["source_file"])
        for field in ("sequence_source_row_count", "discarded_prefix_rows", "mixed_label_windows", "skipped_groups"):
            expected.pop(field, None)
            actual.pop(field, None)
    if row["model"] == "XGBClassifier" and expected.get("objective") == "binary:logistic":
        scores = row.get("per_class_f1_scores")
        if isinstance(scores, str):
            scores = json.loads(scores)
        if isinstance(scores, list) and len(scores) > 2:
            expected["objective"] = "multi:softprob"
    return json.dumps(expected, sort_keys=True) == json.dumps(actual, sort_keys=True)


def select_result(cache, key, task, *, sequence=False):
    """Resolve a precise candidate without dropping another variant from the cache."""
    if not cache:
        return None
    from utils.stacking.canonical_cache import metadata, methodology_status

    def precedence(item):
        try:
            proof = metadata(item[1])
        except (TypeError, ValueError):
            return 4
        return {"verified": 0, "migrated": 1, "legacy_trusted": 2, "historical": 3}.get(
            str((proof or {}).get("status")), 3
        )

    candidates = [(identity, row) for identity, row in cache.items() if identity[: len(key)] == key]
    ordered = sorted(candidates, key=precedence)
    conflicts: set[tuple] = getattr(cache, "conflicts", set())
    for identity, row in ordered:
        if conflicts and (identity[:8], result_variant(row)[:-1]) in conflicts:
            continue
        context = getattr(cache, "context_config", None)
        if context is not None and methodology_status(row, key, task, context) != "compatible":
            continue
        try:
            metadata(row)
        except (TypeError, ValueError):
            continue
        if context is not None:
            from utils.stacking.canonical_cache import acceptance

            if acceptance(row, context) not in ("verified", "legacy_trusted", "migrated"):
                continue
        if "accuracy" in row and any(
            row.get(name) is None
            for name in ("weighted_precision", "weighted_recall", "weighted_f1_score", "fpr", "fnr")
        ):
            continue
        if "experiment_run" in row and row["experiment_run"] != task.get("experiment_run", row["experiment_run"]):
            continue
        if (
            "dataset" in row
            and "dataset" in task
            and os.path.abspath(row["dataset"]) != os.path.abspath(task["dataset"])
        ):
            continue
        if "classifier_type" in row and row["classifier_type"] != (
            "Stacking" if task["classifier_name"] == "StackingClassifier" else "Individual"
        ):
            continue
        if "expected_model" in task and not parameters_match(task, row):
            continue
        if (
            row.get("n_features") != task["expected_n_features"]
            or row.get("features_list") != task["expected_feature_names"]
        ):
            continue
        if not sequence and any(
            task.get("expected_" + field) is not None and row.get(field) != task["expected_" + field]
            for field in ("n_samples_train", "n_samples_test")
        ):
            continue
        if task.get("original_train_count") is not None and not sequence:
            original = task["original_train_count"]
            if not original < row["n_samples_train"] <= original + round(original * task["augmentation_ratio"]):
                continue
        authorize = getattr(cache, "authorize_legacy", None)
        if authorize is not None:
            authorize(row)
        return row
    return None


def validated_rows(frame, run, runtime, source, *, statistics_only=False):
    """Validate raw fields before defaults or duplicate resolution can hide corrupt rows."""
    frame.columns = frame.columns.str.strip()
    seed_columns = [name for name in ("experiment_seed", "evaluation_seed", "seed", "random_state") if name in frame]
    if seed_columns and "cache_provenance" not in frame:
        frame["cache_provenance"] = None
    records = []
    for index, row in enumerate(frame.to_dict("records"), 1):
        try:
            if (
                "experiment_run" in row
                and runtime.parse_persisted_experiment_run_value(row["experiment_run"], "run") != run
            ):
                raise ValueError("wrong experiment run")
            for field in (
                "dataset",
                "execution_mode",
                "experiment_mode",
                "data_source",
                "feature_set",
                "model_name",
                "model",
            ):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(field)
            if row["execution_mode"] not in ("combined_files", "separate_files"):
                raise ValueError("execution mode")
            if row.get("classifier_type") != (
                "Stacking" if row["model_name"] == "StackingClassifier" else "Individual"
            ):
                raise ValueError("classifier type")
            for field in ("n_features", "n_samples_train", "n_samples_test"):
                value = float(row[field])
                if not value.is_integer() or value <= 0:
                    raise ValueError(field)
            for field in ("accuracy", "weighted_f1_score", "weighted_precision", "weighted_recall", "fpr", "fnr"):
                if statistics_only and field not in row and field not in ("accuracy", "weighted_f1_score"):
                    continue  # Historical statistics exports may contain only the two comparison metrics.
                if not 0 <= float(row[field]) <= 1:
                    raise ValueError(field)
            for field in ("macro_f1_score", "elapsed_time_s"):
                if field in row and pd.notna(row[field]):
                    value = float(row[field])
                    if not math.isfinite(value) or value < 0 or (field == "macro_f1_score" and value > 1):
                        raise ValueError(field)
            for field in ("hyperparameters_enabled", "feature_selection_enabled", "data_augmentation_enabled"):
                if field in row and pd.notna(row[field]):
                    flag = runtime.resolve_boolean_value(row[field], None)
                    if flag is None or (isinstance(row[field], (int, float)) and row[field] not in (0, 1)):
                        raise ValueError(field)
                    row[field] = flag
            mode = row.get("hyperparameter_mode")
            if pd.notna(mode):
                enabled = runtime.resolve_boolean_value(str(mode), None)
                if enabled is None or (
                    "hyperparameters_enabled" in row
                    and pd.notna(row["hyperparameters_enabled"])
                    and row["hyperparameters_enabled"] != enabled
                ):
                    raise ValueError("hyperparameter mode")
                row["hyperparameter_mode"] = "Optimized Hyperparameters" if enabled else "Default Hyperparameters"
            augmented = row["experiment_mode"] != "original_only"
            if pd.notna(row.get("data_augmentation_enabled")) and row["data_augmentation_enabled"] != augmented:
                raise ValueError("inconsistent augmentation flag")
            if row["feature_set"] == "Full Features" and row.get("feature_selection_enabled") is True:
                raise ValueError("inconsistent feature selection")
            if not augmented and pd.notna(row.get("augmentation_ratio")) and float(row["augmentation_ratio"]) != 0:
                raise ValueError("inconsistent original ratio")
            if pd.notna(row.get("per_class_f1_scores")):
                scores = json.loads(row["per_class_f1_scores"])
                if (
                    not isinstance(scores, list)
                    or not scores
                    or not all(
                        isinstance(score, dict) and "class_label" in score and 0 <= float(score["f1_score"]) <= 1
                        for score in scores
                    )
                ):
                    raise ValueError("per-class scores")
            if augmented:
                ratio = float(row["augmentation_ratio"])
                if not math.isfinite(ratio) or ratio <= 0:
                    raise ValueError("augmentation ratio")
            row = runtime.normalize_result_feature_metadata(row)
            for field in ("features_list", "hyperparameters", "attack_types_combined"):
                if (
                    field == "attack_types_combined"
                    and row["execution_mode"] != "combined_files"
                    and pd.isna(row.get(field))
                ):
                    continue
                raw = row[field]
                try:
                    decoded = json.loads(raw)
                except ValueError:
                    decoded = ast.literal_eval(raw)
                if field == "hyperparameters":
                    if not isinstance(decoded, dict):
                        raise ValueError(field)
                elif not isinstance(decoded, list) or not decoded or not all(isinstance(v, str) and v for v in decoded):
                    raise ValueError(field)
                elif field == "features_list" and len(decoded) != int(row["n_features"]):
                    raise ValueError(field)
                canonical = json.dumps(decoded, allow_nan=False)
                if raw != canonical:
                    row[field] = canonical
            from utils.stacking.canonical_cache import metadata

            if seed_columns:
                values = [row[name] for name in seed_columns if pd.notna(row[name])]
                if any(isinstance(value, bool) or not float(value).is_integer() for value in values):
                    raise ValueError("Persisted experiment seed must be an exact integer")
                seeds = [int(value) for value in values]
                if len(set(seeds)) > 1:
                    raise ValueError("Conflicting persisted experiment seeds")
                proof = metadata(row)
                if seeds and proof is not None:
                    context = proof.get("context", proof.get("scope", proof.get("available_evidence", {})))
                    if context.get("seed") is not None and context["seed"] != seeds[0]:
                        raise ValueError("Persisted seed contradicts cache provenance")
                if seeds and proof is None:
                    row["cache_provenance"] = json.dumps(
                        {"version": 1, "status": "historical", "available_evidence": {"seed": seeds[0]}}
                    )
            metadata(row)
            records.append(row)
        except (TypeError, KeyError, ValueError, OverflowError, SyntaxError) as error:
            print(f"[CACHE] Ignoring invalid row {index} in {source}: {error}")
    if not records:
        raise ValueError("No valid completed cache rows")
    return pd.DataFrame(records, columns=frame.columns)


def build_resume_cache_key(
    execution_mode_str: str,
    data_source_label: str,
    experiment_mode: str,
    augmentation_ratio,
    attack_types_combined,
    feature_set: str,
    model_name: str,
    hyperparameters_enabled: bool = False,
    *,
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    send_exception_via_telegram: Any,
) -> tuple:
    """
    Build a deterministic, collision-free resume cache key for one evaluation unit.

    :param execution_mode_str: Execution mode string (e.g., 'separate_files' or 'combined_files')
    :param data_source_label: Data source label (e.g., 'Original' or 'Augmented@50%')
    :param experiment_mode: Experiment mode string (e.g., 'original_only' or 'original_training_augmented_testing')
    :param augmentation_ratio: Augmentation ratio float or None for original-only experiments
    :param attack_types_combined: List of attack type strings for combined files mode or None
    :param feature_set: Feature set name string (e.g., 'Full Features' or 'GA Features')
    :param model_name: Model name string (e.g., 'Random Forest' or 'StackingClassifier')
    :return: Hashable tuple uniquely identifying the evaluation unit across all dimensions
    """
    # Build a deterministic cache key tuple from all relevant dimensions, using JSON serialization for complex fields to
    # ensure hashability and uniqueness
    try:
        attack_key = (
            json.dumps(sorted(str(a) for a in attack_types_combined), sort_keys=True)
            if attack_types_combined
            else "None"
        )  # Serialize attack types deterministically or use sentinel string
        resolved_ratio = resolve_persisted_augmentation_ratio(
            experiment_mode, augmentation_ratio
        )  # Normalize baseline ratios before identity construction.
        ratio_key = (
            str(resolved_ratio) if resolved_ratio is not None else "None"
        )  # Serialize augmentation ratio as string or use sentinel
        hyperparameter_mode_key = (
            "optimized" if hyperparameters_enabled else "default"
        )  # Distinguish default and optimized evaluations so resume never crosses HP modes
        return (
            execution_mode_str,
            data_source_label,
            experiment_mode,
            ratio_key,
            attack_key,
            hyperparameter_mode_key,
            feature_set,
            model_name,
        )  # Return tuple covering all dimensions that uniquely identify an evaluation unit
    except Exception as e:  # Catch any unexpected errors in key construction
        print(str(e))  # Log the error message for debugging
        send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Send the exception details via Telegram for monitoring
        raise  # Re-raise the exception to allow upstream handling if necessary


def build_cached_rerun_identity_from_row(row: Any) -> tuple:
    """
    Build cached rerun identity from persisted experiment columns.

    :param row: Persisted cache row.
    :return: Hashable cached rerun identity.
    """
    fields = (
        "execution_mode",
        "data_source",
        "augmentation_ratio",
        "feature_selection_enabled",
        "hyperparameters_enabled",
        "data_augmentation_enabled",
        "hyperparameter_mode",
        "feature_set",
        "classifier_type",
        "model_name",
        "model",
    )  # Preserve exact persisted rerun identity columns.
    return tuple(
        (field, str(row.get(field, "")).strip()) for field in fields
    )  # Exclude run-result metadata from cached rerun identity.


def find_cached_rerun_result(
    task: dict,
    cache_dict: Optional[dict],
    *,
    resolve_boolean_value: Callable[..., Any],
    resolve_hyperparameter_mode_from_row: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
) -> Optional[dict]:
    """
    Find persisted rerun row matching one generated task.

    :param task: Generated evaluation task.
    :param cache_dict: Persisted cached rerun rows.
    :return: Matching persisted rerun row, or None.
    """
    expected_ratio = resolve_persisted_augmentation_ratio(
        task["experiment_mode"], task["augmentation_ratio"]
    )  # Normalize generated augmentation ratio to persisted form.
    expected_mode = (
        "Optimized Hyperparameters" if task["hyperparameters_enabled"] else "Default Hyperparameters"
    )  # Preserve generated hyperparameter mode semantics.
    expected_feature_selection = (
        task["feature_set"] != "Full Features"
    )  # Match existing persisted full-feature selection semantics.
    expected_augmentation = (
        task["augmentation_ratio"] is not None
    )  # Match existing persisted augmented-testing semantics.
    for result_entry in (cache_dict or {}).values():  # Inspect every canonical persisted rerun experiment.
        if str(result_entry.get("execution_mode", "")) != task["execution_mode"]:  # Require execution mode identity.
            continue  # Skip another execution mode.
        if str(result_entry.get("data_source", "")) != task["data_source_label"]:  # Require data source identity.
            continue  # Skip another data source.
        if (
            resolve_persisted_augmentation_ratio(
                result_entry.get("experiment_mode", "original_only"), result_entry.get("augmentation_ratio")
            )
            != expected_ratio
        ):  # Require augmentation ratio identity.
            continue  # Skip another augmentation ratio.
        if (
            resolve_boolean_value(result_entry.get("feature_selection_enabled"), False) != expected_feature_selection
        ):  # Require feature-selection identity.
            continue  # Skip another feature-selection mode.
        if resolve_boolean_value(result_entry.get("hyperparameters_enabled"), False) != bool(
            task["hyperparameters_enabled"]
        ):  # Require hyperparameter toggle identity.
            continue  # Skip another hyperparameter toggle.
        if (
            resolve_boolean_value(result_entry.get("data_augmentation_enabled"), False) != expected_augmentation
        ):  # Require augmentation toggle identity.
            continue  # Skip another augmentation toggle.
        if resolve_hyperparameter_mode_from_row(result_entry) != expected_mode:  # Require hyperparameter mode identity.
            continue  # Skip another hyperparameter mode.
        if (
            str(result_entry.get("feature_set", "")) != task["feature_set"]
            or str(result_entry.get("model_name", "")) != task["classifier_name"]
        ):  # Require generated feature and classifier identity.
            continue  # Skip another feature or classifier.
        return result_entry  # Return first canonical persisted match in stable source order.
    return None  # Report no persisted rerun match.


def normalize_cache_dataframe(
    df: pd.DataFrame,
    config: Optional[dict] = None,
    expected_experiment_run: Optional[int] = None,
    source_path: str = 'cache dataframe',
    *,
    CONFIG: dict,
    add_hardware_column: Callable[..., Any],
    get_cache_results_csv_columns: Callable[..., Any],
    get_current_experiment_run: Callable[..., Any],
    normalize_experiment_run_column: Callable[..., Any],
    normalize_result_feature_metadata: Callable[..., Any],
    normalize_stacking_metric_columns: Callable[..., Any],
    resolve_hyperparameter_mode_from_row: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    resolve_persisted_data_augmentation_enabled: Callable[..., Any],
    resolve_persisted_feature_selection_enabled: Callable[..., Any],
    validate_experiment_runs: Callable[..., Any],
) -> pd.DataFrame:
    """
    Normalize cache rows from current and legacy temporary cache schemas.

    :param df: Cache DataFrame to normalize.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Cache DataFrame using the canonical temporary cache schema.
    """
    return result_serialization.normalize_cache_dataframe(
        df,
        config,
        expected_experiment_run,
        source_path,
        CONFIG=CONFIG,
        add_hardware_column=add_hardware_column,
        get_cache_results_csv_columns=get_cache_results_csv_columns,
        get_current_experiment_run=get_current_experiment_run,
        normalize_experiment_run_column=normalize_experiment_run_column,
        normalize_result_feature_metadata=normalize_result_feature_metadata,
        normalize_stacking_metric_columns=normalize_stacking_metric_columns,
        pd=pd,
        resolve_hyperparameter_mode_from_row=resolve_hyperparameter_mode_from_row,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        resolve_persisted_feature_selection_enabled=resolve_persisted_feature_selection_enabled,
        validate_experiment_runs=validate_experiment_runs,
    )


def prepare_cache_dataframe(
    df: pd.DataFrame,
    config: Optional[dict] = None,
    expected_experiment_run: Optional[int] = None,
    source_path: str = 'cache dataframe',
    *,
    deduplicate_cache_dataframe: Callable[..., Any],
    get_cache_results_csv_columns: Callable[..., Any],
    normalize_cache_dataframe: Callable[..., Any],
) -> pd.DataFrame:
    """
    Normalize, deduplicate, and order temporary cache rows.

    :param df: Cache DataFrame to prepare for reading or writing.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Prepared cache DataFrame using the canonical schema.
    """
    normalized_df = normalize_cache_dataframe(
        df, config=config, expected_experiment_run=expected_experiment_run, source_path=source_path
    )  # Normalize current and legacy cache schemas.
    deduped_df = deduplicate_cache_dataframe(normalized_df)  # Remove duplicate rows by resume identity.
    from utils.stacking.cache_schema import present_columns

    ordered_df = deduped_df[present_columns(get_cache_results_csv_columns(config), deduped_df.columns)]

    return ordered_df  # Return prepared cache rows.
