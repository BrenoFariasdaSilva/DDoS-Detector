"""Best result messages for Stacking."""

from __future__ import annotations

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from collections.abc import Mapping
from colorama import Style
from typing import Any
from typing import List
from typing import Optional
from typing import cast
from utils.stacking import notifications
import math
import os
import pandas as pd


def build_telegram_combination_header(
    name,
    model_name,
    augmentation_ratio=None,
    hyperparameters_enabled=False,
    include_model=True,
    experiment_run=None,
    *,
    parse_persisted_experiment_run_value: Callable[..., Any],
):
    """
    Build a Telegram combination header reflecting the current evaluation configuration.

    :param name: Feature set name for the current evaluation.
    :param model_name: Model name being evaluated.
    :param augmentation_ratio: Augmentation ratio float or None when augmentation is not active.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active for this run.
    :param include_model: Whether to append the classifier name to the header.
    :param experiment_run: Optional one-based repeated experiment run index.
    :return: Human-readable combination header string.
    """
    return notifications.build_telegram_combination_header(
        name,
        model_name,
        augmentation_ratio,
        hyperparameters_enabled,
        include_model,
        experiment_run,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
    )


def build_cached_telegram_result_messages(
    cached_result,
    feature_set_name,
    model_name,
    augmentation_ratio,
    hyperparameters_enabled,
    execution_mode_str,
    *,
    BackgroundColors: Any,
    build_telegram_combination_header: Callable[..., Any],
    calculate_execution_time: Callable[..., Any],
    format_result_value: Callable[..., Any],
    resolve_result_metric_float: Callable[..., Any],
):
    """
    Build the established cached-result console summary and Telegram message.

    :param cached_result: Persisted result row recovered without recomputation.
    :param feature_set_name: Active feature-set display name.
    :param model_name: Active classifier display name.
    :param augmentation_ratio: Active augmentation ratio or None.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active.
    :param execution_mode_str: Runtime execution mode fallback.
    :return: Tuple containing console summary and Telegram message.
    """
    return notifications.build_cached_telegram_result_messages(
        cached_result,
        feature_set_name,
        model_name,
        augmentation_ratio,
        hyperparameters_enabled,
        execution_mode_str,
        BackgroundColors=BackgroundColors,
        Style=Style,
        build_telegram_combination_header=build_telegram_combination_header,
        calculate_execution_time=calculate_execution_time,
        format_result_value=format_result_value,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def find_metric_comparison_baselines(
    task: dict,
    cache_dict: dict,
    *,
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    resolve_result_metric_float: Callable[..., Any],
) -> list:
    """Find exact-run comparison rows, preferring the same-hyperparameter original test and default-parameter test."""
    if not isinstance(cache_dict, dict):
        return []
    ratio = task.get("augmentation_ratio")
    hp = bool(task.get("hyperparameters_enabled"))
    candidates = []
    if ratio is not None:
        candidates.append(("Original test", None, hp))
    if hp:
        candidates.append(("Default hyperparameters", ratio, False))
    matches = []
    for label, target_ratio, target_hp in candidates:
        for entry in cache_dict.values():
            if not isinstance(entry, dict):
                continue
            if (
                entry.get("experiment_run") != task.get("experiment_run")
                or entry.get("feature_set") != task.get("feature_set")
                or entry.get("model_name") != task.get("classifier_name")
            ):
                continue
            if os.path.normpath(str(entry.get("dataset"))) != os.path.normpath(str(task.get("dataset"))) or str(
                entry.get("execution_mode")
            ) != str(
                task.get("execution_mode")
            ):  # Normalize equivalent dataset directory paths before comparing baseline identities.
                continue
            if (entry.get("hyperparameter_mode") == "Optimized Hyperparameters") != target_hp:
                continue
            actual_ratio = resolve_persisted_augmentation_ratio(
                entry.get("experiment_mode"), entry.get("augmentation_ratio")
            )
            expected_ratio = resolve_persisted_augmentation_ratio(
                "original_only" if target_ratio is None else "original_training_augmented_training", target_ratio
            )
            if actual_ratio != expected_ratio:
                continue
            f1 = resolve_result_metric_float(entry, "weighted_f1_score")
            try:
                raw_seconds: Any = entry.get("elapsed_time_s")
                seconds = float(raw_seconds)
            except (TypeError, ValueError):
                seconds = float("nan")
            if f1 is None or not math.isfinite(seconds) or seconds < 0:
                continue
            matches.append((label, f1, seconds))
            break
    return matches


def resolve_result_metric_float(result_entry: Mapping | pd.Series, metric_name: str) -> Optional[float]:
    """
    Resolve one finite numeric metric from a result entry.

    :param result_entry: Result entry containing persisted metric values.
    :param metric_name: Metric field name to read.
    :return: Finite float value or None when unavailable.
    """
    try:  # Contain malformed legacy scalar values.
        legacy_aliases = {
            "weighted_precision": "precision",
            "weighted_recall": "recall",
            "weighted_f1_score": "f1_score",
        }  # Define read-only aliases for historical stacking rows.
        metric_value = result_entry.get(metric_name, None)  # Prefer the canonical metric value.
        if metric_value is None or bool(
            cast(Any, pd.isna(metric_value))
        ):  # Detect a missing canonical value before legacy fallback.
            metric_value = result_entry.get(
                legacy_aliases.get(metric_name, ""), None
            )  # Read the historical weighted alias when available.
        if metric_value is None or bool(cast(Any, pd.isna(metric_value))):  # Reject null and pandas missing scalars.
            return None  # Return no comparable value.
        metric_float = float(metric_value)  # Convert numeric strings and numpy scalars.
        if not math.isfinite(metric_float):  # Reject NaN and infinite values.
            return None  # Return no comparable value.
        return metric_float  # Return the finite comparable value.
    except Exception:  # Treat malformed values as unavailable.
        _exit_if_coordinator_memory_exhaustion()
        return None  # Return no comparable value.


def build_result_identity_lines(result_entry: dict, *, format_result_value: Callable[..., Any]) -> List[str]:
    """
    Build available experiment identity lines from a result row.

    :param result_entry: Result entry containing experiment identity metadata.
    :return: Ordered identity lines.
    """
    identity_fields = [
        ("Experiment ID", "experiment_id"),
        ("Experiment run", "experiment_run"),
        ("Dataset", "dataset"),
        ("Execution mode", "execution_mode"),
        ("Data source", "data_source"),
        ("Experiment mode", "experiment_mode"),
        ("Attack types", "attack_types_combined"),
        ("Augmentation ratio", "augmentation_ratio"),
        ("Feature set", "feature_set"),
        ("Hyperparameter mode", "hyperparameter_mode"),
        ("Classifier type", "classifier_type"),
        ("Model name", "model_name"),
        ("Model", "model"),
        ("Features", "n_features"),
        ("Train samples", "n_samples_train"),
        ("Test samples", "n_samples_test"),
    ]  # Preserve actual result-row identity fields.
    lines = []  # Accumulate available identity text.
    for label, field_name in identity_fields:  # Iterate stable identity fields.
        value = result_entry.get(field_name, None)  # Read one identity value.
        if value is None or (
            not isinstance(value, (list, dict, tuple, set)) and bool(cast(Any, pd.isna(value)))
        ):  # Skip unavailable identity values.
            continue  # Move to the next field.
        lines.append(f"{label}: {format_result_value(value)}")  # Add formatted identity line.
    return lines  # Return all available identity lines.


def metric_improvement_direction(metric_name: str) -> Optional[str]:
    """
    Resolve whether a metric improves upward or downward.

    :param metric_name: Metric field name.
    :return: Direction label or None when metric semantics are unknown.
    """
    lower_metrics = {"fpr", "fnr", "elapsed_time_s"}  # Define lower-is-better metrics recorded by this framework.
    higher_metrics = {
        "accuracy",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1_score",
        "macro_f1_score",
    }  # Define higher-is-better canonical metrics.
    if (
        metric_name in lower_metrics or metric_name.endswith("_time_s") or metric_name.endswith("time_s")
    ):  # Treat recorded second-based runtime metrics as lower-is-better.
        return "lower"  # Return downward improvement direction.
    if metric_name in higher_metrics:  # Match classifier quality metrics calculated in this file.
        return "higher"  # Return upward improvement direction.
    return None  # Return unknown semantics for nonmetric metadata.


def list_comparable_result_metrics(
    previous_result: dict,
    new_result: dict,
    *,
    CONFIG: dict,
    get_stacking_results_csv_columns: Callable[..., Any],
    metric_improvement_direction: Callable[..., Any],
    resolve_result_metric_float: Callable[..., Any],
) -> List[str]:
    """
    List comparable numeric metrics available in both result rows.

    :param previous_result: Previous best result entry.
    :param new_result: New result entry.
    :return: Ordered metric field names.
    """
    ordered_metrics = [
        "weighted_f1_score",
        "macro_f1_score",
        "accuracy",
        "weighted_precision",
        "weighted_recall",
        "fpr",
        "fnr",
        "elapsed_time_s",
    ]  # Start with canonical framework metrics.
    configured_metrics = [
        field
        for field in get_stacking_results_csv_columns(CONFIG)
        if metric_improvement_direction(str(field)) is not None
    ]  # Add configured meaningful metrics with known direction.
    metric_names = list(
        dict.fromkeys(ordered_metrics + configured_metrics)
    )  # Preserve order while removing duplicates.
    return [
        metric
        for metric in metric_names
        if resolve_result_metric_float(previous_result, metric) is not None
        and resolve_result_metric_float(new_result, metric) is not None
    ]  # Keep metrics comparable in both rows.


def build_metric_comparison_lines(
    previous_result: dict,
    new_result: dict,
    *,
    list_comparable_result_metrics: Callable[..., Any],
    metric_improvement_direction: Callable[..., Any],
    resolve_result_metric_float: Callable[..., Any],
) -> List[str]:
    """
    Build metric comparison lines between previous and new results.

    :param previous_result: Previous best result entry.
    :param new_result: New result entry.
    :return: Ordered comparison lines.
    """
    lines = []  # Accumulate metric comparison text.
    for metric_name in list_comparable_result_metrics(previous_result, new_result):  # Iterate comparable known metrics.
        previous_value = cast(
            float, resolve_result_metric_float(previous_result, metric_name)
        )  # Read previous finite value.
        new_value = cast(float, resolve_result_metric_float(new_result, metric_name))  # Read new finite value.
        difference = new_value - previous_value  # Calculate absolute new-minus-previous difference.
        direction = metric_improvement_direction(metric_name)  # Resolve metric direction.
        improved = (
            difference > 0.0 if direction == "higher" else difference < 0.0 if direction == "lower" else None
        )  # Interpret change using metric semantics.
        status = (
            "improvement" if improved is True else "regression" if improved is False and difference != 0.0 else "tie"
        )  # Name semantic outcome.
        percent_text = (
            "N/A" if previous_value == 0.0 else f"{(difference / abs(previous_value)) * 100.0:+.2f}%"
        )  # Avoid meaningless division by zero.
        lines.append(
            f"{metric_name}: previous={previous_value:.6g} | new={new_value:.6g} | diff={difference:+.6g} |"
            f" change={percent_text} | {status}"
        )  # Add complete metric comparison.
    return lines  # Return metric comparisons.


def build_new_best_result_message(
    new_result: dict,
    previous_result: Optional[dict],
    *,
    CONFIG: dict,
    build_metric_comparison_lines: Callable[..., Any],
    build_result_identity_lines: Callable[..., Any],
    format_result_value: Callable[..., Any],
    get_stacking_results_csv_columns: Callable[..., Any],
    resolve_result_dataset_identity: Callable[..., Any],
    resolve_result_metric_float: Callable[..., Any],
) -> str:
    """
    Build a dataset-specific new-best result notification.

    :param new_result: Newly completed result entry.
    :param previous_result: Previous dataset-best result entry or None.
    :return: Notification message body.
    """
    dataset_identity = resolve_result_dataset_identity(new_result) or "unknown"  # Resolve display dataset identity.
    f1_value = resolve_result_metric_float(new_result, "weighted_f1_score")  # Read authoritative weighted F1 value.
    lines = [
        f"[NEW DATASET BEST WEIGHTED F1] Dataset: {dataset_identity}",
        f"New weighted F1-Score: {format_result_value(f1_value)}",
    ]  # Start notification with explicit averaging semantics.
    lines.extend(
        ["New experiment:", *build_result_identity_lines(new_result)]
    )  # Add complete available new experiment identity.
    lines.append("New metrics:")  # Add new metric section heading.
    for metric_name in [
        metric
        for metric in get_stacking_results_csv_columns(CONFIG)
        if resolve_result_metric_float(new_result, str(metric)) is not None
    ]:  # Include all recorded numeric framework metrics.
        lines.append(
            f"{metric_name}: {format_result_value(resolve_result_metric_float(new_result, str(metric_name)))}"
        )  # Add one canonical or legacy-compatible metric value.
    if previous_result is None:  # Handle first valid row for this dataset.
        lines.append("Previous best: none; initial benchmark established.")  # Report initial benchmark explicitly.
    else:  # Compare against displaced dataset best.
        lines.extend(
            ["Previous best experiment:", *build_result_identity_lines(previous_result), "Metric comparison:"]
        )  # Add previous identity and comparison heading.
        lines.extend(build_metric_comparison_lines(previous_result, new_result))  # Add comparable metric deltas.
    return "\n".join(lines)  # Return complete notification text.
