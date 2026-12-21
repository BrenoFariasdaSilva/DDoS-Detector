"""Calculate deterministic cross-run metric summaries and their CSV representation."""

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

EXPERIMENT_CONFIGURATION_COLUMNS = [  # Preserve non-result columns useful for identifying one experiment configuration.
    "experiment_mode",  # Include original versus augmented testing mode.
    "execution_mode",  # Include separate-files versus combined-files mode.
    "data_source",  # Include original or augmented source label.
    "dataset",  # Include dataset identity because one Cache_Results directory can contain multiple cache families.
    "attack_types_combined",  # Include combined-files attack scope.
    "augmentation_ratio",  # Include exact augmented-test ratio.
    "feature_selection_enabled",  # Include effective feature-selection mode.
    "hyperparameters_enabled",  # Include default versus optimized boolean mode.
    "data_augmentation_enabled",  # Include effective data-augmentation mode.
    "hyperparameter_mode",  # Include explicit hyperparameter mode label.
    "feature_set",  # Include selected feature representation.
    "classifier_type",  # Include individual versus stacking classifier group.
    "model_name",  # Include configured classifier name.
    "model",  # Include concrete estimator class.
    "n_features",  # Include evaluated feature count as configuration context.
    "n_samples_train",  # Include training sample count as execution context.
    "n_samples_test",  # Include testing sample count as execution context.
    "cv_method",  # Include cross-validation method metadata.
    "hyperparameters",  # Include persisted estimator parameter metadata for auditability.
    "features_list",  # Include canonical feature payload for auditability.
]  # Finish deterministic configuration column order.

AGGREGATED_METRICS = [  # Limit statistics to result metrics and code-backed runtime fields.
    ("weighted_f1_score", "Weighted F1-Score", "higher", "f1_score"),  # Use authoritative weighted F1.
    ("accuracy", "Accuracy", "higher", None),  # Treat higher accuracy as better.
    ("weighted_precision", "Weighted Precision", "higher", "precision"),  # Aggregate weighted precision.
    ("weighted_recall", "Weighted Recall", "higher", "recall"),  # Aggregate weighted recall with legacy reads.
    ("macro_f1_score", "Macro F1-Score", "higher", None),  # Aggregate the unweighted mean per-class F1 diagnostic.
    ("fpr", "FPR", "lower", None),  # Treat lower false-positive rate as better.
    ("fnr", "FNR", "lower", None),  # Treat lower false-negative rate as better.
    ("elapsed_time_s", "elapsed_time_s", "lower", None),  # Treat lower elapsed runtime as better.
    ("preprocessing_time_s", "preprocessing_time_s", "lower", None),  # Treat lower preprocessing runtime as better.
    ("feature_selection_time_s", "feature_selection_time_s", "lower", None),  # Treat lower selector runtime as better.
    (  # Treat lower search runtime as better.
        "hyperparameter_optimization_time_s",  # Use persisted optimization runtime column.
        "hyperparameter_optimization_time_s",  # Use existing column name as output label.
        "lower",  # Mark lower values as better.
        None,  # No legacy alias exists for this runtime field.
    ),
    ("training_time_s", "training_time_s", "lower", None),  # Treat lower training runtime as better.
    ("inference_time_s", "inference_time_s", "lower", None),  # Treat lower inference runtime as better.
]  # Finish deterministic metric order.


def student_t_critical(degrees_freedom: int, probability: float = 0.975) -> float:
    """
    Resolve Student t critical value.

    :param degrees_freedom: Positive degrees of freedom.
    :param probability: Target cumulative probability.
    :return: Student t critical value.
    """
    from scipy.stats import t as scipy_student_t  # type: ignore[import-untyped]  # Import project SciPy lazily.

    return float(scipy_student_t.ppf(probability, degrees_freedom))  # Return Student t critical value.


# Retain only scalar quantiles. The public helper remains uncached for direct callers.
_summary_quantile = lru_cache(maxsize=128)(student_t_critical)


def finite_number(value: Any) -> Optional[float]:
    """
    Convert one scalar to a finite float when possible.

    :param value: Raw scalar value.
    :return: Finite float value, or None.
    """
    if value is None:  # Reject absent values.
        return None  # Return no numeric observation.
    if isinstance(value, str) and not value.strip():  # Reject empty strings.
        return None  # Return no numeric observation.
    try:  # Convert numeric strings and scalar values.
        numeric_value = float(value)  # Normalize to a Python float.
    except (TypeError, ValueError):  # Reject malformed values.
        return None  # Return no numeric observation.
    if not math.isfinite(numeric_value):  # Reject NaN and infinity.
        return None  # Return no numeric observation.
    return numeric_value  # Return valid finite value.


def calculate_metric_statistics(observations: List[Tuple[int, float]], direction: str) -> dict:
    """
    Calculate repeated-run statistics for one metric.

    :param observations: Pairs of run number and finite metric value.
    :param direction: Metric direction, either higher or lower.
    :return: Statistic values for one metric.
    """
    sorted_observations = sorted(observations, key=lambda item: item[0])  # Preserve run-number tie handling.
    values = [value for _, value in sorted_observations]  # Extract finite metric values.
    sample_count = len(values)  # Count valid finite observations.
    result = {  # Initialize empty statistical output.
        "Sample Count": sample_count,  # Store finite observation count.
        "Mean": "",  # Initialize mean.
        "Standard Deviation": "",  # Initialize sample standard deviation.
        "95% CI Lower": "",  # Initialize lower confidence bound.
        "95% CI Upper": "",  # Initialize upper confidence bound.
        "Best": "",  # Initialize best value.
        "Best Run": "",  # Initialize best run.
        "Worst": "",  # Initialize worst value.
        "Worst Run": "",  # Initialize worst run.
    }
    if sample_count == 0:  # Leave every statistic empty when no valid values exist.
        return result  # Return empty statistic result.
    mean_value = sum(values) / sample_count  # Calculate arithmetic mean.
    result["Mean"] = mean_value  # Store mean for any valid sample count.
    if direction == "higher":  # Select higher-better extrema.
        best_observation = max(sorted_observations, key=lambda item: (item[1], -item[0]))  # Use lowest-run tie.
        worst_observation = min(sorted_observations, key=lambda item: (item[1], item[0]))  # Use lowest-run tie.
    else:  # Select lower-better extrema.
        best_observation = min(sorted_observations, key=lambda item: (item[1], item[0]))  # Use lowest-run tie.
        worst_observation = max(sorted_observations, key=lambda item: (item[1], -item[0]))  # Use lowest-run tie.
    result["Best"] = best_observation[1]  # Store best metric value.
    result["Best Run"] = best_observation[0]  # Store best logical run number.
    result["Worst"] = worst_observation[1]  # Store worst metric value.
    result["Worst Run"] = worst_observation[0]  # Store worst logical run number.
    if sample_count < 2:  # Avoid fabricated sample spread or confidence intervals.
        return result  # Return single-sample statistics.
    squared_error_sum = sum((value - mean_value) ** 2 for value in values)  # Sum deviations from the mean.
    variance = squared_error_sum / (sample_count - 1)  # Calculate sample variance with one degree of freedom.
    standard_deviation = math.sqrt(variance)  # Calculate sample standard deviation.
    standard_error = standard_deviation / math.sqrt(sample_count)  # Calculate standard error of the mean.
    t_critical = _summary_quantile(sample_count - 1, 0.975)  # Resolve two-sided Student t critical value.
    interval_margin = t_critical * standard_error  # Calculate confidence interval margin for the mean.
    result["Standard Deviation"] = standard_deviation  # Store sample standard deviation.
    result["95% CI Lower"] = mean_value - interval_margin  # Store lower confidence bound for the mean.
    result["95% CI Upper"] = mean_value + interval_margin  # Store upper confidence bound for the mean.
    return result  # Return complete metric statistics.


def build_run_metrics_header() -> List[str]:
    """
    Build deterministic Run_Metrics.csv header columns.

    :return: Ordered summary CSV header columns.
    """
    header = list(EXPERIMENT_CONFIGURATION_COLUMNS) + ["Run Count", "Runs"]  # Start with identity and run fields.
    for _, metric_label, _, _ in AGGREGATED_METRICS:  # Append one stable statistics block per metric.
        statistic_names = (  # Preserve deterministic statistic order.
            "Sample Count",  # Include valid finite value count.
            "Mean",  # Include arithmetic mean.
            "Standard Deviation",  # Include sample standard deviation.
            "95% CI Lower",  # Include lower confidence bound.
            "95% CI Upper",  # Include upper confidence bound.
            "Best",  # Include best value.
            "Best Run",  # Include best run.
            "Worst",  # Include worst value.
            "Worst Run",  # Include worst run.
        )
        for statistic_name in statistic_names:  # Add statistic columns in fixed order.
            header.append(f"{metric_label} {statistic_name}")  # Add the metric statistic column.
    return header  # Return complete header.


def format_summary_value(value: Any) -> Any:
    """
    Format one summary field for deterministic CSV serialization.

    :param value: Raw value from cache rows or calculated statistics.
    :return: CSV-safe scalar value.
    """
    if value is None:  # Preserve project-style blank cells for missing values.
        return ""  # Return empty CSV value.
    if isinstance(value, float) and not math.isfinite(value):  # Reject non-finite calculated output.
        return ""  # Return empty CSV value.
    return value  # Return original scalar value.


def build_summary_rows(
    observations_by_identity: Dict[tuple, dict],
    *,
    minimum_runs: int = 2,
    include_family: bool = False,
) -> List[dict]:
    """
    Build deterministic summary rows from grouped cache observations.

    :param observations_by_identity: Grouped cache observations by exact production identity.
    :return: Ordered Run_Metrics.csv rows.
    """
    rows = []  # Accumulate summary rows.
    for identity, group in observations_by_identity.items():  # Traverse grouped experiment configurations.
        run_numbers = sorted(group["runs"])  # Sort contributing runs numerically.
        if len(run_numbers) < minimum_runs:  # Exclude configurations that appear in only one logical run.
            continue  # Move to next configuration.
        representative = group["representative"]  # Use the earliest deterministic row for configuration fields.
        row = {  # Copy configuration columns only.
            column: format_summary_value(representative.get(column, ""))  # Format one configuration field.
            for column in EXPERIMENT_CONFIGURATION_COLUMNS  # Preserve configured identity column order.
        }
        if include_family:
            row["cache_family"] = identity[0]
        row["Run Count"] = len(run_numbers)  # Store distinct logical run count.
        row["Runs"] = ",".join(str(run_number) for run_number in run_numbers)  # Store sorted logical run numbers.
        for metric_column, metric_label, direction, legacy_column in AGGREGATED_METRICS:  # Calculate each metric block.
            metric_observations = []  # Keep valid finite values only.
            for run_number, result_row in group["run_rows"].items():  # Traverse one row per logical run.
                value = finite_number(result_row.get(metric_column, None))  # Prefer the canonical metric column.
                if value is None and legacy_column is not None:  # Accept historical columns only when reading.
                    value = finite_number(result_row.get(legacy_column, None))  # Read the historical value.
                if value is not None:  # Retain finite observations only.
                    metric_observations.append((run_number, value))  # Store run number and finite metric value.
            metric_statistics = calculate_metric_statistics(metric_observations, direction)  # Calculate statistics.
            for statistic_name, statistic_value in metric_statistics.items():  # Append statistic values.
                statistic_column = f"{metric_label} {statistic_name}"  # Build the output statistic column name.
                row[statistic_column] = format_summary_value(statistic_value)  # Store CSV-safe statistic value.
        rows.append(row)  # Store completed summary row.
    return sorted(  # Return deterministic row order.
        rows,  # Sort completed summary rows.
        key=lambda row: tuple(  # Sort by identity fields.
            str(row.get(column, "")) for column in EXPERIMENT_CONFIGURATION_COLUMNS  # Preserve identity order.
        ),
    )
