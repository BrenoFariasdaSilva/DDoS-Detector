"""Classifier result reporting for Stacking."""

from __future__ import annotations

from utils.stacking import run_eta
from collections.abc import Callable
from colorama import Style
from pathlib import Path
from typing import Any
from typing import Optional
from utils import run_metadata
from utils.stacking import result_serialization
import json
import os


class EvaluationState(dict):
    """Carry measurements and a pending result message across the cache commit."""

    notification: Callable[[], None] | None = None

    def publish(self) -> None:
        """Deliver a completed evaluation at most once."""
        notify, self.notification = self.notification, None
        if notify is not None:
            notify()


def report_evaluation(state, message, telegram_message, *, send, bot):
    """Defer cache-backed results while preserving standalone evaluation reporting."""

    active = run_eta.progress.get()

    def publish():
        event = active.snapshot("Cache persistence", "Completed") if active else {}
        suffix = run_eta.fields(event) if event else ""
        print(message + suffix)
        send(bot, telegram_message + suffix)

    if isinstance(state, EvaluationState):
        state.notification = publish
    else:
        publish()


def build_classifier_result_entry(
    model_class,
    file,
    execution_mode_str,
    attack_types_combined,
    feature_set_name,
    classifier_type,
    model_name,
    data_source_label,
    experiment_id,
    experiment_mode,
    augmentation_ratio,
    n_features,
    n_samples_train,
    n_samples_test,
    metrics_tuple,
    subset_feature_names,
    hyperparams_map=None,
    hyperparameters_enabled=False,
    effective_hyperparameters=None,
    experiment_run=1,
    phase_runtime_fields: Optional[dict] = None,
    *,
    PHASE_RUNTIME_COLUMNS: Any,
    assert_predictive_feature_schema: Callable[..., Any],
    get_hardware_specifications: Callable[..., Any],
    resolve_canonical_dataset_identity: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    send_exception_via_telegram: Any,
    serialize_result_hyperparameters: Callable[..., Any],
    validate_experiment_runs: Callable[..., Any],
):
    """
    Build a standardized result entry dictionary for classifier evaluation results.

    :param model_class: Class name of the model
    :param file: Path to the dataset file
    :param execution_mode_str: Execution mode string ('separate_files' or 'combined_files')
    :param attack_types_combined: List of attack types for combined files evaluation or None
    :param feature_set_name: Name of the feature set used
    :param classifier_type: Type of classifier ('Individual' or 'Stacking')
    :param model_name: Name of the model
    :param data_source_label: Label for the data source
    :param experiment_id: Unique experiment identifier
    :param experiment_mode: Experiment mode string
    :param augmentation_ratio: Augmentation ratio or None
    :param n_features: Number of features used
    :param n_samples_train: Number of training samples
    :param n_samples_test: Number of test samples
    :param metrics_tuple: Tuple preserving (accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR,
        elapsed, predictions) with macro and per-class F1 appended.
    :param subset_feature_names: List of feature names used
    :param hyperparams_map: Dictionary mapping model names to hyperparameters
    :param effective_hyperparameters: Effective parameters read from the estimator evaluated for this row
    :param experiment_run: One-based repeated experiment run index
    :param phase_runtime_fields: Phase-separated runtime fields in seconds
    :return: Dictionary containing the result entry
    """
    try:
        result = result_serialization.build_classifier_result_entry(
            model_class,
            file,
            execution_mode_str,
            attack_types_combined,
            feature_set_name,
            classifier_type,
            model_name,
            data_source_label,
            experiment_id,
            experiment_mode,
            augmentation_ratio,
            n_features,
            n_samples_train,
            n_samples_test,
            metrics_tuple,
            subset_feature_names,
            hyperparams_map,
            hyperparameters_enabled,
            effective_hyperparameters,
            experiment_run,
            phase_runtime_fields,
            PHASE_RUNTIME_COLUMNS=PHASE_RUNTIME_COLUMNS,
            assert_predictive_feature_schema=assert_predictive_feature_schema,
            json=json,
            os=os,
            resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
            resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
            serialize_result_hyperparameters=serialize_result_hyperparameters,
            validate_experiment_runs=validate_experiment_runs,
        )
        result["Hardware"] = run_metadata.current_hardware(get_hardware_specifications)
        return result
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_metrics_from_result(
    result,
    *,
    BackgroundColors: Any,
    resolve_result_metric_float: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Extract metrics from a result dictionary into a list.

    :param result: Result dictionary containing metric keys
    :return: List preserving accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR, and elapsed time
        before appended macro and per-class F1.
    """
    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Extracting metrics from result dictionary...{Style.RESET_ALL}"
        )  # Output the verbose message

        return [
            result.get("accuracy", 0),  # Get accuracy or default to 0
            resolve_result_metric_float(result, "weighted_precision")
            or 0,  # Read weighted precision with legacy fallback.
            resolve_result_metric_float(result, "weighted_recall") or 0,  # Read weighted recall with legacy fallback.
            resolve_result_metric_float(result, "weighted_f1_score")
            or 0,  # Read authoritative weighted F1 with legacy fallback.
            result.get("fpr", 0),  # Get false positive rate or default to 0
            result.get("fnr", 0),  # Get false negative rate or default to 0
            result.get("elapsed_time_s", 0),  # Get elapsed time or default to 0
            resolve_result_metric_float(result, "macro_f1_score") or 0,  # Read macro F1 when available.
            result.get("per_class_f1_scores", None),  # Preserve deterministic per-class F1 JSON when available.
        ]  # Return list of metric values
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def calculate_all_improvements(
    orig_metrics,
    merged_metrics,
    *,
    BackgroundColors: Any,
    calculate_metric_improvement: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Calculate improvement percentages for all metrics comparing original vs merged data.

    :param orig_metrics: Metric list with established first seven positions and appended macro/per-class F1.
    :param merged_metrics: Metric list with established first seven positions and appended macro/per-class F1.
    :return: Dictionary of improvement percentages for each metric
    """
    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Calculating metric improvements...{Style.RESET_ALL}"
        )  # Output the verbose message

        return {
            "accuracy": calculate_metric_improvement(
                orig_metrics[0], merged_metrics[0]
            ),  # Calculate accuracy improvement
            "weighted_precision": calculate_metric_improvement(
                orig_metrics[1], merged_metrics[1]
            ),  # Calculate weighted precision improvement.
            "weighted_recall": calculate_metric_improvement(
                orig_metrics[2], merged_metrics[2]
            ),  # Calculate weighted recall improvement.
            "weighted_f1_score": calculate_metric_improvement(
                orig_metrics[3], merged_metrics[3]
            ),  # Calculate weighted F1 improvement.
            "fpr": calculate_metric_improvement(
                orig_metrics[4], merged_metrics[4]
            ),  # Calculate FPR change (lower is better)
            "fnr": calculate_metric_improvement(
                orig_metrics[5], merged_metrics[5]
            ),  # Calculate FNR change (lower is better)
            "training_time": calculate_metric_improvement(
                orig_metrics[6], merged_metrics[6]
            ),  # Calculate time change (lower is better)
            "macro_f1_score": calculate_metric_improvement(
                orig_metrics[7], merged_metrics[7]
            ),  # Calculate macro F1 improvement.
        }  # Return dictionary of improvements
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def build_comparison_result_entry(
    orig_result,
    feature_set,
    classifier_type,
    model_name,
    data_source,
    metrics,
    improvements,
    n_features_override=None,
    n_samples_train_override=None,
    n_samples_test_override=None,
    experiment_id=None,
    experiment_mode='original_only',
    augmentation_ratio=None,
    *,
    BackgroundColors: Any,
    parse_persisted_experiment_run_value: Callable[..., Any],
    resolve_persisted_augmentation_ratio: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Build a single comparison result entry for CSV export.

    :param orig_result: Original result dictionary for base metadata
    :param feature_set: Name of the feature set
    :param classifier_type: Type of classifier (e.g., 'Individual' or 'Stacking')
    :param model_name: Name of the model
    :param data_source: Data source label (e.g., 'Original', 'Augmented@50%')
    :param metrics: Metric list with established first seven positions and appended macro/per-class F1.
    :param improvements: Dictionary of improvement percentages
    :param n_features_override: Override for n_features (optional)
    :param n_samples_train_override: Override for n_samples_train (optional)
    :param n_samples_test_override: Override for n_samples_test (optional)
    :param experiment_id: Unique experiment identifier for traceability
    :param experiment_mode: Experiment mode string ('original_only' or 'original_training_augmented_testing')
    :param augmentation_ratio: Augmentation ratio float or None
    :return: Dictionary containing comparison result entry
    """
    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Building comparison result entry for:"
            f" {BackgroundColors.CYAN}{model_name}{BackgroundColors.GREEN}, data source:"
            f" {BackgroundColors.CYAN}{data_source}{Style.RESET_ALL}"
        )  # Output the verbose message

        return {
            "dataset": orig_result["dataset"],  # Dataset name from original result
            "feature_set": feature_set,  # Feature set name
            "classifier_type": classifier_type,  # Classifier type
            "model_name": model_name,  # Model name
            "data_source": data_source,  # Data source label
            "experiment_id": experiment_id,  # Unique experiment identifier for traceability
            "experiment_run": parse_persisted_experiment_run_value(
                orig_result.get("experiment_run", 1), "experiment_run"
            ),  # Preserve repeated-run index from source result.
            "experiment_mode": experiment_mode,  # Persist original-only or augmented-testing semantics.
            "augmentation_ratio": resolve_persisted_augmentation_ratio(
                experiment_mode, augmentation_ratio
            ),  # Augmentation ratio with 0.0 for original-only rows
            "n_features": (
                n_features_override if n_features_override is not None else orig_result["n_features"]
            ),  # Number of features
            "n_samples_train": (
                n_samples_train_override if n_samples_train_override is not None else orig_result["n_samples_train"]
            ),  # Training samples count
            "n_samples_test": (
                n_samples_test_override if n_samples_test_override is not None else orig_result["n_samples_test"]
            ),  # Test samples count
            "accuracy": metrics[0],  # Accuracy metric
            "weighted_precision": metrics[1],  # Support-weighted precision metric.
            "weighted_recall": metrics[2],  # Support-weighted recall metric.
            "weighted_f1_score": metrics[3],  # Authoritative support-weighted F1 metric.
            "macro_f1_score": metrics[7],  # Macro F1 metric.
            "per_class_f1_scores": metrics[8],  # Deterministic per-class F1 JSON.
            "fpr": metrics[4],  # False positive rate
            "fnr": metrics[5],  # False negative rate
            "training_time": metrics[6],  # Training time in seconds
            "accuracy_improvement": improvements.get("accuracy", 0.0),  # Accuracy improvement percentage
            "weighted_precision_improvement": improvements.get(
                "weighted_precision", 0.0
            ),  # Weighted precision improvement percentage.
            "weighted_recall_improvement": improvements.get(
                "weighted_recall", 0.0
            ),  # Weighted recall improvement percentage.
            "weighted_f1_score_improvement": improvements.get(
                "weighted_f1_score", 0.0
            ),  # Weighted F1 improvement percentage.
            "macro_f1_score_improvement": improvements.get("macro_f1_score", 0.0),  # Macro F1 improvement percentage.
            "fpr_improvement": improvements.get("fpr", 0.0),  # FPR improvement percentage
            "fnr_improvement": improvements.get("fnr", 0.0),  # FNR improvement percentage
            "training_time_improvement": improvements.get("training_time", 0.0),  # Training time improvement percentage
            "features_list": orig_result["features_list"],  # List of feature names used
        }  # Return comparison result entry dictionary
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def save_combined_files_results_to_csv(
    reference_file,
    results_list,
    config=None,
    *,
    CONFIG: dict,
    resolve_dataset_root_path: Callable[..., Any],
    save_stacking_results: Callable[..., Any],
    send_exception_via_telegram: Any,
):
    """
    Save combined files evaluation results to the Feature_Analysis directory.

    :param reference_file: Reference file path for determining output directory
    :param results_list: List of result dictionaries to save
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Path object of the Feature_Analysis directory for reuse
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        combined_files_results_filename = config.get("stacking", {}).get(
            "combined_files_results_filename", "Stacking_Classifiers_CombinedFiles_Results.csv"
        )  # Get combined files evaluation results filename from config
        reference_file_path = Path(reference_file)  # Create Path object from reference file
        dataset_root = resolve_dataset_root_path(
            str(reference_file_path)
        )  # Resolve Feature_Analysis root from file or directory input.
        feature_analysis_dir = (
            dataset_root / "Feature_Analysis"
        )  # Build Feature_Analysis directory path from dataset root.
        os.makedirs(feature_analysis_dir, exist_ok=True)  # Ensure directory exists on disk

        combined_config = dict(config)  # Copy configuration so combined export can override only the result filename
        combined_stacking_config = dict(
            combined_config.get("stacking", {})
        )  # Copy stacking configuration before filename override
        combined_stacking_config["results_filename"] = (
            combined_files_results_filename  # Use the configured combined-files result filename
        )
        combined_config["stacking"] = (
            combined_stacking_config  # Store the filename override in the copied configuration
        )
        from utils.stacking.historical_hpo import include_completed

        results_list = include_completed(results_list, config.get("stacking", {}).get("_completed_historical_hpo", []))
        save_stacking_results(
            str(reference_file_path), results_list, config=combined_config
        )  # Save combined files evaluation results with the combined filename

        return feature_analysis_dir  # Return Feature_Analysis directory path for reuse
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def save_combined_files_augmentation_comparison(
    results_original,
    all_ratio_results,
    feature_analysis_dir,
    config=None,
    comparison_results=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    generate_ratio_comparison_report: Callable[..., Any],
    save_augmentation_comparison_results: Callable[..., Any],
    send_exception_via_telegram: Any,
):
    """
    Generate a ratio comparison report and saves it to a CSV file in the feature analysis directory.

    :param results_original: Results dictionary from the original-data-only evaluation
    :param all_ratio_results: Dictionary mapping augmentation ratio floats to their evaluation result dicts
    :param feature_analysis_dir: Path object pointing to the Feature_Analysis output directory
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        if (
            comparison_results is None and not all_ratio_results
        ):  # If no prebuilt comparisons or ratio experiments produced results
            print(
                f"{BackgroundColors.YELLOW}No augmentation ratio experiments completed successfully for combined files"
                f" evaluation.{Style.RESET_ALL}"
            )  # Print warning about no completed experiments
            return  # Exit early since there is nothing to compare

        if comparison_results is None:  # Build comparisons from result mappings for legacy callers
            comparison_results = generate_ratio_comparison_report(
                results_original, all_ratio_results, config=config
            )  # Generate comparison report across all evaluated augmentation ratios

        augmentation_comparison_filename = config.get("stacking", {}).get(
            "augmentation_comparison_filename", "Data_Augmentation_Comparison_Results.csv"
        )  # Get base comparison filename from config
        combined_files_comparison_filename = augmentation_comparison_filename.replace(
            ".csv", "_CombinedFiles.csv"
        )  # Build combined files evaluation-specific comparison filename
        combined_files_comparison_path = (
            feature_analysis_dir / combined_files_comparison_filename
        )  # Construct full output path inside Feature_Analysis directory

        save_augmentation_comparison_results(
            str(combined_files_comparison_path), comparison_results, config=config
        )  # Save comparison results to the CSV file

        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Combined files evaluation data augmentation ratio-based"
            f" comparison complete!{Style.RESET_ALL}"
        )  # Print success message indicating comparison report has been saved
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
