"""Experiment timings for Stacking."""

from __future__ import annotations

from collections.abc import Callable
from colorama import Style
from typing import Any
from typing import Optional
from utils.hpo_stacking import result_sources
import pandas as pd


def feature_set_runtime_key(feature_set_name: str) -> str:
    """
    Resolve the normalized feature-set runtime key.

    :param feature_set_name: Human-readable feature-set name.
    :return: Stable runtime key.
    """

    normalized_name = str(feature_set_name).strip().lower()  # Normalize feature-set label for matching.
    if normalized_name == "full features":  # Full feature set performs no feature-selection operation.
        return "full"  # Return canonical full-feature key.
    if normalized_name == "ga features":  # Genetic Algorithm feature set.
        return "ga"  # Return canonical GA key.
    if normalized_name == "pca components":  # PCA feature set.
        return "pca"  # Return canonical PCA key.
    if normalized_name == "rfe features":  # RFE feature set.
        return "rfe"  # Return canonical RFE key.
    if normalized_name == "extra trees features":  # Extra Trees feature set.
        return "extra_trees"  # Return canonical Extra Trees key.
    return normalized_name  # Return normalized custom feature-set key.


def read_hyperparameter_runtime(
    config: Optional[dict],
    model_name: str,
    hyperparameters_enabled: bool,
    feature_set_name: Optional[str] = None,
    *,
    CONFIG: dict,
    coerce_runtime_seconds: Callable[..., Any],
    normalize: Callable[..., Any],
) -> Optional[float]:
    """
    Read hyperparameter optimization runtime for one classifier.

    :param config: Runtime configuration dictionary.
    :param model_name: Classifier model name.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active.
    :return: Runtime seconds, zero for default mode, or None when unavailable.
    """

    if not hyperparameters_enabled:  # Default hyperparameters do not apply optimization artifacts.
        return 0.0  # Return exact zero for default hyperparameter mode.
    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    scoped = config.get("stacking", {}).get("hpo_runtime_by_feature")
    if scoped is not None:
        runtime_map = scoped.get(feature_set_name, {})
        if model_name == "StackingClassifier":
            values = [value for name, value in runtime_map.items() if name != "SVM"]
            return sum(values) if values and all(value is not None for value in values) else None
        return coerce_runtime_seconds(runtime_map.get(model_name))
    runtime_map = config.get("stacking", {}).get(
        "hyperparameter_optimization_runtime_s_by_model", {}
    )  # Read timing values captured from matched HP rows.
    runtime_seconds = coerce_runtime_seconds(
        runtime_map.get(model_name, None)
    )  # Prefer exact configured classifier name.
    if runtime_seconds is not None:  # Return exact-name timing when present.
        return runtime_seconds  # Return matched HP timing.
    lower_matches = [
        key for key in runtime_map.keys() if str(key).lower() == str(model_name).lower()
    ]  # Reuse existing case-insensitive model matching.
    if lower_matches:  # Use first case-insensitive timing match.
        return coerce_runtime_seconds(runtime_map.get(lower_matches[0], None))  # Return case-insensitive HP timing.
    normalized_model_name = normalize(model_name)  # Reuse existing normalized classifier matching.
    normalized_matches = [
        key for key in runtime_map.keys() if normalize(key) == normalized_model_name
    ]  # Reuse existing alphanumeric model matching.
    if normalized_matches:  # Use first normalized timing match.
        return coerce_runtime_seconds(runtime_map.get(normalized_matches[0], None))  # Return normalized HP timing.
    return None  # Return unavailable timing when no matched HP row supplied it.


def build_runtime_phase_fields(
    config: Optional[dict],
    feature_set_name: str,
    model_name: str,
    hyperparameters_enabled: bool,
    preprocessing_time_s: Optional[float],
    training_ram_stats: Optional[dict],
    *,
    CONFIG: dict,
    coerce_runtime_seconds: Callable[..., Any],
    read_feature_selection_runtime: Callable[..., Any],
    read_hyperparameter_runtime: Callable[..., Any],
    read_preprocessing_runtime: Callable[..., Any],
) -> dict:
    """
    Build phase-separated runtime fields for one result row.

    :param config: Runtime configuration dictionary.
    :param feature_set_name: Human-readable feature-set name.
    :param model_name: Classifier model name.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active.
    :param preprocessing_time_s: Measured preprocessing seconds for this evaluation context.
    :param training_ram_stats: Per-classifier mutable statistics carrying fit and inference timers.
    :return: Runtime phase field mapping.
    """

    runtime_stats = training_ram_stats or {}  # Use empty runtime stats when caller has no mutable timing holder.
    config = CONFIG if config is None else config
    sources = result_sources(config, feature_set_name, model_name, hyperparameters_enabled)
    return {  # Build all phase fields in canonical result names.
        **({"hpo_parameter_sources": sources} if sources else {}),
        "preprocessing_time_s": read_preprocessing_runtime(
            config, preprocessing_time_s
        ),  # Use current preprocessing timing only.
        "feature_selection_time_s": read_feature_selection_runtime(
            config, feature_set_name
        ),  # Use exact selected feature artifact timing when known.
        "hyperparameter_optimization_time_s": read_hyperparameter_runtime(
            config, model_name, hyperparameters_enabled, feature_set_name
        ),  # Use exact matched HP artifact timing when known.
        "training_time_s": coerce_runtime_seconds(
            runtime_stats.get("training_time_s", None)
        ),  # Use direct fit timing from evaluator.
        "inference_time_s": coerce_runtime_seconds(
            runtime_stats.get("inference_time_s", None)
        ),  # Use direct prediction timing from evaluator.
    }  # Return phase runtime mapping.


def export_feature_artifacts(
    df,
    file_path_obj,
    stacking_dir,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    aggregate_feature_usage: Callable[..., Any],
    build_filename_safe_dataset_identity: Callable[..., Any],
    export_top_features_csv: Callable[..., Any],
    generate_feature_usage_heatmap: Callable[..., Any],
    get_current_experiment_run: Callable[..., Any],
    resolve_canonical_dataset_identity: Callable[..., Any],
    resolve_path_represents_directory: Callable[..., Any],
    send_exception_via_telegram: Any,
):
    """
    Aggregates feature usage statistics, exports the top-features CSV, and generates the heatmap PNG.

    :param df: DataFrame containing stacking results with feature columns
    :param file_path_obj: Path object for the original CSV file used to derive base filenames
    :param stacking_dir: Path object for the Stacking output directory where artifacts are saved
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        try:  # Attempt feature usage aggregation
            feature_counts_df = aggregate_feature_usage(
                df, None
            )  # Aggregate feature usage from results DataFrame (None uses config)
        except ValueError as ve:
            print(
                f"{BackgroundColors.YELLOW}No features to aggregate: {ve}{Style.RESET_ALL}"
            )  # Warn when no feature columns are present
            feature_counts_df = pd.DataFrame()  # Provide empty DataFrame to proceed without crashing
        except Exception as e:
            print(
                f"{BackgroundColors.RED}Feature aggregation failed: {e}{Style.RESET_ALL}"
            )  # Log aggregation failure for debugging
            send_exception_via_telegram(type(e), e, e.__traceback__)  # Send aggregation error via Telegram
            feature_counts_df = pd.DataFrame()  # Provide empty DataFrame to allow downstream code to continue

        try:  # Attempt to export top-features CSV and heatmap
            path_is_directory = resolve_path_represents_directory(
                str(file_path_obj)
            )  # Resolve whether artifact identity comes from a directory.
            dataset_base = (
                build_filename_safe_dataset_identity(resolve_canonical_dataset_identity(str(file_path_obj), True))
                if path_is_directory
                else file_path_obj.stem
            )  # Resolve artifact filename identity by path scope.
            experiment_run = get_current_experiment_run(config)  # Resolve run metadata for feature artifacts.
            top_csv = (
                stacking_dir / f"{dataset_base}_top_features_Run_{experiment_run}.csv"
            )  # Build path for top-features CSV
            top_png = (
                stacking_dir / f"{dataset_base}_top_features_Run_{experiment_run}.png"
            )  # Build path for feature usage heatmap
            export_top_features_csv(
                feature_counts_df, str(top_csv), dataset_file=str(file_path_obj)
            )  # Export aggregated feature counts to CSV
            generate_feature_usage_heatmap(
                feature_counts_df, str(top_png), dataset_file=str(file_path_obj)
            )  # Generate heatmap PNG of feature usage frequencies
        except Exception as e:
            print(
                f"{BackgroundColors.RED}Failed to export top-features CSV or heatmap: {e}{Style.RESET_ALL}"
            )  # Log export failure details
            send_exception_via_telegram(
                type(e), e, e.__traceback__
            )  # Notify via Telegram but do not interrupt main flow
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise
