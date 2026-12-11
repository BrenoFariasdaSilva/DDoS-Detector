"""Feature visualization for Stacking."""

from __future__ import annotations

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from colorama import Style
from pathlib import Path
from typing import Any
import json
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns


def build_tsne_output_directory(
    original_file_path,
    augmented_file_path,
    *,
    BackgroundColors: Any,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Build output directory path for t-SNE plots preserving nested dataset structure.

    :param original_file_path: Path to original dataset file
    :param augmented_file_path: Path to augmented dataset file
    :return: Path object for t-SNE output directory
    """
    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Building t-SNE output directory for:"
            f" {BackgroundColors.CYAN}{original_file_path}{Style.RESET_ALL}"
        )  # Output verbose message for directory creation

        original_path = Path(original_file_path)  # Create Path object for original file
        augmented_path = Path(augmented_file_path)  # Create Path object for augmented file

        datasets_keyword = "Datasets"  # Standard directory name in project structure
        relative_parts = []  # List to accumulate relative path components
        found_datasets = False  # Flag to track if Datasets directory was found

        for part in original_path.parts:  # Iterate through path components
            if found_datasets and part != original_path.name:  # After Datasets, before filename
                relative_parts.append(part)  # Add intermediate directories to relative path
            if part == datasets_keyword:  # Found the Datasets directory
                found_datasets = True  # Set flag to start collecting relative parts

        augmented_parent = augmented_path.parent  # Get parent directory of augmented file
        tsne_base = augmented_parent / "tsne_plots"  # Base directory for all t-SNE plots

        if relative_parts:  # If nested structure exists
            tsne_dir = tsne_base / Path(*relative_parts) / original_path.stem  # Preserve nested path
        else:  # Flat structure
            tsne_dir = tsne_base / original_path.stem  # Use filename stem only

        os.makedirs(tsne_dir, exist_ok=True)  # Create directory structure if it doesn't exist

        verbose_output(
            f"{BackgroundColors.GREEN}Created t-SNE directory: {BackgroundColors.CYAN}{tsne_dir}{Style.RESET_ALL}"
        )  # Output confirmation message

        return tsne_dir  # Return the output directory path
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def combine_and_label_augmentation_data(
    original_df,
    augmented_df=None,
    label_col=None,
    *,
    BackgroundColors: Any,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Combine original and augmented data with source labels for t-SNE visualization.

    :param original_df: DataFrame with original data
    :param augmented_df: DataFrame with augmented data (None for original-only)
    :param label_col: Name of the label/class column
    :return: Combined DataFrame with composite labels for visualization
    """
    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Combining and labeling data for t-SNE visualization...{Style.RESET_ALL}"
        )  # Output verbose message for data combination

        if label_col is None:  # No label column specified
            label_col = original_df.columns[-1]  # Use last column as label

        df_orig = original_df.copy()  # Copy original DataFrame to avoid modifying input

        if label_col in df_orig.columns:  # If label column exists
            df_orig['tsne_label'] = df_orig[label_col].astype(str) + "_original"  # Create composite label
        else:  # No label column found
            df_orig['tsne_label'] = "original"  # Use simple source label

        if augmented_df is not None:  # If augmented data provided
            df_aug = augmented_df.copy()  # Copy augmented DataFrame to avoid modifying input

            if label_col in df_aug.columns:  # If label column exists
                df_aug['tsne_label'] = df_aug[label_col].astype(str) + "_augmented"  # Create composite label
            else:  # No label column found
                df_aug['tsne_label'] = "augmented"  # Use simple source label

            combined_df = pd.concat([df_orig, df_aug], ignore_index=True)  # Concatenate DataFrames
        else:  # Original only
            combined_df = df_orig  # Use original DataFrame only

        return combined_df  # Return combined DataFrame with composite labels
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def prepare_numeric_features_for_tsne(
    df,
    exclude_col='tsne_label',
    *,
    BackgroundColors: Any,
    StandardScaler: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Extract and prepare numeric features from DataFrame for t-SNE.

    :param df: DataFrame with mixed features
    :param exclude_col: Column name to exclude from numeric extraction
    :return: Tuple (numeric_array, labels_array, success_flag)
    """
    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Preparing numeric features for t-SNE...{Style.RESET_ALL}"
        )  # Output verbose message for feature preparation

        if exclude_col in df.columns:  # If label column exists
            labels = df[exclude_col].values  # Extract labels as numpy array
            df_work = df.drop(columns=[exclude_col])  # Remove label column for numeric extraction
        else:  # No label column
            labels = np.array(['unknown'] * len(df))  # Create default labels
            df_work = df.copy()  # Use full DataFrame

        numeric_df = df_work.select_dtypes(include=np.number)  # Select only numeric columns

        if numeric_df.empty:  # No numeric columns found
            print(
                f"{BackgroundColors.YELLOW}Warning: No numeric features found for t-SNE generation.{Style.RESET_ALL}"
            )  # Print warning message
            return (None, None, False)  # Return failure tuple

        numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)  # Replace infinities with NaN
        numeric_df = numeric_df.fillna(numeric_df.median())  # Fill NaN with column median
        numeric_df = numeric_df.fillna(0)  # Fill remaining NaN with zero

        if numeric_df.shape[0] == 0 or numeric_df.shape[1] == 0:  # Empty result after cleaning
            print(
                f"{BackgroundColors.YELLOW}Warning: No valid numeric data remaining after cleaning.{Style.RESET_ALL}"
            )  # Print warning message
            return (None, None, False)  # Return failure tuple

        X = numeric_df.values  # Extract values as numpy array

        try:  # Attempt feature scaling
            scaler = StandardScaler()  # Initialize standard scaler
            X_scaled = scaler.fit_transform(X)  # Scale features to zero mean and unit variance
        except Exception as e:  # Scaling failed
            _exit_if_coordinator_memory_exhaustion()
            print(
                f"{BackgroundColors.YELLOW}Warning: Feature scaling failed: {e}. Using unscaled data.{Style.RESET_ALL}"
            )  # Print warning message
            X_scaled = X  # Use unscaled data as fallback

        return (X_scaled, labels, True)  # Return scaled features, labels, and success flag
    except Exception as e:
        _exit_if_coordinator_memory_exhaustion()
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def aggregate_feature_usage(results_df, top_n=None, *, CONFIG: dict):
    """
    Aggregate feature usage counts from a results DataFrame.

    :param results_df: DataFrame containing at least `features_list` and `model` columns
    :param top_n: Optional integer for number of top features to return (None => use config)
    :return: DataFrame indexed by feature with columns per model and a `total` column, limited to top-N features
    """
    try:
        if results_df is None or results_df.empty:  # Validate input presence
            raise ValueError("results_df is empty or None")  # Signal caller about empty input

        cfg_top_n = CONFIG.get("stacking", {}).get("top_n_features_heatmap", 15)  # Read default from config
        n = top_n if top_n is not None else cfg_top_n  # Determine effective top-N
        n = int(n)  # Ensure integer type for downstream logic

        counts: dict[Any, Any] = {}  # Dictionary to accumulate counts per model per feature

        for _, row in results_df.iterrows():  # Iterate rows to parse feature lists
            raw = row.get("features_list", None)  # Extract raw features_list value
            model_name = row.get("model", "AllModels")  # Extract model identifier or fallback

            if pd.isna(raw) or raw is None:  # Skip empty feature lists
                continue  # Nothing to count for this row

            features = []  # Prepare list of parsed feature names

            if isinstance(raw, str) and raw.strip().startswith("["):  # JSON-array string
                try:
                    features = json.loads(raw)  # Parse JSON list into Python list
                except Exception:
                    _exit_if_coordinator_memory_exhaustion()
                    features = [f.strip() for f in raw.strip().strip('[]').split(",") if f.strip()]  # Fallback split
            elif isinstance(raw, str):
                features = [f.strip() for f in raw.split(",") if f.strip()]  # Comma-separated string parsing
            elif isinstance(raw, (list, tuple)):  # Already a list/tuple
                features = list(raw)  # Normalize to list
            else:
                features = [str(raw)]  # Convert unexpected types to single-item list

            for feat in features:  # Count each feature occurrence
                if feat == "":  # Skip empty strings
                    continue  # Ignore empty tokens
                counts.setdefault(feat, {}).setdefault(model_name, 0)  # Ensure nested dict entry exists
                counts[feat][model_name] += 1  # Increment count for this feature-model pair

        if not counts:  # If still empty after processing
            return pd.DataFrame()  # Return empty DataFrame to caller

        feature_index = sorted(list(counts.keys()))  # Sorted feature list for deterministic ordering
        model_names = sorted({m for feat in counts.values() for m in feat.keys()})  # Sorted model list

        matrix = []  # Rows for building DataFrame
        for feat in feature_index:  # Build each row of counts
            row_vals = [counts[feat].get(m, 0) for m in model_names]  # Get counts per model with zero fill
            matrix.append(row_vals)  # Append the row values

        df_counts = pd.DataFrame(
            matrix, index=pd.Index(feature_index), columns=pd.Index(model_names)
        )  # Build counts DataFrame
        df_counts["total"] = df_counts.sum(axis=1)  # Compute total occurrences across models
        df_counts = df_counts.sort_values("total", ascending=False)  # Sort by total descending for top-N selection

        top_n_effective = min(n, len(df_counts))  # Cap top-N to available features
        return df_counts.head(top_n_effective)  # Return top-N slice
    except Exception:
        _exit_if_coordinator_memory_exhaustion()
        raise  # Propagate exceptions to caller (no silent failures)


def export_top_features_csv(
    feature_counts_df,
    csv_path,
    dataset_file=None,
    *,
    CONFIG: dict,
    get_stacking_output_dir: Callable[..., Any],
    validate_output_path: Callable[..., Any],
):
    """
    Export aggregated top-N feature counts to CSV.

    :param feature_counts_df: DataFrame produced by aggregate_feature_usage()
    :param csv_path: Destination CSV path
    :return: Path to saved CSV file
    """
    try:
        if feature_counts_df is None or feature_counts_df.empty:  # Validate presence
            feature_counts_df = pd.DataFrame()  # Create empty DataFrame for consistent output

        out_path = Path(csv_path)  # Normalize to Path object
        out_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure parent directory exists
        if dataset_file is None:
            raise RuntimeError("dataset_file must be provided to safely resolve stacking results directory")
        base = get_stacking_output_dir(dataset_file, CONFIG)
        validate_output_path(base, str(out_path))
        feature_counts_df.to_csv(str(out_path), index=True)  # Write DataFrame to CSV including index (feature names)
        return str(out_path)  # Return string path to caller
    except Exception:
        raise  # Propagate exceptions


def generate_feature_usage_heatmap(
    feature_counts_df,
    output_path,
    dataset_file=None,
    *,
    CONFIG: dict,
    ensure_figure_min_4k_and_save: Callable[..., Any],
    get_stacking_output_dir: Callable[..., Any],
    validate_output_path: Callable[..., Any],
):
    """
    Generate and save a heatmap PNG from feature counts DataFrame.

    :param feature_counts_df: DataFrame indexed by feature with per-model columns and a `total` column
    :param output_path: Destination PNG path
    :return: Path to saved PNG file
    """
    try:
        if feature_counts_df is None or feature_counts_df.empty:  # If no data, create a minimal empty heatmap
            fig, ax = plt.subplots(figsize=(6, 2))  # Create small figure for empty state
            ax.text(0.5, 0.5, "No features available", ha="center", va="center")  # Informative message
            ax.set_axis_off()  # Hide axes for empty message
            out_png = str(Path(output_path))  # Compute output path
            Path(out_png).parent.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
            if dataset_file is None:
                raise RuntimeError("dataset_file must be provided to safely resolve stacking results directory")
            base = get_stacking_output_dir(dataset_file, CONFIG)
            validate_output_path(base, out_png)
            ensure_figure_min_4k_and_save(fig=fig, path=out_png, bbox_inches="tight")  # Save PNG to disk
            plt.close(fig)  # Close the figure to free memory
            return out_png  # Return path to generated PNG

        data = feature_counts_df.drop(
            columns=[c for c in feature_counts_df.columns if c == "total"], errors="ignore"
        )  # Drop total for heatmap columns
        data = data.astype(int)  # Ensure integer type for plotting annotations

        n_rows = data.shape[0]  # Number of features (rows)
        n_cols = data.shape[1]  # Number of models (columns)
        height = max(2, 0.4 * n_rows)  # Heuristic height for readability
        width = max(4, 0.8 * n_cols)  # Heuristic width for readability

        fig, ax = plt.subplots(figsize=(width, height))  # Create figure with computed size
        sns.heatmap(data, annot=True, fmt="d", cmap="YlGnBu", cbar=True, ax=ax)  # Draw annotated heatmap
        ax.set_ylabel("")  # Keep y-axis label minimal
        ax.set_xlabel("")  # Keep x-axis label minimal
        plt.yticks(rotation=0)  # Ensure feature labels horizontal for readability
        plt.xticks(rotation=45, ha="right")  # Rotate column labels for space
        out_png = str(Path(output_path))  # Normalize output path to string
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)  # Ensure parent directory exists
        plt.tight_layout()  # Tighten layout before saving
        ensure_figure_min_4k_and_save(fig=fig, path=out_png, dpi=300)  # Save figure to PNG with good resolution
        plt.close(fig)  # Close the figure to release resources
        return out_png  # Return saved PNG path
    except Exception:
        raise  # Propagate exceptions to caller
