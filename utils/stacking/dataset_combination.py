"""Dataset combination for Stacking."""

from __future__ import annotations

from collections.abc import Callable
from colorama import Style
from typing import Any
import gc
import json
import numpy as np
import os
import pandas as pd


def process_single_file(
    f,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    detect_label_column: Callable[..., Any],
    load_dataset: Callable[..., Any],
    preprocess_dataframe: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
    write_memory_phase_event: Callable[..., Any],
):
    """
    Process a single dataset file: load, preprocess, and extract target and features.

    :param f: Path to the dataset CSV file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (df_clean, target_col, feat_cols) or None if invalid
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        progress_idx = config.get("execution", {}).get(
            "progress_index", None
        )  # Get progress index from config when provided
        progress_total = config.get("execution", {}).get(
            "progress_total", None
        )  # Get progress total from config when provided
        if progress_idx is not None and progress_total is not None:  # If both progress values are present
            verbose_output(
                f"{BackgroundColors.GREEN}Processing file [{progress_idx}/{progress_total}]:"
                f" {BackgroundColors.CYAN}{f}{Style.RESET_ALL}",
                config=config,
            )  # Output the verbose message with index
        else:  # If no progress metadata is available
            verbose_output(
                f"{BackgroundColors.GREEN}Processing file: {BackgroundColors.CYAN}{f}{Style.RESET_ALL}", config=config
            )  # Output the verbose message without index

        write_memory_phase_event(
            "before_each_source_file_load",
            config=config,
            dataset_source=f,
            dataset_identity=os.path.basename(str(f)),
            event_outcome="starting",
        )  # Publish source-file load start
        df = load_dataset(f, config=config)  # Load the dataset from the file
        if df is None:  # If loading failed
            write_memory_phase_event(
                "after_each_source_file_load",
                config=config,
                dataset_source=f,
                dataset_identity=os.path.basename(str(f)),
                event_outcome="load_failed",
            )  # Publish failed source-file load
            return None  # Return None

        from utils.stacking.run_artifacts import retain_constituent

        retain_constituent(f, df, config)
        df_clean = preprocess_dataframe(
            df, remove_zero_variance=False, config=config
        )  # Fit the mask on the combined training split, never on individual constituents.

        del df  # Release raw dataframe to free memory after preprocessing
        gc.collect()  # Force garbage collection to reclaim memory from deleted raw dataframe

        if df_clean is None or df_clean.empty:  # If preprocessing failed or dataframe is empty
            write_memory_phase_event(
                "after_each_source_file_load",
                config=config,
                dataset_source=f,
                dataset_identity=os.path.basename(str(f)),
                event_outcome="empty_after_preprocessing",
            )  # Publish empty source-file result
            return None  # Return None

        target_col = df_clean.columns[-1]  # Preprocessing has resolved and normalized the source target.
        legacy_target = detect_label_column(df_clean.columns.tolist())
        if not config.get("dataset", {}).get("target_column") and legacy_target not in (None, target_col):
            raise ValueError(
                f"Historical combined detection selected {legacy_target!r} instead of {target_col!r}. "
                "Set --target-column or dataset.target_column to isolate the corrected combined results."
            )
        feat_cols = [
            c for c in df_clean.columns if c != target_col and pd.api.types.is_numeric_dtype(df_clean[c])
        ]  # Get numeric feature columns excluding label column
        if not feat_cols:  # If no numeric features
            write_memory_phase_event(
                "after_each_source_file_load",
                config=config,
                dataset_source=f,
                dataset_identity=os.path.basename(str(f)),
                row_count=len(df_clean),
                feature_count=0,
                event_outcome="no_numeric_features",
            )  # Publish unusable source-file result
            return None  # Return None

        write_memory_phase_event(
            "after_each_source_file_load",
            config=config,
            dataset_source=f,
            dataset_identity=os.path.basename(str(f)),
            row_count=len(df_clean),
            feature_count=len(feat_cols),
            attack_scope=target_col,
            event_outcome="loaded",
        )  # Publish successful source-file load
        return (df_clean, target_col, feat_cols)  # Return the processed data
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def handle_target_column_consistency(
    target_col_name,
    this_target,
    f,
    df_clean,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Handle target column consistency by renaming if necessary.

    :param target_col_name: Current target column name (or None)
    :param this_target: Target column name in this file
    :param f: File path for warning message
    :param df_clean: DataFrame to rename if needed
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (updated_target_col_name, updated_df_clean)
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Verifying target column consistency for:"
            f" {BackgroundColors.CYAN}{f}{Style.RESET_ALL} (target:"
            f" {BackgroundColors.CYAN}{this_target}{Style.RESET_ALL})...{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        if target_col_name is None:  # If target column not set yet
            target_col_name = this_target  # Set it to this target
        elif this_target != target_col_name:  # If target column name differs
            print(
                f"{BackgroundColors.YELLOW}Warning: target column name mismatch: {f} uses {this_target} while others"
                f" use {target_col_name}. Trying to proceed by renaming.{Style.RESET_ALL}"
            )  # Print warning
            df_clean = df_clean.rename(columns={this_target: target_col_name})  # Rename the column

        return (target_col_name, df_clean)  # Return updated values
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def intersect_features(
    common_features,
    feat_cols,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Intersect features with common features set.

    :param common_features: Current common features set (or None)
    :param feat_cols: Feature columns in this file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Updated common features set
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Intersecting features for current file...{Style.RESET_ALL}", config=config
        )  # Output the verbose message

        if common_features is None:  # If common features not set yet
            common_features = set(feat_cols)  # Initialize with this file's features
        else:  # Otherwise, intersect with existing common features
            common_features &= set(feat_cols)  # Update common features

        return common_features  # Return updated common features
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def find_common_features_and_target(
    processed_files,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    handle_target_column_consistency: Callable[..., Any],
    intersect_features: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Find common features and consistent target column from processed files.

    :param processed_files: List of (f, df_clean, target_col, feat_cols)
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (common_features, target_col_name, dfs) or (None, None, []) if invalid
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Finding common features and target column among processed"
            f" files...{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        dfs = []  # Initialize list to store valid dataframes
        common_features = None  # Initialize set for common features
        target_col_name = None  # Initialize target column name

        for f, df_clean, this_target, feat_cols in processed_files:  # Iterate over processed files
            target_col_name, df_clean = handle_target_column_consistency(
                target_col_name, this_target, f, df_clean, config=config
            )  # Handle target consistency
            common_features = intersect_features(common_features, feat_cols, config=config)  # Intersect features
            dfs.append((f, df_clean))  # Add the file and cleaned dataframe to the list

        if not dfs or not common_features:  # If no valid dataframes or no common features
            return (None, None, [])  # Return invalid

        if target_col_name is None:  # If no target column was found
            return (None, None, [])  # Return invalid

        common_features = sorted(list(common_features))  # Sort the common features list
        return (common_features, target_col_name, dfs)  # Return the results
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def create_reduced_dataframes(
    dfs,
    common_features,
    target_col_name,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Create reduced dataframes with only common features and target.

    :param dfs: List of (f, df_clean)
    :param common_features: List of common feature names
    :param target_col_name: Name of the target column
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of reduced dataframes
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Creating reduced dataframes with common features and target...{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        reduced_dfs = []  # Initialize list for reduced dataframes
        for idx, (f, df_clean) in enumerate(dfs):  # Iterate over valid dataframes with index for memory release
            cols_to_keep = [
                c for c in common_features if c in df_clean.columns
            ]  # Get common features present in this df
            cols_to_keep.append(target_col_name)  # Add the target column
            reduced = df_clean.loc[
                :, cols_to_keep
            ].copy()  # Create reduced dataframe with only common features and target
            reduced_dfs.append(reduced)  # Add to list

            dfs[idx] = (f, None)  # Release original full dataframe reference to free memory

        del dfs  # Release the dfs list reference after building all reduced dataframes
        gc.collect()  # Force garbage collection to reclaim memory from released original dataframes

        return reduced_dfs  # Return the reduced dataframes
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def combine_and_clean_dataframes(
    reduced_dfs,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Combine reduced dataframes, clean, and validate.

    :param reduced_dfs: List of reduced dataframes
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Combined dataframe or None if empty
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Combining reduced dataframes and cleaning...{Style.RESET_ALL}", config=config
        )  # Output the verbose message

        combined = pd.concat(reduced_dfs, ignore_index=True)  # Concatenate all reduced dataframes

        del reduced_dfs  # Release list of reduced dataframes to free memory after concatenation
        gc.collect()  # Force garbage collection to reclaim memory from deleted reduced dataframes

        combined.replace(
            [np.inf, -np.inf], np.nan, inplace=True
        )  # Replace infinite values with NaN in-place to save memory
        combined.dropna(inplace=True)  # Drop rows with NaN values in-place to avoid creating a copy

        if combined.empty:  # If combined dataframe is empty
            print(
                f"{BackgroundColors.RED}Combined dataset is empty after alignment and NaN removal.{Style.RESET_ALL}"
            )  # Print error
            return None  # Return None

        return combined  # Return the combined dataframe
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def combine_dataset_files(
    files_list,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    combine_and_clean_dataframes: Callable[..., Any],
    create_reduced_dataframes: Callable[..., Any],
    find_common_features_and_target: Callable[..., Any],
    process_single_file: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Load, preprocess and combine multiple dataset CSVs into a single DataFrame.

    :param files_list: List of dataset CSV file paths to combine
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Combined DataFrame with aligned features and target, or None if no compatible files found
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Combining dataset files: {BackgroundColors.CYAN}{files_list}{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        processed_files = []  # Initialize list for processed file data
        total_files = len(files_list)  # Compute total number of files for progress reporting
        for idx, f in enumerate(files_list, start=1):  # Iterate over each file with index for progress
            cfg = dict(config)  # Create shallow copy of config to avoid mutating caller config
            exec_cfg = dict(cfg.get("execution", {}))  # Copy nested execution config for modification
            exec_cfg["progress_index"] = idx  # Set current file index in execution config
            exec_cfg["progress_total"] = total_files  # Set total files count in execution config
            cfg["execution"] = exec_cfg  # Assign modified execution config back into config copy
            result = process_single_file(f, config=cfg)  # Process the single file with progress info in config
            if result is not None:  # If processing succeeded
                df_clean, target_col, feat_cols = result  # Unpack the result
                processed_files.append((f, df_clean, target_col, feat_cols))  # Add to processed list

        if not processed_files:  # If no files were processed successfully
            print(
                f"{BackgroundColors.RED}No compatible files found to combine for dataset:"
                f" {files_list}.{Style.RESET_ALL}"
            )  # Print error
            return None  # Return None

        common_features, target_col_name, dfs = find_common_features_and_target(
            processed_files, config=config
        )  # Find common features and target
        if common_features is None:  # If finding common features failed
            print(f"{BackgroundColors.RED}No valid target column found.{Style.RESET_ALL}")  # Print error
            del processed_files  # Release processed files to free memory on failure path
            gc.collect()  # Force garbage collection on failure path
            return None  # Return None

        del processed_files  # Release processed files list to free memory before creating reduced dataframes
        gc.collect()  # Force garbage collection to reclaim memory from released processed files

        combined_inputs = tuple(path for path, _ in dfs)
        reduced_dfs = create_reduced_dataframes(
            dfs, common_features, target_col_name, config=config
        )  # Create reduced dataframes
        combined = combine_and_clean_dataframes(reduced_dfs, config=config)  # Combine and clean the dataframes

        if combined is not None:
            from utils.stacking.selection_validation import training_columns

            combined = training_columns(combined, config)
            combined.attrs['combined_inputs'] = combined_inputs
        return combined, target_col_name  # Return the combined dataframe and target column name
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def concat_files_into_combined_files_df(
    processed_files_with_labels,
    common_features_list,
    attack_types_set,
    config,
    *,
    BackgroundColors: Any,
    LSTM_ROW_ORDER_COLUMN: Any,
    LSTM_SOURCE_FILE_COLUMN: Any,
    verbose_output: Callable[..., Any],
    write_memory_phase_event: Callable[..., Any],
):
    """
    Align and concatenate labeled files, then clean infinite and missing values.

    :param processed_files_with_labels: List of tuples (file_path, df_clean, target_col, feat_cols, attack_label).
    :param common_features_list: Sorted list of feature column names shared across all files.
    :param attack_types_set: Set of unique attack type strings used to build the final sorted list.
    :param config: Configuration dictionary passed through for verbose output.
    :return: Tuple of (combined_df, attack_types_list) on success, or None when the result is empty after cleaning.
    """
    original_sizes = tuple(df.attrs.get("selection_size", len(df)) for _, df, *_ in processed_files_with_labels)
    combined_parts = []  # Initialize list to accumulate dataframe parts

    total_samples = sum(
        len(df_clean) for _, df_clean, _, _, _ in processed_files_with_labels
    )  # Calculate total samples across all processed files for percentage reporting

    for idx, (f, df_clean, this_target, feat_cols, attack_label) in enumerate(
        processed_files_with_labels
    ):  # Iterate over processed files with index
        if "attack_type" in common_features_list:
            raise ValueError("Rename predictor 'attack_type' before combining files. It is reserved for the target.")
        df_subset = df_clean[common_features_list].copy(
            deep=False
            # Own the column container without duplicating numeric buffers; only metadata/target columns are
            # assigned below.
        )
        df_subset[LSTM_SOURCE_FILE_COLUMN] = str(f)  # Preserve source-file grouping for later verified LSTM windows.
        df_subset[LSTM_ROW_ORDER_COLUMN] = (
            df_clean.index.to_numpy(copy=False)
            if pd.api.types.is_integer_dtype(df_clean.index.dtype)
            else df_clean.index.astype(str)
        )  # Preserve pre-concat row chronology for LSTM only.
        df_subset["attack_type"] = df_clean[
            this_target
        ].values  # Preserve original label column values to maintain benign and attack class integrity
        combined_parts.append(df_subset)  # Append to combined parts list

        processed_files_with_labels[idx] = (
            f,
            None,
            this_target,
            feat_cols,
            attack_label,
        )  # Release original full dataframe reference to free memory

        samples_count = len(df_subset)  # Get sample count contributed by the current attack type
        samples_percentage = (
            (samples_count / total_samples) * 100 if total_samples else 0.0
        )  # Calculate percentage contribution to the final combined dataset

        verbose_output(
            f"{BackgroundColors.GREEN}Added {BackgroundColors.CYAN}{samples_count}{BackgroundColors.GREEN} samples from"
            f" {BackgroundColors.CYAN}{attack_label}{BackgroundColors.GREEN}"
            f" ({BackgroundColors.CYAN}{samples_percentage:.2f}%{BackgroundColors.GREEN} of total){Style.RESET_ALL}",
            config=config,
        )  # Output samples added message including percentage contribution

    if processed_files_with_labels:
        del df_clean, df_subset  # Release the final loop aliases before concatenation.
    gc.collect()  # Force garbage collection to reclaim memory from released original dataframes

    write_memory_phase_event(
        "before_combined_dataframe_creation",
        config=config,
        source_file_count=len(processed_files_with_labels),
        feature_count=len(common_features_list),
        attack_scope=sorted(list(attack_types_set)),
        train_sample_count=total_samples,
        event_outcome="starting",
    )  # Publish combined dataframe creation start
    combined_df = pd.concat(combined_parts, ignore_index=True)  # Concatenate all parts into single dataframe

    # Record successful inputs before discarding their frames. Discovery may include skipped files.
    from utils.stacking.target_resolution import Target

    combined_df.attrs["combined_inputs"] = tuple(item[0] for item in processed_files_with_labels)
    combined_df.attrs["selection_targets"] = tuple(item[2] for item in processed_files_with_labels)
    combined_df.attrs["selection_sizes"] = original_sizes
    combined_df.attrs["classification_source"] = Target(config.get("dataset", {}).get("target_column"), "source")
    del combined_parts  # Release list of dataframe parts to free memory after concatenation
    gc.collect()  # Force garbage collection to reclaim memory from deleted parts list

    combined_df.replace(
        [np.inf, -np.inf], np.nan, inplace=True
    )  # Replace infinite values with NaN in-place to save memory
    combined_df.dropna(inplace=True)  # Drop rows with NaN values in-place to avoid creating a copy

    if combined_df.empty:  # If combined dataframe is empty after cleaning
        print(
            f"{BackgroundColors.RED}Combined files evaluation dataset is empty after cleaning.{Style.RESET_ALL}"
        )  # Print error
        write_memory_phase_event(
            "after_combined_dataframe_creation",
            config=config,
            source_file_count=len(processed_files_with_labels),
            feature_count=len(common_features_list),
            attack_scope=sorted(list(attack_types_set)),
            event_outcome="empty_after_cleaning",
        )  # Publish failed combined dataframe creation
        return None  # Signal failure to caller

    attack_types_list = sorted(list(attack_types_set))  # Convert attack types set to sorted list
    write_memory_phase_event(
        "after_combined_dataframe_creation",
        config=config,
        source_file_count=len(processed_files_with_labels),
        row_count=len(combined_df),
        feature_count=len(common_features_list),
        attack_scope=attack_types_list,
        event_outcome="created",
    )  # Publish successful combined dataframe creation
    print(
        f"{BackgroundColors.GREEN}Combined files evaluation dataset feature list:"
        f" {BackgroundColors.CYAN}{json.dumps(common_features_list, ensure_ascii=False)}{Style.RESET_ALL}"
    )  # Print all dataset features excluding target and reserved LSTM metadata
    from utils.stacking.selection_validation import training_columns

    combined_df = training_columns(combined_df, config)
    return combined_df, attack_types_list  # Return combined dataframe and attack types list


def compute_common_features_across_files(
    processed_files_with_labels, config, *, BackgroundColors: Any, verbose_output: Callable[..., Any]
):
    """
    Compute the intersection of feature columns across all processed files and determine the common target column name.

    :param processed_files_with_labels: List of tuples (file_path, df_clean, target_col, feat_cols, attack_label).
    :param config: Configuration dictionary passed through for verbose output.
    :return: Tuple of (common_features_list, target_col_name) on success, or None when no common features exist.
    """
    common_features = None  # Initialize common features set
    target_col_name = None  # Initialize target column name

    for (
        f,
        df_clean,
        this_target,
        feat_cols,
        attack_label,
    ) in processed_files_with_labels:  # Iterate over processed files
        if target_col_name is None:  # If target not yet set
            target_col_name = this_target  # Set target column name

        if common_features is None:  # If common features not yet initialized
            common_features = set(feat_cols)  # Initialize with first file's features
        else:  # If common features already initialized
            common_features = common_features.intersection(set(feat_cols))  # Intersect with current file's features

    if not common_features:  # If no common features found
        print(
            f"{BackgroundColors.RED}No common features found across files for combined files"
            f" evaluation.{Style.RESET_ALL}"
        )  # Print error
        return None  # Signal failure to caller

    common_features_list = sorted(list(common_features))  # Convert to sorted list
    verbose_output(
        f"{BackgroundColors.GREEN}Common features list for combined files evaluation - {len(common_features_list)}"
        f" features: {BackgroundColors.CYAN}{json.dumps(common_features_list, ensure_ascii=False)}{Style.RESET_ALL}",
        config=config,
    )  # Output the complete sorted list of common dataset features
    return common_features_list, target_col_name  # Return common features and target column name


def process_files_and_extract_labels(
    files_list,
    config,
    *,
    BackgroundColors: Any,
    extract_attack_label_from_path: Callable[..., Any],
    process_single_file: Callable[..., Any],
    verbose_output: Callable[..., Any],
):
    """
    Process each dataset file and collect its attack label for combined evaluation.

    :param files_list: List of dataset CSV file paths to process.
    :param config: Configuration dictionary passed through to processing helpers.
    :return: Tuple of (processed_files_with_labels, attack_types_set) on success, or None when no files could be
        processed.
    """
    processed_files_with_labels = []  # Initialize list for processed file data with attack labels
    attack_types_set = set()  # Initialize set to track unique attack types

    total_files = len(files_list)  # Compute total number of files for progress reporting
    for idx, f in enumerate(files_list, start=1):  # Iterate over each file with index for progress
        cfg = dict(config)  # Create shallow copy of config to avoid mutating caller config
        exec_cfg = dict(cfg.get("execution", {}))  # Copy nested execution config for modification
        exec_cfg["progress_index"] = idx  # Set current file index in execution config
        exec_cfg["progress_total"] = total_files  # Set total files count in execution config
        cfg["execution"] = exec_cfg  # Assign modified execution config back into config copy
        result = process_single_file(f, config=cfg)  # Process every source with mandatory zero-variance removal.
        if result is not None:  # If processing succeeded
            df_clean, target_col, feat_cols = result  # Unpack the result
            attack_label = extract_attack_label_from_path(f)  # Extract attack type from filename for tuple reference
            classes = df_clean[target_col].unique()  # Extract all unique classes from the label column
            for cls in classes:  # Iterate over all unique classes found in this file
                attack_types_set.add(str(cls))  # Add each class to the global attack types set
            processed_files_with_labels.append(
                (f, df_clean, target_col, feat_cols, attack_label)
            )  # Add to processed list with label
        else:  # If processing failed
            verbose_output(
                f"{BackgroundColors.YELLOW}Skipping file due to processing failure:"
                f" {BackgroundColors.CYAN}{f}{Style.RESET_ALL}",
                config=cfg,
            )  # Output warning message including progress when available

    if not processed_files_with_labels:  # If no files were processed successfully
        print(
            f"{BackgroundColors.RED}No compatible files found to combine for combined files evaluation"
            f" dataset.{Style.RESET_ALL}"
        )  # Print error message
        return None  # Signal failure to caller

    print(
        f"{BackgroundColors.GREEN}Found {BackgroundColors.CYAN}{len(attack_types_set)}{BackgroundColors.GREEN} unique"
        " attack types for combined files evaluation:"
        f" {BackgroundColors.CYAN}{sorted(attack_types_set)}{Style.RESET_ALL}"
    )  # Print attack types summary
    return processed_files_with_labels, attack_types_set  # Return processed data and attack types set


def combine_files_for_combined_evaluation(
    files_list,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    compute_common_features_across_files: Callable[..., Any],
    concat_files_into_combined_files_df: Callable[..., Any],
    process_files_and_extract_labels: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Combine multiple dataset files into a single combined files evaluation dataset.

    Each file represents a different attack type and becomes a unique class label.

    :param files_list: List of dataset CSV file paths to combine for combined files evaluation
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (combined_df, attack_types_list, target_col_name) or (None, None, None) if failed
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Combining files for combined files evaluation:"
            f" {BackgroundColors.CYAN}{len(files_list)} files{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        if not files_list:  # If files list is empty
            print(
                f"{BackgroundColors.RED}No files provided for combined files evaluation combination.{Style.RESET_ALL}"
            )  # Print error message
            return (None, None, None)  # Return None tuple

        process_result = process_files_and_extract_labels(
            files_list, config
        )  # Process files with mandatory zero-variance removal before combination.
        if process_result is None:  # If processing failed
            return (None, None, None)  # Return failure tuple
        processed_files_with_labels, attack_types_set = process_result  # Unpack processed data and attack types set

        feature_result = compute_common_features_across_files(
            processed_files_with_labels, config
        )  # Compute common features across all files
        if feature_result is None:  # If no common features found
            del processed_files_with_labels  # Release processed files to free memory on failure path
            gc.collect()  # Force garbage collection on failure path
            return (None, None, None)  # Return failure tuple
        common_features_list, target_col_name = feature_result  # Unpack common features and target column name

        concat_result = concat_files_into_combined_files_df(
            processed_files_with_labels, common_features_list, attack_types_set, config
        )  # Concatenate files into combined files evaluation dataframe

        del processed_files_with_labels  # Release individual dataframes to free memory after concatenation
        gc.collect()  # Force garbage collection to reclaim memory from released individual dataframes

        if concat_result is None:  # If concatenation failed
            return (None, None, None)  # Return failure tuple

        if (
            not isinstance(concat_result, (list, tuple)) or len(concat_result) != 2
        ):  # Verify concat_result is iterable and has exactly two items
            print(
                f"{BackgroundColors.RED}Unexpected return from concat_files_into_combined_files_df:"
                f" {type(concat_result)}{Style.RESET_ALL}"
            )  # Log unexpected return type for diagnosis
            err_val = ValueError(
                "concat_files_into_combined_files_df returned unexpected format"
            )  # Create ValueError to describe unexpected format
            send_exception_via_telegram(
                type(err_val), err_val, err_val.__traceback__
            )  # Notify via Telegram about unexpected format
            return (None, None, None)  # Return failure tuple due to unexpected format

        result = tuple(concat_result)  # Convert verified concat_result into tuple for safe unpacking
        combined_df, attack_types_list = result  # Unpack combined dataframe and attack types list after casting
        return (
            combined_df,
            attack_types_list,
            'attack_type',
        )  # Return combined dataframe, attack types list, and target column name
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics
