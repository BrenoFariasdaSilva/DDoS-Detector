"""Synthetic inputs for Stacking."""

from __future__ import annotations

from collections.abc import Callable
from colorama import Style
from fractions import Fraction
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from typing import Any
from typing import Dict
from typing import Optional
import gc
import numpy as np
import pandas as pd

from utils.stacking.augmentation_selection import NESTED_SELECTION, allocate_policy_quotas
from utils.stacking.nested_augmentation import candidate_class_counts, proportional_quotas
from utils.stacking.nested_augmentation import select_nested_positions


def find_data_augmentation_file(
    original_file_path,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    resolve_format_extension: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Find the corresponding data augmentation artifact for an original dataset file.

    Matches configured naming: <parent>/Data_Augmentation/Samples/<stem><augmentation suffix><format extension>.

    :param original_file_path: Path to the original CSV file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Path to the augmented file if it exists, None otherwise
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Looking for data augmentation file for:"
            f" {BackgroundColors.CYAN}{original_file_path}{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        data_augmentation_suffix = config.get("stacking", {}).get(
            "data_augmentation_suffix", "_data_augmented"
        )  # Read the augmentation-specific suffix without using generic result artifact naming
        original_path = Path(original_file_path)  # Create Path object from the original file path
        data_aug_dir = config.get("paths", {}).get(
            "data_augmentation_dir", "Data_Augmentation"
        )  # Use configured data augmentation base directory name
        data_aug_sample_dir = config.get("paths", {}).get(
            "data_augmentation_sample_dir", "Samples"
        )  # Use configured augmented samples subdirectory name
        augmented_dir = (
            original_path.parent / data_aug_dir / data_aug_sample_dir
        )  # Build data augmentation samples subdirectory path using config
        augmentation_format = config.get("stacking", {}).get(
            "augmentation_file_format", "csv"
        )  # Read configured augmentation file format
        augmentation_extension = resolve_format_extension(
            augmentation_format
        )  # Resolve format string to file extension
        augmented_filename = (  # Build augmented filename with configured extension
            f"{original_path.stem}{data_augmentation_suffix}{augmentation_extension}"
        )
        augmented_file = augmented_dir / augmented_filename  # Construct the full augmented file path

        if augmented_file.is_file():  # Verify the configured augmented artifact is a regular file
            verbose_output(
                f"{BackgroundColors.GREEN}Found augmented file:"
                f" {BackgroundColors.CYAN}{augmented_file}{Style.RESET_ALL}",
                config=config,
            )  # Output success message with the found path
            return str(augmented_file)  # Return the augmented file path as a string

        verbose_output(
            f"{BackgroundColors.YELLOW}No augmented file found for:"
            f" {BackgroundColors.CYAN}{original_file_path}{BackgroundColors.YELLOW}. Expected:"
            f" {BackgroundColors.CYAN}{augmented_file}{Style.RESET_ALL}",
            config=config,
        )  # Output warning with expected path for debugging
        return None  # Return None when no augmented file is found
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_augmented_files_for_combined_evaluation(
    original_files_list,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    find_data_augmentation_file: Callable[..., Any],
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Load augmented data files corresponding to original files for combined files evaluation mode.

    :param original_files_list: List of original dataset CSV file paths
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of augmented file paths (None entries where augmented file not found)
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG as fallback

        verbose_output(  # Emit verbose startup message for combined files evaluation augmentation loading
            f"{BackgroundColors.GREEN}Loading augmented files for combined files evaluation mode:"
            f" {BackgroundColors.CYAN}{len(original_files_list)} files{Style.RESET_ALL}",
            config=config,
        )

        augmented_files = []  # Prepare list to preserve alignment with originals (None = missing)
        found_count = 0  # Counter for how many augmented files were found
        total_originals = len(original_files_list)  # Compute total count for progress

        for idx, original_file in enumerate(original_files_list, start=1):  # Iterate originals with index for progress
            augmented_file = find_data_augmentation_file(
                original_file, config=config
            )  # Locate augmented file path or None
            if augmented_file is not None:  # If an augmented file exists for this original
                augmented_files.append(augmented_file)  # Append the found augmented file path
                found_count += 1  # Increment found counter
            else:  # If no augmented file exists for this original
                verbose_output(  # Emit a per-file informative warning to verbose output including progress
                    f"{BackgroundColors.YELLOW}No augmented file found for:"
                    f" {BackgroundColors.CYAN}[{idx}/{total_originals}] {original_file}{Style.RESET_ALL}",
                    config=config,
                )  # Output missing-augmented-file warning with progress indicator
                augmented_files.append(None)  # Preserve index alignment with None placeholder

        if found_count == 0:  # If none were found across all originals
            print(  # Print a consolidated warning about missing augmented files
                f"{BackgroundColors.YELLOW}No augmented files found for any original files in combined files evaluation"
                f" mode.{Style.RESET_ALL}"
            )
        else:  # If at least one augmented file was found
            print(  # Print a consolidated summary of found augmented files
                f"{BackgroundColors.GREEN}Found"
                f" {BackgroundColors.CYAN}{found_count}/{len(original_files_list)}{BackgroundColors.GREEN} augmented"
                f" files for combined files evaluation mode.{Style.RESET_ALL}"
            )

        return augmented_files  # Return the list preserving None placeholders for missing entries
    except Exception as e:  # On any exception, ensure logging and notification then re-raise
        print(str(e))  # Print the exception string to terminal logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send the exception via Telegram with traceback
        raise  # Re-raise the original exception to preserve semantics


def merge_original_and_augmented(
    original_df,
    augmented_df,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Merge original and augmented dataframes by concatenating them.

    :param original_df: Original DataFrame
    :param augmented_df: Augmented DataFrame
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Merged DataFrame
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Merging original ({len(original_df)} rows) and augmented ({len(augmented_df)}"
            f" rows) data{Style.RESET_ALL}",
            config=config,
        )  # Output the verbose message

        merged_df = pd.concat([original_df, augmented_df], ignore_index=True)  # Concatenate dataframes

        verbose_output(
            f"{BackgroundColors.GREEN}Merged dataset has"
            f" {BackgroundColors.CYAN}{len(merged_df)}{BackgroundColors.GREEN} rows{Style.RESET_ALL}",
            config=config,
        )  # Output the result

        return merged_df  # Return merged dataframe
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def validate_augmented_dataframe(
    original_df,
    augmented_df,
    file_path,
    *,
    BackgroundColors: Any,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Validate that the augmented DataFrame is compatible with the original for merging.

    :param original_df: Original cleaned DataFrame to compare against
    :param augmented_df: Augmented DataFrame to validate
    :param file_path: File path string for error message context
    :return: True if augmented data is valid and compatible, False otherwise
    """
    try:
        if augmented_df is None or augmented_df.empty:  # Verify if augmented DataFrame is None or contains no rows
            print(
                f"{BackgroundColors.YELLOW}Warning: Augmented DataFrame is empty for"
                f" {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW}. Skipping.{Style.RESET_ALL}"
            )  # Print warning about empty augmented data
            return False  # Return False for empty augmented data

        original_cols = set(original_df.columns)  # Get the set of column names from the original DataFrame
        augmented_cols = set(augmented_df.columns)  # Get the set of column names from the augmented DataFrame
        missing_cols = original_cols - augmented_cols  # Compute columns present in original but missing in augmented

        if missing_cols:  # If there are columns missing from the augmented DataFrame
            print(
                f"{BackgroundColors.YELLOW}Warning: Augmented data for"
                f" {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW} is missing columns:"
                f" {BackgroundColors.CYAN}{missing_cols}{BackgroundColors.YELLOW}. Skipping.{Style.RESET_ALL}"
            )  # Print warning listing the missing column names
            return False  # Return False due to column mismatch

        original_dtypes = original_df.select_dtypes(
            include=np.number
        ).columns.tolist()  # Get list of numeric columns in original
        augmented_dtypes = augmented_df.select_dtypes(
            include=np.number
        ).columns.tolist()  # Get list of numeric columns in augmented
        numeric_overlap = set(original_dtypes) & set(augmented_dtypes)  # Compute intersection of numeric columns

        if len(numeric_overlap) < 2:  # Verify if there are at least 2 overlapping numeric columns (features + target)
            print(
                f"{BackgroundColors.YELLOW}Warning: Augmented data for"
                f" {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW} has insufficient numeric column overlap"
                f" ({len(numeric_overlap)}). Skipping.{Style.RESET_ALL}"
            )  # Print warning about insufficient numeric overlap
            return False  # Return False due to insufficient numeric columns

        verbose_output(
            f"{BackgroundColors.GREEN}Augmented data validation passed for"
            f" {BackgroundColors.CYAN}{file_path}{BackgroundColors.GREEN}: {len(augmented_df)} rows,"
            f" {len(augmented_cols)} columns{Style.RESET_ALL}"
        )  # Output verbose message confirming validation success

        return True  # Return True indicating augmented data is valid and compatible
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def sample_augmented_by_ratio(
    augmented_df,
    original_df,
    ratio,
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
):
    """
    Sample rows from the augmented DataFrame proportional to the original dataset size.

    :param augmented_df: Full augmented DataFrame to sample from
    :param original_df: Original DataFrame used to determine sample count
    :param ratio: Float ratio (e.g., 0.25 means 25% of original size)
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Sampled DataFrame with at most ratio * len(original_df) rows, or None on failure
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        n_original = (
            int(original_df) if isinstance(original_df, (int, np.integer)) else len(original_df)
        )  # Resolve original row count from dataframe or precomputed count.
        n_requested = max(1, int(round(ratio * n_original)))  # Calculate requested sample size capped at minimum 1 row
        n_available = len(augmented_df)  # Get the total number of rows available in augmented data

        if n_available == 0:  # Verify if augmented DataFrame has zero rows
            print(
                f"{BackgroundColors.YELLOW}Warning: Augmented DataFrame is empty. Cannot sample at ratio"
                f" {ratio}.{Style.RESET_ALL}"
            )  # Print warning about empty augmented source
            return None  # Return None for empty augmented data

        n_sample = min(n_requested, n_available)  # Cap the sample size at the available number of augmented rows

        if n_sample < n_requested:  # Log a warning if capping occurred (fewer augmented rows than requested)
            verbose_output(
                f"{BackgroundColors.YELLOW}Augmented data has only {n_available} rows; requested {n_requested}"
                f" (ratio={ratio}). Using all {n_available}.{Style.RESET_ALL}"
            )  # Warn that fewer rows than requested are available

        sampled_df = augmented_df.sample(
            n=n_sample, random_state=config.get("evaluation", {}).get("random_state", 42), replace=False
        )  # Randomly sample n_sample rows with the active run seed.

        verbose_output(
            f"{BackgroundColors.GREEN}Sampled {BackgroundColors.CYAN}{n_sample}{BackgroundColors.GREEN} augmented rows"
            f" at ratio {BackgroundColors.CYAN}{ratio}{BackgroundColors.GREEN} (original has {n_original}"
            f" rows){Style.RESET_ALL}"
        )  # Output verbose message confirming sampling details

        return sampled_df  # Return the sampled augmented DataFrame
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def report_synthetic_class_allocation(
    original_counts: Dict[int, int],
    available_counts: Dict[int, int],
    quotas: Dict[int, int],
    ratio: float,
    effective_ratio: Fraction,
    class_labels: Optional[Any] = None,
    *,
    BackgroundColors: Any,
) -> None:
    """Print the original, ideal, available, selected, and combined class distributions of a constrained allocation.

    :param original_counts: Original training rows per encoded class.
    :param available_counts: Usable synthetic rows per encoded class.
    :param quotas: Selected synthetic rows per encoded class.
    :param ratio: Requested synthetic-to-original-training ratio.
    :param effective_ratio: Common ratio actually applied to every class.
    :param class_labels: Optional original labels in encoded order.
    :return: None.
    """
    original_total = sum(int(count) for count in original_counts.values())  # Count all original training rows.
    selected_total = sum(int(count) for count in quotas.values())  # Count all selected synthetic rows.
    combined_total = original_total + selected_total  # Count the final augmented training population.
    requested_total = int(
        round(Fraction(float(ratio)) * original_total)
    )  # Count the synthetic rows requested by the configured ratio.
    names = (
        list(np.asarray(class_labels).tolist()) if class_labels is not None else None
    )  # Resolve readable class names when available.
    deviation = 0.0  # Track the largest absolute class-share change.

    print(
        f"{BackgroundColors.YELLOW}[AUGMENTATION] Requested ratio {float(ratio):.4f} cannot be met for every class;"
        f" applying common ratio {float(effective_ratio):.6f} to preserve class proportions | Requested synthetic"
        f" rows={requested_total} | Selected synthetic rows={selected_total}{Style.RESET_ALL}"
    )  # Report the unmet request explicitly.

    for class_index in sorted(original_counts):  # Report every original training class in encoded order.
        original_count = int(original_counts[class_index])  # Resolve original training rows for this class.
        selected_count = int(quotas.get(class_index, 0))  # Resolve selected synthetic rows for this class.
        original_share = (
            original_count / original_total if original_total else 0.0
        )  # Original training class proportion.
        combined_share = (
            (original_count + selected_count) / combined_total if combined_total else 0.0
        )  # Final augmented training class proportion.
        deviation = max(deviation, abs(combined_share - original_share))  # Update the largest class-share deviation.
        label = (
            names[class_index] if names is not None and 0 <= class_index < len(names) else class_index
        )  # Resolve the displayed class identity.
        print(
            f"{BackgroundColors.YELLOW}[AUGMENTATION] Class {label}: original={original_count} ({original_share:.6f}) |"
            f" ideal={float(ratio) * original_count:.2f} | available={int(available_counts.get(class_index, 0))} |"
            f" selected={selected_count} | combined={original_count + selected_count}"
            f" ({combined_share:.6f}){Style.RESET_ALL}"
        )  # Report one class allocation row.

    print(
        f"{BackgroundColors.YELLOW}[AUGMENTATION] Maximum absolute class-share deviation after augmentation:"
        f" {deviation:.6f}{Style.RESET_ALL}"
    )  # Report the resulting distribution deviation.


def select_synthetic_training_samples(
    augmented_df: pd.DataFrame,
    original_train_labels: np.ndarray,
    label_encoder: LabelEncoder,
    ratio: float,
    config: Optional[dict] = None,
    *,
    CONFIG: dict,
    encode_known_synthetic_labels: Callable[..., Any],
    select_synthetic_training_indices: Callable[..., Any],
) -> pd.DataFrame:
    """Select deterministic synthetic training rows independently for every original training class.

    :param augmented_df: Cleaned synthetic samples with the positional target column.
    :param original_train_labels: Encoded labels from the fixed original training partition.
    :param label_encoder: Encoder fitted only on original training labels.
    :param ratio: Requested synthetic-to-original-training ratio per class.
    :param config: Runtime configuration dictionary.
    :return: Selected synthetic rows in deterministic class and sample order.
    """
    if config is None:  # Use the established global configuration fallback.
        config = CONFIG  # Preserve configured deterministic seeds.
    if augmented_df is None or augmented_df.empty:  # Reject absent synthetic training data explicitly.
        raise ValueError("Synthetic training data is empty")  # Prevent silent zero-ratio training.

    target_column = augmented_df.columns[-1]  # Preserve the repository positional target convention.
    synthetic_labels = encode_known_synthetic_labels(
        augmented_df[target_column].to_numpy(copy=False), label_encoder.classes_
    )  # Encode candidates with the original-training class identities.
    selected_positions = select_synthetic_training_indices(
        synthetic_labels, original_train_labels, ratio, config=config, class_labels=label_encoder.classes_
    )  # Reuse the exact class-proportional selection shared by every execution path.

    return augmented_df.iloc[selected_positions].reset_index(
        drop=True
    )  # Return selected synthetic rows in deterministic class and source order.


def select_synthetic_training_indices(
    synthetic_labels: Any,
    original_train_labels: Any,
    ratio: float,
    config: Optional[dict] = None,
    class_labels: Optional[Any] = None,
    *,
    CONFIG: dict,
    allocate_synthetic_class_quotas: Callable[..., Any],
    report_synthetic_class_allocation: Callable[..., Any],
) -> np.ndarray:
    """Select deterministic synthetic row positions according to the configured allocation policy.

    :param synthetic_labels: Encoded synthetic labels aligned with candidate rows, with -1 for unusable classes.
    :param original_train_labels: Encoded labels from the fixed original training partition.
    :param ratio: Requested synthetic-to-original-training ratio per class.
    :param config: Runtime configuration dictionary.
    :param class_labels: Optional original labels in encoded order for allocation reports.
    :return: Ordered synthetic row positions selected without replacement.
    """
    if config is None:  # Use the established global configuration fallback.
        config = CONFIG  # Preserve configured deterministic seeds.
    selection = config.get("stacking", {}).get("augmentation_selection", "legacy")
    if selection not in ("legacy", NESTED_SELECTION):
        raise ValueError(f"Unknown synthetic augmentation selection: {selection!r}")
    allowed_ratios = (0.25, 0.50, 0.75, 1.00) if selection == "legacy" else (0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 1.00)
    if ratio not in allowed_ratios:
        raise ValueError(f"Unsupported training augmentation ratio for {selection}: {ratio}")

    original_labels = np.asarray(original_train_labels, dtype=np.int64).reshape(
        -1
    )  # Normalize fixed training labels without copying feature data.
    if selection == NESTED_SELECTION and not len(original_labels):
        raise ValueError("Training augmentation requires at least one real training observation")
    candidate_labels = np.asarray(synthetic_labels, dtype=np.int64).reshape(
        -1
    )  # Normalize synthetic labels without copying feature data.
    seed = int(config.get("evaluation", {}).get("random_state", 42))  # Resolve active reproducible experiment seed.
    classes = [
        int(class_index) for class_index in np.unique(original_labels)
    ]  # Use every original training class as the reference distribution.
    original_counts = {
        class_index: int(np.count_nonzero(original_labels == class_index)) for class_index in classes
    }  # Count fixed original training rows per class.
    candidate_positions = {}
    if selection == NESTED_SELECTION:
        available_counts = candidate_class_counts(candidate_labels, classes)
    else:
        candidate_positions = {class_index: np.flatnonzero(candidate_labels == class_index) for class_index in classes}
        available_counts = {class_index: len(positions) for class_index, positions in candidate_positions.items()}
    allocation = config.get("stacking", {}).get("augmentation_allocation", {})
    if not isinstance(allocation, dict):
        raise ValueError("stacking.augmentation_allocation must be a mapping")
    if allocation and allocation != {"policy": "proportional"}:
        requested, quotas = allocate_policy_quotas(original_counts, available_counts, ratio, allocation, class_labels)
        print(
            f"[AUGMENTATION] Policy={allocation.get('policy', 'proportional')} | "
            f"Budget={round(Fraction(str(ratio)) * len(original_labels))} | "
            f"Requested={sum(requested.values())} | Selected={sum(quotas.values())}"
        )
        for index in classes:
            label = class_labels[index] if class_labels is not None else index
            print(
                f"[AUGMENTATION] Class {label}: original={original_counts[index]} | "
                f"requested={requested[index]} | available={available_counts[index]} | selected={quotas[index]}"
            )
        if not sum(quotas.values()):
            raise ValueError(f"No synthetic rows meet the configured allocation at ratio {ratio}")
    else:
        if selection == NESTED_SELECTION:
            quotas, effective_ratio = proportional_quotas(original_counts, available_counts, ratio)
        else:
            quotas, effective_ratio = allocate_synthetic_class_quotas(original_counts, available_counts, ratio)
        requested_ratio = Fraction(str(ratio)) if selection == NESTED_SELECTION else Fraction(float(ratio))
        if effective_ratio < requested_ratio:
            report_synthetic_class_allocation(
                original_counts, available_counts, quotas, ratio, effective_ratio, class_labels
            )
        if effective_ratio == 0:
            raise ValueError(
                f"No synthetic rows can be selected at ratio {ratio} without distorting the original class"
                f" distribution: available={available_counts}"
            )

    def record(positions):
        from utils import provenance

        provenance.record_augmentation(positions, ratio, seed, quotas=quotas, selection=selection)
        return positions

    if selection == NESTED_SELECTION:
        if not sum(quotas.values()):
            raise ValueError(f"No synthetic rows fit the rounded allocation at ratio {ratio}")
        return record(select_nested_positions(candidate_labels, quotas, seed))

    selected_positions = []  # Retain only bounded per-class index vectors.
    for class_index in classes:  # Select every original training class independently.
        generator = np.random.default_rng(
            seed + class_index + int(round(float(ratio) * 1000))
        )  # Derive deterministic independent class generator.
        selected_positions.append(
            np.sort(generator.choice(candidate_positions[class_index], size=quotas[class_index], replace=False))
        )  # Select and order class rows without replacement.

    return record(
        np.concatenate(selected_positions).astype(np.int64, copy=False)
    )  # Return deterministic class-grouped source positions.


def sample_combined_files_by_ratio(
    files_list,
    original_sample_count,
    ratio,
    config=None,
    return_provenance=False,
    full_population=False,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    process_single_file: Callable[..., Any],
    verbose_output: Callable[..., Any],
):
    """
    Sample combined-file augmentation sources without retaining every source DataFrame together.

    :param files_list: Ordered augmented dataset file paths.
    :param original_sample_count: Original dataset row count used to size the ratio.
    :param ratio: Requested augmentation ratio.
    :param config: Runtime configuration dictionary.
    :param full_population: Whether to return every cleaned row instead of a ratio-sized uniform sample.
    :return: Deterministic uniformly sampled combined DataFrame.
    """
    if config is None:  # Use the global configuration only when no explicit configuration was supplied
        config = CONFIG  # Preserve established configuration fallback
    source_metadata = []  # Retain only row counts and schemas during the bounded first pass
    common_features = None  # Build the same numeric feature intersection without retaining source frames
    total_files = len(files_list)  # Resolve progress metadata once for both bounded passes
    for index, file_path in enumerate(files_list, start=1):  # Inspect one preprocessed source at a time
        source_config = dict(config, _synthetic_input=True)  # Isolate per-file progress metadata
        source_config["execution"] = dict(
            source_config.get("execution", {}), progress_index=index, progress_total=total_files
        )  # Preserve established source progress reporting
        processed = process_single_file(
            file_path, config=source_config
        )  # Apply the unchanged complete-file preprocessing semantics
        if processed is None:  # Skip sources rejected by the established combined-file loader
            continue  # Continue with the next compatible source
        source_df, target_column, feature_columns = (
            processed  # Resolve only the current source frame and compact metadata
        )
        common_features = (
            set(feature_columns) if common_features is None else common_features.intersection(feature_columns)
        )  # Match established common-feature intersection semantics
        source_metadata.append((file_path, len(source_df), target_column))  # Retain no source rows after this pass
        del source_df  # Release the current complete source before loading another
        gc.collect()  # Return current-source objects before the next file load
    if not source_metadata or not common_features:  # Reject an empty or schema-incompatible augmented source set
        return None  # Preserve the existing failed-load signal
    total_rows = sum(
        row_count for _, row_count, _ in source_metadata
    )  # Compute the exact preprocessed global population
    requested_rows = max(
        1, int(round(float(ratio) * int(original_sample_count)))
    )  # Preserve established ratio cardinality
    sample_rows = (
        total_rows if full_population else min(requested_rows, total_rows)
    )  # Retain every row for class-proportional selection or cap sampling at the available population.
    random_state = np.random.RandomState(
        config.get("evaluation", {}).get("random_state", 42)
    )  # Use the active run seed for deterministic uniform sampling.
    remaining_rows = total_rows  # Track the unvisited global population for exact hypergeometric allocation
    remaining_sample = sample_rows  # Track rows still required from later sources
    sampled_parts = []  # Retain only requested rows rather than every complete source
    provenance_parts = []  # Retain source identity and pre-concatenation row order for sequence inference.
    common_feature_list = sorted(common_features)  # Preserve established combined-file feature ordering
    for index, (file_path, row_count, target_column) in enumerate(
        source_metadata, start=1
    ):  # Reload and sample one compatible source at a time
        source_sample_count = (
            remaining_sample
            if index == len(source_metadata)
            else int(random_state.hypergeometric(row_count, remaining_rows - row_count, remaining_sample))
        )  # Allocate an exact uniform global sample without global row storage
        remaining_rows -= row_count  # Remove the current source population from later allocation
        remaining_sample -= source_sample_count  # Remove the current source contribution from later allocation
        if source_sample_count == 0:  # Avoid reloading a source that contributes no selected rows
            continue  # Proceed directly to the next allocated source
        source_config = dict(config, _synthetic_input=True)  # Isolate second-pass progress metadata
        source_config["execution"] = dict(
            source_config.get("execution", {}), progress_index=index, progress_total=total_files
        )  # Preserve established source progress reporting
        processed = process_single_file(
            file_path, config=source_config
        )  # Rebuild only the current source under bounded ownership
        if processed is None:  # Refuse silent sample corruption when a first-pass source disappears
            raise RuntimeError(
                f"Augmented source became unavailable during sampling: {file_path}"
            )  # Surface the unstable source explicitly
        source_df, current_target_column, _ = processed  # Resolve the current source and its authoritative target
        if (
            len(source_df) != row_count or current_target_column != target_column
        ):  # Require stable row count and target identity across both passes
            raise RuntimeError(
                f"Augmented source changed during sampling: {file_path}"
            )  # Prevent a non-reproducible mixed snapshot
        sampled_source = (
            source_df.sample(n=source_sample_count, random_state=random_state, replace=False)
            if source_sample_count < row_count
            else source_df
        )  # Select only this source's allocated uniform rows
        sampled_part = sampled_source[common_feature_list].copy()  # Retain only the established common numeric schema
        sampled_part["attack_type"] = sampled_source[current_target_column].to_numpy(
            copy=False
        )  # Preserve original label values in the established final target position
        sampled_parts.append(sampled_part)  # Retain only bounded sampled rows for final assembly
        if return_provenance:  # Keep source-local row chronology outside predictive features.
            provenance_parts.append(
                (
                    np.full(len(sampled_part), index - 1, dtype=np.int64),
                    sampled_source.index.to_numpy(dtype=np.int64, copy=True),
                )
            )  # Preserve sampled order and original cleaned-row indices.
        del source_df, sampled_source, sampled_part  # Release current complete-source references before the next load
        gc.collect()  # Reclaim current-source memory while sampled parts remain
    if not sampled_parts:  # Reject an unusable ratio sample
        return None  # Preserve the existing empty-source signal
    sampled_df = pd.concat(
        sampled_parts, ignore_index=True
    )  # Combine only the requested rows instead of the complete augmented population
    del sampled_parts  # Release sampled part containers after final assembly
    gc.collect()  # Reclaim intermediate sampled blocks before model artifact loading
    verbose_output(
        f"{BackgroundColors.GREEN}Sampled {BackgroundColors.CYAN}{len(sampled_df)}{BackgroundColors.GREEN} augmented"
        f" rows at ratio {BackgroundColors.CYAN}{ratio}{BackgroundColors.GREEN} from"
        f" {BackgroundColors.CYAN}{len(source_metadata)}{BackgroundColors.GREEN} sequential sources{Style.RESET_ALL}",
        config=config,
    )  # Report bounded global sampling completion
    if return_provenance:  # Return aligned provenance without changing the legacy sampler response.
        return (
            sampled_df,
            np.concatenate([part[0] for part in provenance_parts]),
            np.concatenate([part[1] for part in provenance_parts]),
        )  # Keep file identity and sampled row order aligned.
    return sampled_df  # Return the deterministic combined ratio sample


def load_feature_process_ratio_frame_data(
    process_payload: dict,
    ratio: float,
    *,
    encode_known_synthetic_labels: Callable[..., Any],
    load_augmented_dataset: Callable[..., Any],
    preprocess_dataframe: Callable[..., Any],
    sample_combined_files_by_ratio: Callable[..., Any],
) -> dict:
    """
    Load the complete cleaned synthetic candidate population for one augmentation ratio into a worker-local frame.

    :param process_payload: Small feature-set worker payload.
    :param ratio: Augmentation ratio required by the next combination.
    :return: Raw feature, raw label, and encoded label views plus owning DataFrame.
    """
    from utils.synthetic_dashboard import single_source_snapshot, stable_source_observation
    from utils.stacking.artifact_inputs import describe_synthetic_source

    paths = process_payload["augmentation_file_paths"]
    source_before = single_source_snapshot(paths)
    synthetic_sources = [describe_synthetic_source(path, transient=True) for path in paths]
    if process_payload.get("validated_sources", synthetic_sources) != synthetic_sources:
        raise RuntimeError("Synthetic population changed after coordinator validation")
    if (
        process_payload["execution_mode"] == "combined_files"
    ):  # Preserve combined-files augmented source assembly semantics
        sampled_df, source_codes, row_orders = sample_combined_files_by_ratio(
            process_payload["augmentation_file_paths"],
            process_payload["original_sample_count"],
            ratio,
            config=process_payload["config"],
            return_provenance=True,
            full_population=True,
        )  # Load every cleaned synthetic row with source-local chronology for class-proportional selection.
    else:  # Preserve separate-file augmented source loading semantics
        augmented_raw = load_augmented_dataset(
            process_payload["augmentation_file_paths"][0], config=process_payload["config"]
        )  # Load the one located augmented file
        augmented_df = (
            preprocess_dataframe(augmented_raw, remove_zero_variance=True, config=process_payload["config"])
            if augmented_raw is not None
            else None
        )  # Apply unchanged cleaning semantics
        if augmented_df is None:  # Reject a failed single-file augmentation load for the active required ratio
            raise RuntimeError(
                f"Failed to load augmented data for ratio {ratio}"
            )  # Surface ratio-specific loading failure
        # Retain every cleaned synthetic row for class-proportional selection after the original split.
        sampled_df = augmented_df
        source_codes = np.zeros(len(sampled_df), dtype=np.int64)  # Encode the single augmented file as source zero.
        row_orders = sampled_df.index.to_numpy(
            dtype=np.int64, copy=True
        )  # Preserve original cleaned-row chronology before any index reset.
    if sampled_df is None or sampled_df.empty:  # Reject an unusable deterministic ratio sample
        raise RuntimeError(
            f"Training augmentation ratio {ratio} produced no synthetic candidate rows"
        )  # Surface ratio-specific synthetic sample failure.
    augmented_features = sampled_df.iloc[:, :-1].select_dtypes(
        include=np.number
    )  # Preserve the established positional target and numeric feature selection
    missing_features = [
        feature for feature in process_payload["input_feature_names"] if feature not in augmented_features.columns
    ]  # Identify incompatible augmented schemas
    if missing_features:  # Reject augmented data missing any original model input feature
        raise ValueError(
            f"Synthetic training data is missing original feature columns: {missing_features}"
        )  # Preserve the established schema failure.
    X_raw = augmented_features[process_payload["input_feature_names"]].to_numpy(
        copy=False
    )  # Preserve exact original feature order without an unnecessary copy
    y_raw = sampled_df.iloc[:, -1].to_numpy(
        copy=False
    )  # Preserve exact sampled target values without an unnecessary copy
    frame_data = {
        "ratio": ratio,
        "sampled_df": sampled_df,
        "augmented_features": augmented_features,
        "X_raw": X_raw,
        "y_raw": y_raw,
        "source_codes": source_codes,
        "row_orders": row_orders,
    }  # Retain aligned features, labels, and source-local row provenance
    if (
        process_payload.get("label_classes") is not None
    ):  # Encode only when the original-training class identity is available.
        frame_data["y_encoded"] = encode_known_synthetic_labels(
            y_raw, process_payload["label_classes"]
        )  # Encode candidates with original-training classes and mark unusable labels.
    frame_data["dashboard_source_observation"] = stable_source_observation(
        source_before, process_payload["augmentation_file_paths"]
    )
    if synthetic_sources != [describe_synthetic_source(path, transient=True) for path in paths]:
        raise RuntimeError("Synthetic population changed during candidate materialization")
    for snapshot in synthetic_sources:
        snapshot.pop("_sidecars")  # Keep transient race checks out of historical model identities.
    frame_data["synthetic_source_snapshot"] = synthetic_sources
    return frame_data  # Return the complete aligned synthetic candidate frame
