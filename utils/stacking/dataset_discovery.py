"""Dataset discovery for Stacking."""

from __future__ import annotations

from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion as _exit_if_coordinator_memory_exhaustion
from collections.abc import Callable
from colorama import Style
from pathlib import Path
from typing import Any
from typing import List
from typing import Optional
from utils import file_discovery
from utils import label_detection
import os
import re


def get_files_to_process(
    directory_path,
    file_extension='.csv',
    config=None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
    verbose_output: Callable[..., Any],
    verify_filepath_exists: Callable[..., Any],
):
    """
    Collect all files with a given extension inside a directory (non-recursive).

    Performs validation, respects IGNORE_FILES, and optionally filters by
    MATCH_FILENAMES_TO_PROCESS when defined.

    :param directory_path: Path to the directory to scan
    :param file_extension: File extension to include (default: ".csv")
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Sorted list of matching file paths
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Getting all {BackgroundColors.CYAN}{file_extension}{BackgroundColors.GREEN} files"
            f" in: {BackgroundColors.CYAN}{directory_path}{Style.RESET_ALL}",
            config=config,
        )  # Verbose: starting file collection
        verify_filepath_exists(directory_path)  # Validate directory path exists

        if not os.path.isdir(directory_path):  # Verify if path is a valid directory
            verbose_output(
                f"{BackgroundColors.RED}Not a directory: {BackgroundColors.CYAN}{directory_path}{Style.RESET_ALL}",
                config=config,
            )  # Verbose: invalid directory
            return []  # Return empty list for invalid paths

        match_filenames = config.get("stacking", {}).get(
            "match_filenames_to_process", [""]
        )  # Get match filenames from config
        ignore_files = config.get("stacking", {}).get("ignore_files", [])  # Get ignore files from config

        match_names = (
            set(match_filenames) if match_filenames not in ([], [""], [" "]) else None
        )  # Load match list or None
        if match_names:
            verbose_output(
                f"{BackgroundColors.GREEN}Filtering to filenames:"
                f" {BackgroundColors.CYAN}{match_names}{Style.RESET_ALL}",
                config=config,
            )  # Verbose: applying filename filter

        return file_discovery.discover_files(
            directory_path,
            file_extension,
            match_names,
            lambda filename, item_path: any((ignore == filename or ignore == item_path for ignore in ignore_files)),
            lambda filename: verbose_output(
                f'{BackgroundColors.YELLOW}Ignoring {BackgroundColors.CYAN}{filename}{BackgroundColors.YELLOW} (listed'
                f' in IGNORE_FILES){Style.RESET_ALL}',
                config=config,
            ),
            lambda filename: verbose_output(
                f'{BackgroundColors.YELLOW}Skipping {BackgroundColors.CYAN}{filename}{BackgroundColors.YELLOW} (not in'
                f' MATCH_FILENAMES_TO_PROCESS){Style.RESET_ALL}',
                config=config,
            ),
            filesystem=os,
        )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def order_files_by_size_descending(
    files_list: List[str],
    config: Optional[dict] = None,
    *,
    BackgroundColors: Any,
    CONFIG: dict,
    send_exception_via_telegram: Any,
) -> List[str]:
    """
    Order dataset files by filesystem size descending.

    :param files_list: List of dataset file paths.
    :param config: Configuration dictionary used for verbose output.
    :return: List of dataset file paths ordered by size descending.
    """
    try:  # Protect size ordering so project logging and Telegram alerts remain consistent
        if config is None:  # Use global configuration when no explicit configuration is supplied
            config = CONFIG  # Assign global configuration reference

        resolved_paths = {}  # Store resolved paths for deterministic equal-size ordering
        file_sizes = {}  # Store one filesystem size lookup per path
        for file_path in files_list:  # Iterate filtered file paths in caller-provided order
            resolved_path = os.path.abspath(file_path)  # Resolve the full path before querying filesystem size
            resolved_paths[file_path] = resolved_path  # Store the resolved path for later tie ordering
            try:  # Read the actual filesystem size for this file
                file_sizes[file_path] = os.path.getsize(resolved_path)  # Store byte size from the resolved path
            except Exception as e:  # Handle size-read errors with path-specific logging
                print(
                    f"{BackgroundColors.RED}[ERROR] Failed to read file size for"
                    f" {BackgroundColors.CYAN}{resolved_path}{BackgroundColors.RED}: {e}{Style.RESET_ALL}"
                )  # Log size-read failure before aborting
                raise  # Preserve failure instead of silently dropping files or guessing order

        ordered_files = sorted(
            files_list, key=lambda file_path: (-file_sizes[file_path], resolved_paths[file_path])
        )  # Sort by size descending and resolved path ascending for ties
        return ordered_files  # Return ordered paths using the caller-provided path strings
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def detect_label_column(columns, *, send_exception_via_telegram: Any):
    """
    Try to guess the label column based on common naming conventions.

    :param columns: List of column names.
    :return: The name of the label column if found, else None.
    """
    try:  # Wrap full function logic to ensure production-safe monitoring
        candidates = [
            "label",
            "class",
            "target",
            "y",
            "category",
        ]  # Common label column names to verify for exact matches

        return label_detection.detect_label(columns, candidates)
    except Exception as e:  # Catch any exception for safe logging
        print(str(e))  # Output error for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Notify via Telegram
        raise  # Preserve original failure behavior


def resolve_canonical_dataset_identity(dataset_path: str, is_directory: bool) -> str:
    """
    Resolve canonical dataset identity path.

    :param dataset_path: Dataset path to normalize.
    :param is_directory: Whether dataset_path identifies a directory.
    :return: Canonical dataset identity path.
    """
    path_text = str(dataset_path).strip()  # Normalize incoming path text.
    if not path_text:  # Reject empty dataset identity inputs.
        raise ValueError("Dataset identity path cannot be empty")  # Raise explicit identity failure.
    normalized_path = os.path.normpath(os.path.expanduser(path_text))  # Normalize local path structure.
    absolute_path = os.path.abspath(normalized_path)  # Resolve absolute path for relative conversion.
    try:  # Convert to project-relative identity when possible.
        identity_path = os.path.relpath(absolute_path)  # Preserve existing relative result convention.
    except ValueError:  # Fall back for paths on different Windows drives.
        identity_path = normalized_path  # Preserve normalized input when relative conversion fails.
    identity_path = identity_path.replace("\\", "/")  # Normalize separators to project CSV convention.
    while identity_path.startswith("./"):  # Remove duplicate leading current-directory markers.
        identity_path = identity_path[2:]  # Trim one leading current-directory marker.
    identity_path = re.sub(r"/+", "/", identity_path).rstrip(
        "/"
    )  # Collapse duplicate separators and trim trailing separators.
    if is_directory:  # Preserve directory identity with one trailing separator.
        identity_path = f"{identity_path}/"  # Append canonical directory separator.
    return identity_path  # Return canonical dataset identity.


def build_filename_safe_dataset_identity(dataset_identity: str) -> str:
    """
    Build filename-safe text from a dataset identity.

    :param dataset_identity: Canonical dataset identity path.
    :return: Filename-safe dataset identity text.
    """
    identity_text = str(dataset_identity).strip().replace("\\", "/")  # Normalize identity text and separators.
    while identity_text.startswith("./"):  # Remove duplicate leading current-directory markers.
        identity_text = identity_text[2:]  # Trim one leading current-directory marker.
    identity_text = re.sub(r"/+", "/", identity_text).strip("/")  # Collapse duplicate separators and trim edges.
    filename_identity = re.sub(
        r"[^A-Za-z0-9_]+", "_", identity_text
    )  # Convert path and delimiter characters to underscores.
    filename_identity = re.sub(r"_+", "_", filename_identity).strip(
        "_"
    )  # Collapse duplicate underscores after sanitization.
    if not filename_identity:  # Reject empty filename identity outputs.
        raise ValueError("Dataset filename identity cannot be empty")  # Raise explicit filename identity failure.
    return filename_identity  # Return filename-safe identity.


def get_stacking_output_dir(
    dataset_file_path: str, config: dict, *, resolve_dataset_root_path: Callable[..., Any]
) -> str:
    """
    Get the output directory for stacking results based on the dataset file or directory path and configuration.

    :param dataset_file_path: The path to the dataset file or directory being processed
    :param config: The configuration dictionary containing the stacking results directory setting
    :return: The resolved path to the stacking results directory for the given dataset
    """
    if not isinstance(dataset_file_path, (str, Path)):
        raise ValueError("dataset_file_path must be a path string or Path")
    if not isinstance(config, dict):
        raise ValueError("config must be a dict")

    dataset_root = resolve_dataset_root_path(
        str(dataset_file_path)
    )  # Resolve dataset root from file or directory input.

    stacking_cfg = config.get("stacking", {})
    results_dir = stacking_cfg.get("results_dir")
    if not isinstance(results_dir, str) or results_dir.strip() == "":
        raise ValueError("Missing or invalid config['stacking']['results_dir']")
    if os.path.isabs(results_dir):
        raise ValueError("config['stacking']['results_dir'] must be relative (not absolute)")

    stacking_dir = dataset_root / results_dir
    stacking_dir.mkdir(parents=True, exist_ok=True)

    try:
        common = os.path.commonpath([str(dataset_root.resolve()), str(stacking_dir.resolve())])
    except Exception:
        _exit_if_coordinator_memory_exhaustion()
        raise RuntimeError("Invalid paths provided for stacking directory validation")
    if common != str(dataset_root.resolve()):
        raise RuntimeError("Resolved stacking directory is not inside the dataset root")

    return str(stacking_dir.resolve())


def validate_output_path(base_dir: str, target_path: str) -> None:
    """
    Validate that the target_path is safely within the base_dir to prevent directory traversal issues.

    :param base_dir: The base directory that should contain the target path
    :param target_path: The target path to validate
    :return: None
    """
    if base_dir is None:
        raise RuntimeError("base_dir is None")

    base_dir = os.path.abspath(base_dir)
    target_path = os.path.abspath(target_path)

    try:
        common = os.path.commonpath([base_dir, target_path])
    except Exception:
        _exit_if_coordinator_memory_exhaustion()
        raise RuntimeError("Invalid paths provided for validation")

    if common != base_dir:
        raise RuntimeError("Unsafe path detected outside stacking output directory")


def validate_and_resolve_dataset_path(
    dataset_path: str,
    config: dict,
    *,
    BackgroundColors: Any,
    get_dataset_name: Callable[..., Any],
    send_exception_via_telegram: Any,
    verify_filepath_exists: Callable[..., Any],
) -> dict:
    """
    Validate the CLI dataset path and return an overridden datasets dictionary.

    :param dataset_path: Path to a dataset directory or single CSV file from CLI
    :param config: Configuration dictionary for fallback dataset name resolution
    :return: Dictionary mapping dataset name to list of paths
    """
    try:
        resolved = os.path.abspath(dataset_path)  # Resolve to absolute path

        if not verify_filepath_exists(resolved):  # Verify path existence before proceeding
            raise FileNotFoundError(
                f"Dataset path does not exist: {resolved}"
            )  # Raise descriptive error for missing path

        dataset_name = get_dataset_name(resolved)  # Extract dataset name from resolved path

        if os.path.isfile(resolved):  # Verify if the path points to a single file
            if not resolved.lower().endswith(".csv"):  # Verify file has CSV extension
                raise ValueError(f"Dataset file must be a CSV: {resolved}")  # Raise error for non-CSV files
            print(
                f"{BackgroundColors.GREEN}[INFO] CLI --dataset-path resolved to single file:"
                f" {BackgroundColors.CYAN}{resolved}{Style.RESET_ALL}"
            )  # Log resolved file path
            config["execution"]["csv_file"] = resolved  # Set CSV file override for single-file processing
            return {dataset_name: [os.path.dirname(resolved)]}  # Return parent directory containing the file

        elif os.path.isdir(resolved):  # Verify if the path points to a directory
            print(
                f"{BackgroundColors.GREEN}[INFO] CLI --dataset-path resolved to directory:"
                f" {BackgroundColors.CYAN}{resolved}{Style.RESET_ALL}"
            )  # Log resolved directory path
            return {dataset_name: [resolved]}  # Return directory path as dataset entry

        else:  # Path exists but is neither file nor directory
            raise ValueError(
                f"Dataset path is neither a file nor directory: {resolved}"
            )  # Raise error for unsupported path type
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics
