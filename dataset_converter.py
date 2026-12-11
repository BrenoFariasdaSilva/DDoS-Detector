"""
================================================================================
Multi-Format Dataset Converter (dataset_converter.py)
================================================================================
Author      : Breno Farias da Silva
Created     : 2025-05-31

Short Description:
    Command-line utility for discovering, cleaning, and converting datasets in multiple formats (ARFF, CSV, Parquet,
    TXT, PCAP, stats).
    Recursively scans input directories, applies lightweight structural cleaning to text-based formats, loads them into
    pandas DataFrames,
    and writes converted outputs (ARFF, CSV, Parquet, TXT) to a mirrored output directory structure. Handles binary PCAP
    and statistics files.

Defaults & Behavior:
    - Default input directory: ./Datasets
    - Default output directory: ./Converted
    - Supported input formats: .arff, .csv, .parquet, .txt, .pcap, .stats
    - Supported output formats: .arff, .csv, .parquet, .txt
    - Cleaning: minimal whitespace/domain-list normalization for ARFF/CSV/TXT
    - Parquet files are rewritten via `fastparquet` for consistency
    - PCAP files are loaded with Scapy and converted to DataFrames
    - PCAP stats files parsed as key-value or line-based tables
    - Conversion preserves directory hierarchy relative to input
    - Disk-space verifies are performed before writing outputs
    - Optional Telegram notifications for progress and errors
    - Optional completion sound (platform-dependent)

Usage:
    - Run interactively:
        python3 dataset_converter.py
    - Or pass CLI args: `-i/--input`, `-o/--output`, `-f/--formats`, `-v/--verbose`, `--input-file-formats`,
    `--output-file-formats`, `--low-memory`, `--no-low-memory`

Dependencies (non-exhaustive):
    - Python 3.8+
    - pandas, fastparquet, scipy, liac-arff (arff), colorama, tqdm, scapy, pyyaml

Notes and Caveats:
    - The converter performs pragmatic cleaning only; do not rely on it to fully sanitize malformed CSVs.
    - The script uses both `scipy` and `liac-arff` as fallbacks for ARFF.
    - Disk-space verifies are performed before writing outputs.
    - The module expects UTF-8 encoded text files.
    - Telegram integration and sound notification are optional and platform-dependent.

TODOs (short):
    - Add unit tests and more robust CSV parsing
    - Add optional parallel conversion mode for large workloads
    - Provide more granular CLI control for cleaning rules
"""

if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle

        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass

if __name__ == "__main__":
    from utils.oom_supervisor import maybe_supervise

    maybe_supervise(__file__, "dataset_converter")


from utils import notification_context
from utils import dataset_readers
from utils import runtime_logging
from utils import configuration
import arff  # Liac-arff, used to save ARFF files
import argparse  # For parsing command-line arguments
import atexit  # For playing a sound when the program finishes
import datetime  # For timestamping
import hashlib
import io  # For in-memory file operations
import json
import numpy as np  # For NaN representation and numeric coercion
import os  # For running commands in the terminal
import pandas as pd  # For handling CSV and TXT file formats
import platform  # For getting the operating system name
import shutil  # For analyzing disk usage
import sys  # For system-specific parameters and functions
import telegram_bot as telegram_module  # For setting Telegram prefix and device info
import traceback  # For printing tracebacks on exceptions
import yaml  # For loading configuration from YAML file
from colorama import Style  # For coloring the terminal output
from fastparquet import ParquetFile  # For handling Parquet file format
from Logger import Logger, SAO_PAULO_TIMEZONE_NAME  # For logging output to both terminal and file
from pathlib import Path  # For handling file paths
from utils.conversion_integrity import inspect_source
from utils.conversion_metadata import observed_conversion  # Record conversion metadata without changing output data.
from utils.atomic_file import atomic_write
from utils.oom_artifact import (
    completed_matches,
    file_sha256,
    output_lock,
    record_validated_recovery,
    scientific_source_sha256,
)
from utils.oom_policy import add_oom_recovery_arguments
from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV
from utils.oom_supervisor import SUPERVISED_ENV, exit_if_memory_exhaustion
from scapy.all import PcapReader  # For memory-efficient PCAP reading using Scapy
from scipy.io import arff as scipy_arff  # Used to read ARFF files
from telegram_bot import (
    TelegramBot,
    send_exception_via_telegram,
    send_telegram_message,
    setup_global_exception_hook,
)  # For Telegram utilities and global exception hook
from utils.runtime_progress import DurableTqdm as tqdm  # For showing a progress bar
from typing import Any, Optional, cast  # For optional typing hints
from utils import runtime_timing
from utils import dataset_paths
from utils.process_name import set_runtime_process_name  # Apply optional htop-visible process identities.


# Macros:
class BackgroundColors:  # Colors for the terminal
    CYAN = "\033[96m"  # Cyan
    GREEN = "\033[92m"  # Green
    YELLOW = "\033[93m"  # Yellow
    RED = "\033[91m"  # Red
    BOLD = "\033[1m"  # Bold
    UNDERLINE = "\033[4m"  # Underline
    CLEAR_TERMINAL = "\033[H\033[J"  # Clear the terminal


# Execution Constants:
VERBOSE: bool = False  # Safe default while the configuration loader runs.
DEFAULTS = None  # Will hold the default configuration loaded from YAML or hardcoded defaults

# Telegram Bot Setup:
TELEGRAM_BOT = None  # Global Telegram bot instance (initialized in setup_telegram_bot)
TELEGRAM_CONFIG: dict | None = None  # Runtime notification policy is outside scientific conversion identities.

# Logger Setup:
logger = Logger(
    f"./Logs/{Path(__file__).stem}.log",
    clean=os.environ.get(AUTO_RESTART_ATTEMPT_ENV, "0") == "0",
    timestamp_timezone=SAO_PAULO_TIMEZONE_NAME,
)  # Create a Logger instance
runtime_logging.redirect_streams(logger, sys)

# Sound Constants:
SOUND_COMMANDS = {"Darwin": "afplay", "Linux": "aplay", "Windows": "start"}  # Sound play command
SOUND_FILE = "./.assets/Sounds/NotificationSound.wav"  # Notification sound path

# RUN_FUNCTIONS:
RUN_FUNCTIONS = {
    "Play Sound": True,  # Set to True to play a sound when the program finishes
}


# Functions Definitions:


setup_global_exception_hook()  # Set global exception hook to shared Telegram handler


def get_default_config() -> dict:  # Return default configuration for dataset_converter
    """
    Default dataset_converter configuration.

    :return: Dictionary with default configuration values.
    """

    return {
        "dataset_converter": {
            "verbose": False,  # Whether to enable verbose messages
            "low_memory": True,  # Whether to enable low memory mode for large datasets
            "input_file_formats": [
                "arff",
                "csv",
                "parquet",
                "pcap",
                "stats",
                "txt",
            ],  # Input formats to discover during dataset scanning
            "output_file_formats": ["arff", "csv", "parquet", "txt"],  # Output formats to generate during conversion
            "input_directory": "./Datasets/",  # Default input directory
            "output_directory": "./Converted",  # Default output directory
            "ignore_dirs": [
                "Classifiers",
                "Classifiers_Hyperparameters",
                "Converted",
                "Data_Separability",
                "Dataset_Description",
                "Feature_Analysis",
                "Results",
            ],  # Directories to ignore during discovery
            "ignore_files": ["results", "summary"],  # Filename substrings to ignore
        }
    }


def load_config_file(path: str = "config.yaml") -> dict:  # Load YAML config if exists
    """
    Load configuration from YAML file if present.

    :param path: Path to YAML file.
    :return: Loaded configuration dictionary or empty dict.
    """

    try:  # Wrap file loading to report errors and fallback gracefully
        if verify_filepath_exists(path):  # Verify path existence
            data = configuration.read_yaml(path, yaml.safe_load)
            return data
    except Exception as e:  # On error, log and notify via Telegram then return empty dict
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        return {}  # Return empty dict on error

    return {}  # Default empty dict when file not found


def initialize_defaults(config_path: str = "config.yaml") -> None:
    """
    Initialize DEFAULTS by loading defaults and merging with config.yaml.

    :return: None
    """

    try:  # Wrap initialization logic to ensure production-safe monitoring
        global DEFAULTS, TELEGRAM_CONFIG  # Keep notification policy separate from scientific defaults.

        defaults = get_default_config()  # Load hard-coded default configuration
        cfg = load_config_file(config_path)  # Load the selected configuration from disk.

        if cfg and isinstance(cfg, dict) and "dataset_converter" in cfg:  # Verify presence of dataset_converter section
            try:  # Attempt to merge nested dataset_converter values
                defaults_dataset = defaults.get("dataset_converter", {})  # Extract defaults subsection
                file_dataset = cfg.get("dataset_converter", {})  # Extract file subsection
                defaults_dataset.update(file_dataset)  # Merge file subsection into defaults subsection
                defaults["dataset_converter"] = defaults_dataset  # Assign merged subsection back into defaults
            except Exception:  # If nested merge fails, fall back to shallow overlay
                defaults.update(cfg)  # Overlay top-level keys with file config
        TELEGRAM_CONFIG = cfg.get("telegram") if isinstance(cfg, dict) else None
        DEFAULTS = defaults  # Set the module-global DEFAULTS to the merged configuration
        try:
            global VERBOSE  # Declare that we will assign to the module-global VERBOSE
            VERBOSE = bool(
                DEFAULTS.get("dataset_converter", {}).get("verbose", False)
            )  # Set VERBOSE based on DEFAULTS, defaulting to False if not specified
        except Exception:  # Catch any issues with accessing DEFAULTS and ensure VERBOSE is set to a boolean
            VERBOSE = False  # Default to False if there was an issue accessing the verbose setting in DEFAULTS
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def verbose_output(true_string="", false_string=""):
    """
    Outputs a message if the VERBOSE constant is set to True.

    :param true_string: The string to be outputted if the VERBOSE constant is set to True.
    :param false_string: The string to be outputted if the VERBOSE constant is set to False.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        runtime_logging.emit_verbose(VERBOSE, true_string, false_string, print)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def verify_dot_env_file():
    """
    Verifies if the .env file exists in the current directory.

    :return: True if the .env file exists, False otherwise
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return dataset_paths.verify_env_file(__file__, Path, print, BackgroundColors, Style)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def setup_telegram_bot(config=None):
    """
    Sets up the Telegram bot for progress messages.

    :param config: Effective shared notification configuration, or the active script configuration.
    :return: None
    """

    global TELEGRAM_BOT
    previous_bot = TELEGRAM_BOT
    TELEGRAM_BOT = None
    if getattr(telegram_module, "TELEGRAM_BOT", None) is previous_bot:
        telegram_module.TELEGRAM_BOT = None
    if config is None:
        config = DEFAULTS or {}
        if TELEGRAM_CONFIG is not None:
            config = {**config, "telegram": TELEGRAM_CONFIG}
    if not config.get("telegram", {}).get("enabled", True):
        return

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Setting up Telegram bot for messages...{Style.RESET_ALL}"
        )  # Output the verbose message

        if config.get("telegram", {}).get("verify_env", True):
            verify_dot_env_file()  # Verify the same repository provider used by the client.

        try:  # Try to initialize the Telegram bot
            TELEGRAM_BOT = TelegramBot(
                env_file=notification_context.telegram_env_file(
                    __file__, config.get("telegram", {}).get("verify_env", True)
                )
            )
            telegram_module.TELEGRAM_BOT = TELEGRAM_BOT  # Route imported exception hooks through this producer.
            notification_context.publish_device_context(
                telegram_module, __file__, system_name=platform.system, basename=os.path.basename
            )
        except Exception as e:
            print(
                f"{BackgroundColors.RED}Failed to initialize Telegram bot: {e}{Style.RESET_ALL}"
            )  # Report initialization failure to terminal
            TELEGRAM_BOT = None  # Set to None if initialization fails
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        notification_context.report_exception(e, send_exception_via_telegram)
        raise  # Re-raise to preserve original failure semantics


def parse_cli_arguments():
    """
    Parse command-line arguments for the dataset converter.

    :return: Parsed ArgumentParser namespace.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Parsing command-line arguments...{Style.RESET_ALL}"
        )  # Output the verbose message

        parser = argparse.ArgumentParser(
            description="Multi-Format Dataset Converter: convert ARFF/CSV/Parquet/TXT datasets"
        )  # Create the argument parser
        parser.add_argument("--config", default=None, help="Path to YAML configuration")
        add_oom_recovery_arguments(parser)
        parser.add_argument(
            "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
        )  # Allow concurrent runs to have distinct operating-system identities.

        parser.add_argument(
            "-i", "--input", type=str, help="Input path (file or directory). If not provided, uses ./Input"
        )  # Input path argument
        parser.add_argument(
            "-o", "--output", type=str, help="Output directory. If not provided, uses ./Converted"
        )  # Output directory argument
        parser.add_argument(
            "-f",
            "--formats",
            type=str,
            help=(
                "Comma-separated output formats to produce (arff,csv,parquet,txt). If not provided, all formats are"
                " produced"
            ),
        )  # Output formats argument
        parser.add_argument(
            "--input-file-formats",
            type=str,
            help="Comma-separated input formats to discover (arff,csv,parquet,txt). If not provided, uses config",
        )  # Input file formats argument
        parser.add_argument(
            "--output-file-formats",
            type=str,
            help="Comma-separated output formats to produce (arff,csv,parquet,txt). If not provided, uses config",
        )  # Output file formats argument
        parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose output")  # Verbose mode flag
        parser.add_argument(
            "--low-memory", dest="low_memory", action="store_true", help="Enable low memory mode"
        )  # Low memory mode flag
        parser.add_argument(
            "--no-low-memory", dest="no_low_memory", action="store_true", help="Disable low memory mode"
        )  # No low memory mode flag

        cli_args = parser.parse_args()  # Parse the dataset-converter arguments.
        set_runtime_process_name(
            cli_args.process_name, script_path=__file__
        )  # Apply the generated htop identity before conversion initialization.
        return cli_args  # Return parsed CLI arguments.
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_low_memory(cli_args: "argparse.Namespace", config: Optional[dict]) -> bool:
    """
    Resolve final low_memory flag using CLI arguments and configuration.

    :param cli_args: Parsed CLI arguments.
    :param config: Loaded configuration dictionary.
    :return: Final low_memory boolean value.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        cli_low = bool(
            getattr(cli_args, "low_memory", False)
        )  # Verify if --low-memory flag was provided in CLI arguments
        cli_no_low = bool(
            getattr(cli_args, "no_low_memory", False)
        )  # Verify if --no-low-memory flag was provided in CLI arguments

        if cli_low and cli_no_low:  # If both flags are provided, this is a conflict
            raise ValueError(
                "Conflicting CLI options: --low-memory and --no-low-memory were both provided"
            )  # Report the conflict as an error

        if cli_low:  # --low-memory takes precedence
            return True  # Enable low memory mode
        if cli_no_low:  # --no-low-memory takes precedence
            return False  # Disable low memory mode

        try:  # Attempt to access low_memory setting from configuration if CLI flags were not provided
            cfg_section = (
                config.get("dataset_converter", {}) if isinstance(config, dict) else {}
            )  # Safely access config section
            cfg_value = cfg_section.get("low_memory")  # Retrieve low_memory from config
            if isinstance(cfg_value, bool):  # Only accept boolean
                return cfg_value  # Use config value if valid
        except Exception:  # Ignore config access issues
            pass  # Fallback to default

        return False  # Default: disable low memory mode if not specified
    except Exception as e:  # Catch any exception to ensure logging
        print(str(e))  # Print error to terminal for server logs
        raise  # Re-raise to preserve original failure semantics


def resolve_entry_with_trailing_space(current_path: str, entry: str, stripped_part: str) -> str:
    """
    Resolve and optionally rename a directory entry with trailing spaces.

    :param current_path: Current directory path.
    :param entry: Directory entry name.
    :param stripped_part: Normalized target name without surrounding spaces.
    :return: Resolved path after optional rename.
    """

    return dataset_paths.resolve_entry_with_trailing_space(
        current_path,
        entry,
        stripped_part,
        verbose_output=verbose_output,
        colors=BackgroundColors,
        style=Style,
    )


def resolve_full_trailing_space_path(filepath: str) -> str:
    """
    Resolve trailing space issues across all path components.

    :param filepath: Path to resolve potential trailing space mismatches.
    :return: Corrected full path if matches are found, otherwise original filepath.
    """

    return dataset_paths.resolve_full_trailing_space_path(
        filepath,
        verbose_output=verbose_output,
        colors=BackgroundColors,
        style=Style,
        resolve_entry_with_trailing_space=resolve_entry_with_trailing_space,
    )


def verify_filepath_exists(filepath):
    """
    Verify if a file or folder exists at the specified path.

    :param filepath: Path to the file or folder
    :return: True if the file or folder exists, False otherwise
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return dataset_paths.verify_filepath_exists(
            filepath,
            source_file=__file__,
            verbose_output=verbose_output,
            colors=BackgroundColors,
            style=Style,
            resolve_full_trailing_space_path=resolve_full_trailing_space_path,
        )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def extract_input_paths_from_datasets(dmap: dict) -> list:  # Define a nested function to extract candidate paths
    """
    Extract input path candidates from datasets mapping.

    :param dmap: Datasets mapping from configuration.
    :return: List of candidate input path strings.
    """

    try:  # Wrap function logic to ensure production-safe monitoring
        if not dmap or not isinstance(dmap, dict):  # Verify mapping is a dict
            return []  # Return empty list when mapping is missing or invalid
        candidates = []  # Initialize list of candidate paths

        for key in sorted(dmap.keys()):  # Iterate deterministically over mapping keys
            val = dmap.get(key)  # Retrieve the mapping value for the current key
            if isinstance(val, str):  # If the mapping value is a string path
                cleaned = val.strip() if isinstance(val, str) else val  # Strip surrounding whitespace from the path
                if cleaned:  # Only add non-empty cleaned paths
                    candidates.append(cleaned)  # Add the cleaned string path to candidates
            elif isinstance(val, (list, tuple)):  # If the mapping value is a list/tuple of paths
                for p in val:  # Iterate each candidate path in the sequence
                    cleaned = p.strip() if isinstance(p, str) else p  # Strip surrounding whitespace from each candidate
                    if cleaned:  # Only add non-empty cleaned candidates
                        candidates.append(cleaned)  # Add the cleaned candidate to list
            elif isinstance(val, dict):  # If the mapping value is a nested dict
                single = val.get("path") or val.get("input")  # Extract a single path candidate from known keys
                if isinstance(single, str):  # If the single candidate is a string
                    cleaned = single.strip()  # Strip surrounding whitespace from the single candidate
                    if cleaned:  # Only add non-empty cleaned single candidate
                        candidates.append(cleaned)  # Add the single candidate to the list
                multi = val.get("paths") or val.get("inputs")  # Extract multi-paths from known keys

                if isinstance(multi, (list, tuple)):  # If multi-paths is a sequence
                    for candidate in multi:  # Iterate provided multi-path entries
                        cleaned = (
                            candidate.strip() if isinstance(candidate, str) else candidate
                        )  # Strip whitespace from each multi candidate
                        if cleaned:  # Only add non-empty cleaned entries
                            candidates.append(cleaned)  # Append each cleaned candidate to the list

        return candidates  # Return collected candidate paths
    except Exception as e:  # Catch exceptions inside function
        print(str(e))  # Print function exception to terminal for logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send function exception via Telegram
        raise  # Re-raise to preserve failure semantics


def validate_and_prepare_input_paths(paths: list) -> list:  # Define a nested function to validate and create inputs
    """
    Validate candidate input paths and ensure directories exist.

    :param paths: Candidate input path list.
    :return: List of validated input paths.
    """

    try:  # Wrap function logic to ensure production-safe monitoring
        valid = []  # Initialize list for validated existing paths
        for p in paths:  # Iterate provided candidate paths
            p_str = str(p).strip() if p is not None else ""  # Strip surrounding whitespace and coerce to string
            if not p_str:  # Skip empty or None entries after cleaning
                continue  # Continue to next candidate when value is falsy
            if verify_filepath_exists(p_str):  # Verify candidate exists on filesystem
                valid.append(p_str)  # Add existing cleaned path to validated list
            else:  # If candidate does not exist, do NOT create input directories automatically
                verbose_output(
                    f"{BackgroundColors.YELLOW}Configured input path does not exist, skipping:"
                    f" {BackgroundColors.CYAN}{p_str}{Style.RESET_ALL}"
                )  # Informative verbose message when configured input is missing
                continue  # Skip non-existing configured input paths without creating them

        return valid  # Return the list of validated paths
    except Exception as e:  # Catch exceptions inside function
        print(str(e))  # Print function exception to terminal for logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send function exception via Telegram
        raise  # Re-raise to preserve failure semantics


def resolve_output_path(arg_output: Optional[str], cfg_section: dict) -> str:
    """
    Resolve the output directory path from CLI argument or configuration.

    :param arg_output: Output path provided via CLI.
    :param cfg_section: The dataset_converter configuration section.
    :return: Resolved output path string.
    """

    try:  # Wrap function logic to ensure production-safe monitoring
        output_default = cfg_section.get("output_directory", "./Output") or "./Output"  # Determine configured default
        out = (
            arg_output if arg_output else output_default
        )  # Choose CLI-provided output or fallback default; do not create directories here to keep creation lazy
        return out  # Return the resolved output path without creating it (creation is performed lazily per-dataset)
    except Exception as e:  # Catch exceptions inside function
        print(str(e))  # Print function exception to terminal for logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send function exception via Telegram
        raise  # Re-raise to preserve failure semantics


def resolve_io_paths(args):
    """
    Resolve and validate input/output paths from CLI arguments.

    :param args: Parsed CLI arguments.
    :return: Tuple (input_path, output_path).
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Resolving input/output paths...{Style.RESET_ALL}"
        )  # Output the verbose message

        cfg = DEFAULTS.get("dataset_converter", {}) if DEFAULTS else {}  # Get dataset_converter config safely
        datasets_cfg = cfg.get("datasets", {})  # Resolve datasets mapping from config

        input_candidates = (
            [args.input] if args.input else extract_input_paths_from_datasets(datasets_cfg)
        )  # Build initial candidate list from CLI or config
        resolved_inputs = validate_and_prepare_input_paths(
            input_candidates
        )  # Validate and prepare candidate input paths
        out_path = resolve_output_path(
            args.output if hasattr(args, "output") else None, cfg
        )  # Resolve output path using function

        if not resolved_inputs:  # If no validated input paths were found
            print(
                f"{BackgroundColors.RED}No input path available from CLI or configuration datasets{Style.RESET_ALL}"
            )  # Report missing input paths
            return None, None  # Return failure when no inputs are available

        return resolved_inputs, out_path  # Return validated input list and resolved output path
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def configure_verbose_mode(args):
    """
    Enable verbose output mode when requested via CLI.

    :param args: Parsed CLI arguments.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if args.verbose:  # If verbose mode requested
            global VERBOSE  # Use global variable
            VERBOSE = True  # Enable verbose mode
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def configure_input_output_formats(args):
    """
    Update DEFAULTS with input and output file formats from CLI arguments.

    :param args: Parsed CLI arguments.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        global DEFAULTS  # Declare that we will assign to the module-global DEFAULTS

        if DEFAULTS is None:  # Verify DEFAULTS is initialized before mutation
            DEFAULTS = get_default_config()  # Initialize DEFAULTS if not yet initialized

        cfg_section = DEFAULTS.setdefault(
            "dataset_converter", {}
        )  # Retrieve or create the dataset_converter section in DEFAULTS

        if (
            hasattr(args, "input_file_formats") and args.input_file_formats
        ):  # Verify if input formats were provided via CLI
            parsed = [
                file.strip().lower().lstrip(".") for file in args.input_file_formats.split(",") if file.strip()
            ]  # Parse and normalize comma-separated input formats from CLI
            if parsed:  # Only update when parsed list is non-empty
                cfg_section["input_file_formats"] = (
                    parsed  # Override input_file_formats in DEFAULTS with CLI-provided value
                )

        if (
            hasattr(args, "output_file_formats") and args.output_file_formats
        ):  # Verify if output formats were provided via CLI
            parsed = [
                file.strip().lower().lstrip(".") for file in args.output_file_formats.split(",") if file.strip()
            ]  # Parse and normalize comma-separated output formats from CLI
            if parsed:  # Only update when parsed list is non-empty
                cfg_section["output_file_formats"] = (
                    parsed  # Override output_file_formats in DEFAULTS with CLI-provided value
                )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def create_directories(directory_name):
    """
    Creates a directory if it does not exist.

    :param directory_name: Name of the directory to be created.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if not directory_name:  # Empty string or None
            print(
                f"{BackgroundColors.YELLOW}Warning: create_directories called with empty path;"
                f" skipping{Style.RESET_ALL}"
            )
            return  # Skip when no valid directory name provided

        verbose_output(
            f"{BackgroundColors.GREEN}Creating directory: {BackgroundColors.CYAN}{directory_name}{Style.RESET_ALL}"
        )  # Output the verbose message

        if not verify_filepath_exists(directory_name):  # If the directory does not exist
            os.makedirs(directory_name, exist_ok=True)  # Create the directory using exist_ok to avoid race conditions
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def get_dataset_files(directory=None):
    """
    Get all dataset files in the specified directory and its subdirectories.

    :param directory: Path to the directory to search for dataset files.
    :return: List of paths to dataset files.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Searching for dataset files in:"
            f" {BackgroundColors.CYAN}{directory}{Style.RESET_ALL}"
        )  # Output the verbose message

        dataset_files = []  # List to store discovered dataset file paths
        cfg = DEFAULTS.get("dataset_converter", {}) if DEFAULTS else {}  # Get dataset_converter settings from DEFAULTS
        ignore_list = cfg.get(
            "ignore_dirs",
            [
                "Classifiers",
                "Classifiers_Hyperparameters",
                "Converted",
                "Data_Separability",
                "Dataset_Description",
                "Feature_Analysis",
                "Results",
            ],
        )  # Get ignore directories list from configuration (default expanded)

        ignore_files = cfg.get("ignore_files", ["results", "summary"]) or [
            "results",
            "summary",
        ]  # Get ignore filename substrings from configuration (default to ["results", "summary"])
        input_fmts = resolve_input_file_formats(None)  # Resolve allowed input formats from configuration for discovery
        allowed_exts = {
            "." + str(f).lower().lstrip(".") for f in input_fmts
        }  # Build allowed extensions set from input formats

        if directory:  # If a specific directory argument provided
            roots = [directory]  # Use the provided directory as single root to scan
        else:  # If no directory argument provided
            datasets_map = cfg.get("datasets", {})  # Retrieve datasets mapping from configuration
            roots = []  # Initialize roots list for scanning

            for v in datasets_map.values():  # Iterate over dataset groups in mapping
                if isinstance(v, (list, tuple)):  # If mapping value is a list of paths
                    for candidate in v:  # Iterate candidate paths inside list
                        roots.append(candidate)  # Add candidate path to roots list
                elif isinstance(v, str):  # If mapping value is a single path string
                    roots.append(v)  # Add single path to roots list

        for root in roots:  # Iterate roots to walk through filesystem
            if not root:  # If root is empty string or None
                continue  # Skip empty root entries safely

            for dirpath, dirs, files in os.walk(root):  # Walk the directory tree starting at root
                dirs[:] = [directory for directory in dirs if directory != ".ddos-oom-work"]
                if any(
                    ignore_word.lower() in dirpath.lower() for ignore_word in ignore_list
                ):  # If the current path contains ignored directory names
                    continue  # Skip ignored directories
                for file in files:  # Iterate files in the current directory
                    lower_filename = file.lower()  # Lowercase filename for case-insensitive comparison
                    if any(
                        ignore_sub.lower() in lower_filename for ignore_sub in ignore_files
                    ):  # If the filename contains any of the ignored substrings
                        continue  # Skip files that match ignore patterns
                    if (
                        os.path.splitext(file)[1].lower() in allowed_exts
                    ):  # Verify if the file has an allowed input format extension
                        dataset_files.append(os.path.join(dirpath, file))  # Append full file path to results list

        try:  # Sort the discovered dataset files alphabetically in a case-insensitive manner for deterministic order
            dataset_files = sorted(dataset_files, key=lambda p: str(p).lower())  # Sort paths case-insensitively
        except Exception:  # If case-insensitive sorting fails for any reason, fall back to regular sorting
            dataset_files = sorted(dataset_files, key=lambda p: str(p))  # Sort paths with default string comparison

        return dataset_files  # Return collected dataset file paths
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def scan_top_level_for_supported_files(input_directory: str) -> list:
    """
    Scan the directory itself for supported extensions.

    :param input_directory: Directory path to scan.
    :return: List of supported files found directly under the directory.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        input_fmts = resolve_input_file_formats(None)  # Resolve allowed input formats from configuration for discovery
        supported_exts = {
            "." + str(file).lower().lstrip(".") for file in input_fmts
        }  # Build supported extensions set from input formats
        direct_files = []  # Container for files found directly under the directory
        if os.path.isdir(input_directory):  # Verify the path is a directory before listing
            for entry in os.listdir(input_directory):  # Iterate entries directly under the directory
                candidate = os.path.join(input_directory, entry)  # Build candidate full path
                if (
                    os.path.isfile(candidate) and os.path.splitext(entry)[1].lower() in supported_exts
                ):  # Verify file and extension
                    direct_files.append(candidate)  # Add matching file to direct_files

        try:  # Sort the directly found files alphabetically in a case-insensitive manner for deterministic order
            direct_files = sorted(direct_files, key=lambda p: str(p).lower())  # Sort paths case-insensitively
        except Exception:  # If case-insensitive sorting fails for any reason, fall back to regular sorting
            direct_files = sorted(direct_files, key=lambda p: str(p))  # Sort paths with default string comparison
        return direct_files  # Return the directly found files (may be empty)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def scan_immediate_subdirs_for_files(input_directory: str) -> list:
    """
    Scan each immediate subdirectory for dataset files and return first non-empty result.

    :param input_directory: Directory path whose immediate children will be scanned.
    :return: List of dataset files found in the first child directory containing supported files.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if not os.path.isdir(input_directory):  # Verify the input path is a directory before exploring children
            return []  # Return empty list when input is not a directory
        for entry in os.listdir(input_directory):  # Iterate child entries to explore subdirectories
            if entry == ".ddos-oom-work":
                continue
            child = os.path.join(input_directory, entry)  # Build child path
            if os.path.isdir(child):  # Only consider child directories
                child_files = get_dataset_files(child)  # Attempt recursive discovery in the child directory
                if child_files:  # If any files were discovered in the child
                    return child_files  # Return the first non-empty child discovery
        return []  # Return empty list when no child directories contain dataset files
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_dataset_files(input_directory):
    """
    Resolve dataset files from a directory or a single file path.

    :param input_directory: Input directory or single file path.
    :return: List of dataset file paths.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if os.path.isfile(input_directory):  # If the input_directory is actually a file
            return [input_directory]  # Return a single-item list containing the file path

        files = get_dataset_files(input_directory)  # Attempt to recursively discover dataset files under the directory
        if files:  # If recursive discovery returned any files
            try:  # Sort the discovered files alphabetically in a case-insensitive manner for deterministic order
                files = sorted(files, key=lambda p: str(p).lower())  # Sort paths case-insensitively
            except Exception:  # If case-insensitive sorting fails for any reason, fall back to regular sorting
                files = sorted(files, key=lambda p: str(p))  # Sort paths with default string comparison
            return files  # Return discovered files immediately

        direct_files = scan_top_level_for_supported_files(
            input_directory
        )  # Scan the directory itself for supported extensions
        if direct_files:  # If direct files were found in the top-level directory
            try:  # Sort the directly found files alphabetically in a case-insensitive manner for deterministic order
                direct_files = sorted(direct_files, key=lambda p: str(p).lower())  # Sort paths case-insensitively
            except Exception:  # If case-insensitive sorting fails for any reason, fall back to regular sorting
                direct_files = sorted(direct_files, key=lambda p: str(p))  # Sort paths with default string comparison
            return direct_files  # Return the directly found files

        child_files = scan_immediate_subdirs_for_files(
            input_directory
        )  # Scan each immediate subdirectory separately to handle unusual mounts
        if child_files:  # If any files were discovered in an immediate child directory
            try:  # Sort the child-discovered files alphabetically in a case-insensitive manner for deterministic order
                child_files = sorted(child_files, key=lambda p: str(p).lower())  # Sort paths case-insensitively
            except Exception:  # If case-insensitive sorting fails for any reason, fall back to regular sorting
                child_files = sorted(child_files, key=lambda p: str(p))  # Sort paths with default string comparison
            return child_files  # Return the first non-empty child discovery

        return []  # Return empty list when no dataset files could be located
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_formats(formats):
    """
    Normalize and validate the list of output formats.

    :param formats: List or string of formats.
    :return: Cleaned list of formats.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if formats is None:  # If no specific formats were provided
            return ["arff", "csv", "parquet", "txt"]  # Default to all supported formats

        if isinstance(formats, str):  # If provided as CSV string
            return [f.strip().lower().lstrip(".") for f in formats.split(",") if f.strip()]  # Split and clean

        return [f.strip().lower().lstrip(".") for f in formats if isinstance(f, str)]  # Clean list
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_input_file_formats(formats_list: Optional[list]) -> list:
    """
    Resolve input_file_formats from configuration and return final discovery formats.

    :param formats_list: The formats requested via CLI or per-call.
    :return: The list of input formats to allow during file discovery.
    """

    try:  # Wrap resolution to avoid raising from malformed DEFAULTS
        cfg_section = (
            DEFAULTS.get("dataset_converter", {}) if DEFAULTS else {}
        )  # Retrieve dataset_converter section from DEFAULTS
        in_formats = cfg_section.get("input_file_formats", None)  # Retrieve configured input_file_formats from config

        if in_formats is None:  # If configuration does not provide input_file_formats
            return formats_list or [
                "arff",
                "csv",
                "parquet",
                "txt",
            ]  # Return provided formats_list or all formats as default

        norm = [str(file).lower() for file in in_formats or []]  # Normalize configured entries to lowercase strings
        allowed = ["arff", "csv", "parquet", "pcap", "stats", "txt"]  # Allowed input formats list
        final = [file for file in norm if file in allowed]  # Filter configured formats to allowed set

        if not final:  # If no valid configured formats remain after filtering
            return formats_list or [
                "arff",
                "csv",
                "parquet",
                "txt",
            ]  # Fallback to all formats when config invalid or empty

        return final  # Return the configured list of input formats
    except Exception:  # Fallback on any unexpected error during resolution
        return formats_list or ["arff", "csv", "parquet", "txt"]  # Return provided formats_list or all formats on error


def resolve_output_file_formats(formats_list: Optional[list]) -> list:
    """
    Resolve output_file_formats from configuration and return final target formats.

    :param formats_list: The formats requested via CLI or per-call.
    :return: The list of formats to actually generate.
    """

    try:  # Wrap resolution to avoid raising from malformed DEFAULTS
        cfg_section = (
            DEFAULTS.get("dataset_converter", {}) if DEFAULTS else {}
        )  # Retrieve dataset_converter section from DEFAULTS
        out_formats = cfg_section.get(
            "output_file_formats", None
        )  # Retrieve configured output_file_formats from config

        if out_formats is None:  # If configuration does not provide output_file_formats
            return formats_list or []  # Return provided formats_list or empty list when not configured

        norm = [str(file).lower() for file in out_formats or []]  # Normalize configured entries to lowercase strings
        allowed = ["arff", "csv", "parquet", "txt"]  # Allowed target formats list
        final = [file for file in norm if file in allowed]  # Filter configured formats to allowed set

        if not final:  # If no valid configured formats remain after filtering
            return formats_list or []  # Fallback to provided formats_list when config invalid or empty

        return final  # Return the configured list of output formats
    except Exception:  # Fallback on any unexpected error during resolution
        return formats_list or []  # Return provided formats_list or empty list on error


def resolve_destination_directory(input_directory, input_path, output_directory):
    """
    Determine where converted files should be saved.

    :param input_directory: Source directory.
    :param input_path: Path of the current file.
    :param output_directory: Base output directory.
    :return: Destination directory path.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if (
            str(output_directory).strip().lower()
            == "in-place"
            # Verify if in-place output mode is requested via CLI (--output in-place) or config (output_directory:
            # "in-place") to save converted files alongside input files
        ):
            in_place_dir = os.path.dirname(
                os.path.abspath(str(input_path))
            )  # Resolve absolute parent directory of input file for in-place output
            return (
                in_place_dir if in_place_dir else "."
            )  # Return parent directory of input file or fallback to current directory when parent is empty
        input_dir_str = (
            str(input_directory) if input_directory is not None else ""
        )  # Normalize input_directory to string
        out_dir_str = (
            str(output_directory) if output_directory is not None else ""
        )  # Normalize output_directory to string
        if not out_dir_str:  # Verify whether an output_directory was provided
            out_dir_str = "Converted"  # Use 'Converted' as default when not provided
        if os.path.isfile(input_dir_str):  # Verify when input_directory is actually a file path
            input_dir_str = (
                os.path.dirname(input_dir_str) or "."
            )  # Normalize to parent directory when a file was passed
        if os.path.isabs(out_dir_str):  # Verify if provided output_directory is absolute
            base_output = out_dir_str  # Use absolute output_directory directly as base
        else:  # When output_directory is relative, resolve it under the dataset input directory
            if input_dir_str and os.path.isdir(input_dir_str):  # Verify the input directory exists before joining
                base_output = os.path.join(
                    input_dir_str, out_dir_str
                )  # Place relative output_directory inside the input dataset directory
            else:  # Fallback when input directory is not available or does not exist
                base_output = os.path.join(
                    os.getcwd(), out_dir_str
                )  # Resolve relative output_directory under current working directory as last resort
        rel_dir = os.path.relpath(
            os.path.dirname(input_path), input_dir_str
        )  # Compute subdirectory path relative to input directory
        return (
            os.path.join(base_output, rel_dir) if rel_dir != "." else base_output
        )  # Preserve directory structure under resolved base
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def get_free_space_bytes(path):
    """
    Return the number of free bytes available on the filesystem
    containing the specified path.

    :param path: File or directory path to inspect.
    :return: Free space in bytes.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        target = path if os.path.isdir(path) else os.path.dirname(path) or "."  # Resolve target directory

        verbose_output(
            f"{BackgroundColors.GREEN}Verifying free space at: {BackgroundColors.CYAN}{target}{Style.RESET_ALL}"
        )  # Output verbose message

        try:  # Try to retrieve disk usage
            usage = shutil.disk_usage(target)  # Get disk usage statistics
            return usage.free  # Return free space
        except Exception as e:  # Catch any errors
            verbose_output(
                f"{BackgroundColors.RED}Failed to retrieve disk usage for {target}: {e}{Style.RESET_ALL}"
            )  # Log error
            return 0  # Fallback to zero
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def format_size_units(size_bytes):
    """
    Format a byte size into a human-readable string with appropriate units.

    :param size_bytes: Size in bytes.
    :return: Formatted size string.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if size_bytes is None:  # If size_bytes is None
            return "0 Bytes"  # Return 0 Bytes

        try:  # Try to convert to float
            size = float(size_bytes)  # Convert to float
        except Exception:  # Catch conversion errors
            return str(size_bytes)  # Return original value as string

        for unit in ("TB", "GB", "MB", "KB"):  # Iterate through units
            if size >= 1024**4 and unit == "TB":  # Terabytes
                return f"{size / (1024 ** 4):.2f} TB"  # Return formatted string
            if size >= 1024**3 and unit == "GB":  # Gigabytes
                return f"{size / (1024 ** 3):.2f} GB"  # Return formatted string
            if size >= 1024**2 and unit == "MB":  # Megabytes
                return f"{size / (1024 ** 2):.2f} MB"  # Return formatted string
            if size >= 1024**1 and unit == "KB":  # Kilobytes
                return f"{size / 1024:.2f} KB"  # Return formatted string

        return f"{int(size)} Bytes"  # Return bytes if less than 1 KB
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def has_enough_space_for_path(path, required_bytes):
    """
    Verify whether the filesystem containing the specified path has at least
    the required number of free bytes.

    :param path: Path where free space must be evaluated.
    :param required_bytes: Minimum number of bytes required.
    :return: True if there is enough free space, otherwise False.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        parent = os.path.dirname(path) or "."  # Determine the directory to inspect

        verbose_output(
            f"{BackgroundColors.GREEN}Evaluating free space for: {BackgroundColors.CYAN}{parent}{Style.RESET_ALL}"
        )  # Output verbose message

        free = get_free_space_bytes(parent)  # Retrieve free space
        free_str = format_size_units(free)  # Format free space
        req_str = format_size_units(required_bytes)  # Format required space
        verbose_output(
            f"{BackgroundColors.GREEN}Free space: {BackgroundColors.CYAN}{free_str}{BackgroundColors.GREEN}; required:"
            f" {BackgroundColors.CYAN}{req_str}{Style.RESET_ALL}"
        )  # Log details

        return free >= required_bytes  # Return comparison result
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def ensure_enough_space(path, required_bytes):
    """
    Ensure that the filesystem has enough space to write the required number of bytes.

    :param path: Destination file path to verify.
    :param required_bytes: Number of bytes required for writing.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if not has_enough_space_for_path(path, required_bytes):  # Verify free space for the write operation
            free = get_free_space_bytes(os.path.dirname(path) or ".")
            raise OSError(
                f"Not enough disk space to write {path}. Free: {format_size_units(free)}; required:"
                f" {format_size_units(required_bytes)}"
            )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def estimate_bytes_arff(df, overhead, attributes):
    """
    Estimate required bytes for ARFF output by serializing to an in-memory buffer.

    :param df: pandas DataFrame.
    :param overhead: Additional bytes for headers/metadata.
    :param attributes: List of attributes for ARFF serialization.
    :return: Integer number of required bytes.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        try:  # Attempt ARFF serialization
            buf = io.StringIO()  # In-memory text buffer

            arff_dict = {  # Create a dictionary to hold the ARFF data
                "description": "",  # Description of the dataset (can be left empty)
                "relation": "converted_data",  # Name of the relation (dataset)
                "attributes": attributes,  # List of attributes with their names and types
                "data": df.values.tolist(),  # Convert the DataFrame values to a list of lists for ARFF data
            }

            arff.dump(arff_dict, buf)  # Dump ARFF data into the buffer

            return max(1024, len(buf.getvalue().encode("utf-8")) + overhead)  # Return estimated size with overhead
        except Exception:  # Fallback: estimate via CSV
            return max(1024, int(df.memory_usage(deep=True).sum()))  # Estimate size based on DataFrame memory usage
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def estimate_bytes_csv(df, overhead):
    """
    Estimate required bytes to write a CSV file using an in-memory buffer.

    :param df: pandas DataFrame.
    :param overhead: Additional bytes for headers/metadata.
    :return: Integer number of required bytes.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        try:  # Attempt CSV serialization
            buf = io.StringIO()  # In-memory text buffer
            df.to_csv(buf, index=False)  # Serialize DataFrame to CSV
            return max(1024, len(buf.getvalue().encode("utf-8")) + overhead)  # Return estimated size with overhead

        except Exception:  # Fallback to memory usage
            return max(1024, int(df.memory_usage(deep=True).sum()))  # Estimate size based on DataFrame memory usage
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def estimate_bytes_parquet(df):
    """
    Estimate required bytes for Parquet output using DataFrame memory size.

    :param df: pandas DataFrame.
    :return: Integer number of required bytes.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return max(1024, int(df.memory_usage(deep=True).sum()))  # Estimate size based on DataFrame memory usage
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def estimate_bytes_from_lines(lines, overhead):
    """
    Estimate required bytes for plain-text lines (UTF-8 encoded).

    :param lines: List of text lines.
    :param overhead: Additional bytes for headers/metadata.
    :return: Integer number of required bytes.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return max(1024, sum(len((ln or "").encode("utf-8")) for ln in lines) + overhead)  # Estimate byte size
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def clean_parquet_file(input_path, cleaned_path):
    """
    Cleans Parquet files by rewriting them without any textual cleaning,

    :param input_path: Path to the input Parquet file.
    :param cleaned_path: Path where the rewritten Parquet file will be saved.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        df = pd.read_parquet(input_path, engine="fastparquet")  # Read parquet into DataFrame

        required_bytes = estimate_bytes_parquet(df)  # Estimate bytes needed for cleaned Parquet
        ensure_enough_space(cleaned_path, required_bytes)  # Ensure enough space to write the cleaned file

        df.to_parquet(cleaned_path, index=False)  # Write DataFrame back to parquet at destination
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def clean_arff_lines(lines):
    """
    Cleans ARFF files by removing unnecessary spaces in @attribute domain lists.

    :param lines: List of lines read from the ARFF file.
    :return: List of cleaned lines with sanitized domain values.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        cleaned_lines = []  # List to store cleaned lines

        for line in lines:  # Iterate through each line of the ARFF file
            if (
                line.strip().lower().startswith("@attribute") and "{" in line and "}" in line
            ):  # Verify if the line defines a domain list
                parts = line.split("{")  # Split before domain
                before = parts[0]  # Content before the domain
                domain = parts[1].split("}")[0]  # Extract domain content
                after = line.split("}")[1]  # Content after domain

                cleaned_domain = ",".join([val.strip() for val in domain.split(",")])  # Strip spaces inside domain list
                cleaned_line = f"{before}{{{cleaned_domain}}}{after}"  # Construct cleaned line
                cleaned_lines.append(cleaned_line)  # Add cleaned attribute line
            else:  # If the line is not an attribute definition
                cleaned_lines.append(line)  # Keep non-attribute lines unchanged

        return cleaned_lines  # Return the list of cleaned lines
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def clean_csv_or_txt_lines(lines):
    """
    Cleans TXT and CSV files by removing unnecessary spaces around comma-separated values.

    :param lines: List of lines read from the file.
    :return: List of cleaned lines with sanitized comma-separated values.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        cleaned_lines = []  # List to store cleaned lines

        for line in lines:  # Iterate through each line
            values = line.strip().split(",")  # Split the line on commas
            cleaned_values = [val.strip() for val in values]  # Strip whitespace
            cleaned_line = ",".join(cleaned_values) + "\n"  # Join cleaned values and add newline
            cleaned_lines.append(cleaned_line)  # Add cleaned line

        return cleaned_lines  # Return the list of cleaned lines
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def estimate_bytes_for_lines(lines):
    """
    Estimate the number of bytes a list of text lines will occupy when
    encoded as UTF-8.

    :param lines: List of text lines to measure.
    :return: Estimated byte size.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Estimating UTF-8 byte size for provided lines...{Style.RESET_ALL}"
        )  # Output verbose message

        return sum(len((ln or "").encode("utf-8")) for ln in lines)  # Compute and return byte size
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def write_cleaned_lines_to_file(cleaned_path, cleaned_lines):
    """
    Writes cleaned lines to a specified file.

    :param cleaned_path: Path to the file where cleaned lines will be written.
    :param cleaned_lines: List of cleaned lines to write to the file.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        cleaned_path = os.path.abspath(os.path.normpath(cleaned_path))  # Normalize and absolutize the cleaned file path
        parent_dir = os.path.dirname(cleaned_path)  # Compute parent directory for the cleaned file path
        if parent_dir and not verify_filepath_exists(parent_dir):  # Verify parent directory existence before any write
            os.makedirs(
                parent_dir, exist_ok=True
            )  # Create parent directory immediately before first write using exist_ok
        required_bytes = estimate_bytes_for_lines(cleaned_lines)  # Estimate bytes needed for cleaned lines
        ensure_enough_space(
            cleaned_path, required_bytes
        )  # Ensure enough space to write the cleaned file using same path

        with open(
            cleaned_path, "w", encoding="utf-8"
        ) as f:  # Open the cleaned file path for writing using normalized path
            f.writelines(cleaned_lines)  # Write all cleaned lines to the output file
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def clean_pcap_file(input_path: str, cleaned_path: str) -> None:
    """
    Copy a PCAP binary file to the cleaned path without textual modification.

    :param input_path: Path to the input PCAP binary file.
    :param cleaned_path: Path where the copied PCAP file will be saved.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        required_bytes = (
            os.path.getsize(input_path) if os.path.isfile(input_path) else 0
        )  # Estimate required bytes from the source file size on disk
        ensure_enough_space(cleaned_path, required_bytes)  # Ensure enough space to write the copied PCAP file
        shutil.copy2(input_path, cleaned_path)  # Copy the PCAP binary file to the cleaned path preserving all metadata
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def clean_file(input_path, cleaned_path):
    """
    Cleans ARFF, TXT, CSV, and Parquet files by removing unnecessary spaces in
    comma-separated values or domains. For Parquet files, it rewrites the file
    directly without textual cleaning.

    :param input_path: Path to the input file (.arff, .txt, .csv, .parquet).
    :param cleaned_path: Path to save the cleaned file.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        file_extension = os.path.splitext(input_path)[1].lower()  # Get the file extension of the input file

        verbose_output(
            f"{BackgroundColors.GREEN}Cleaning file: {BackgroundColors.CYAN}{input_path}{BackgroundColors.GREEN} and"
            f" saving to {BackgroundColors.CYAN}{cleaned_path}{Style.RESET_ALL}"
        )  # Output the verbose message

        if file_extension == ".parquet":  # Handle parquet files separately (binary format)
            clean_parquet_file(input_path, cleaned_path)  # Clean parquet file
            return  # Exit early after handling parquet

        if file_extension == ".pcap":  # Handle PCAP binary files by copying without textual modification
            clean_pcap_file(input_path, cleaned_path)  # Copy PCAP file to cleaned path without modification
            return  # Exit early after handling pcap

        with open(input_path, "r", encoding="utf-8") as f:  # Open the input file for reading
            lines = f.readlines()  # Read all lines from the file

        if file_extension == ".arff":  # Cleaning logic for ARFF files
            cleaned_lines = clean_arff_lines(lines)  # Clean ARFF lines
        elif file_extension in [".txt", ".csv", ".stats"]:  # Cleaning logic for TXT, CSV, and stats files
            cleaned_lines = clean_csv_or_txt_lines(lines)  # Clean TXT, CSV, and stats lines
        else:  # If the file extension is not supported
            raise ValueError(
                f"{BackgroundColors.RED}Unsupported file extension:"
                f" {BackgroundColors.CYAN}{file_extension}{Style.RESET_ALL}"
            )  # Raise error for unsupported formats

        write_cleaned_lines_to_file(cleaned_path, cleaned_lines)  # Write cleaned lines to the cleaned file path
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_arff_with_scipy(input_path):
    """
    Attempt to load an ARFF file using scipy. Decodes byte strings when necessary.

    :param input_path: Path to the ARFF file.
    :return: pandas DataFrame loaded from the ARFF file.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return dataset_readers.read_scipy_arff(input_path, scipy_arff.loadarff, pd.DataFrame)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_arff_with_liac(input_path):
    """
    Load an ARFF file using the liac-arff library.

    :param input_path: Path to the ARFF file.
    :return: pandas DataFrame loaded from the ARFF file.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return dataset_readers.read_liac_arff(input_path, arff.load, pd.DataFrame, pd.Index)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_arff_file(input_path):
    """
    Load an ARFF file, trying scipy first and falling back to liac-arff if needed.

    :param input_path: Path to the ARFF file.
    :return: pandas DataFrame loaded from the ARFF file.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        try:  # Try loading using scipy
            return load_arff_with_scipy(input_path)
        except Exception as e:  # If scipy fails, warn and try liac-arff
            verbose_output(
                f"{BackgroundColors.YELLOW}Warning: Failed to load ARFF with scipy ({e}). Trying with"
                f" liac-arff...{Style.RESET_ALL}"
            )

            try:  # Try loading using liac-arff
                return load_arff_with_liac(input_path)
            except Exception as e2:  # If both fail, raise an error
                raise RuntimeError(f"Failed to load ARFF file with both scipy and liac-arff: {e2}")
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_csv_file(input_path):
    """
    Load a CSV file into a pandas DataFrame.

    :param input_path: Path to the CSV file.
    :return: pandas DataFrame containing the loaded dataset.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        df = pd.read_csv(
            input_path, low_memory=(DEFAULTS or {}).get("dataset_converter", {}).get("low_memory", False)
        )  # Load the CSV file using safe DEFAULTS access
        df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names
        return df  # Return the DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_parquet_file(input_path):
    """
    Load a Parquet file into a pandas DataFrame.

    :param input_path: Path to the Parquet file.
    :return: pandas DataFrame loaded from the Parquet file.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        pf = ParquetFile(input_path)  # Load the Parquet file using fastparquet
        return pf.to_pandas()  # Convert the Parquet file to a pandas DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_txt_file(input_path):
    """
    Load a TXT file into a pandas DataFrame, assuming tab-separated values.

    :param input_path: Path to the TXT file.
    :return: pandas DataFrame containing the loaded dataset.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        df = pd.read_csv(
            input_path, sep="\t", low_memory=(DEFAULTS or {}).get("dataset_converter", {}).get("low_memory", False)
        )  # Load TXT file using safe DEFAULTS access
        df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names
        return df  # Return the DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def extract_packet_fields(pkt) -> dict:
    """
    Extract all fields from all layers of a Scapy packet dynamically.

    :param pkt: A Scapy Packet instance to extract fields from.
    :return: Dictionary with keys formatted as "LayerName.field_name".
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        row: dict[str, str | int | float | bool | None] = {}  # Store normalized packet fields.

        for layer_class in pkt.layers():  # Iterate each protocol layer class present in the packet
            layer_name = layer_class.__name__  # Retrieve the layer class name as the column prefix
            layer_instance = pkt.getlayer(layer_class)  # Retrieve the layer instance from the packet

            if layer_instance is None:  # Verify the layer instance is present before field extraction
                continue  # Skip missing layer instances safely

            for field_name, field_value in layer_instance.fields.items():  # Iterate all fields in this layer instance
                column_key = f"{layer_name}.{field_name}"  # Compose column key as "LayerName.field_name"

                try:  # Attempt to normalize field value to a safe serializable type
                    if isinstance(field_value, (bytes, bytearray)):  # If the value is raw bytes or bytearray
                        row[column_key] = field_value.decode(
                            "utf-8", errors="replace"
                        )  # Decode bytes to string using utf-8 with replacement on errors
                    elif isinstance(
                        field_value, (int, float, bool, type(None))
                    ):  # If value is a numeric, boolean, or None
                        row[column_key] = field_value  # Preserve numeric, boolean, and None values as-is
                    else:  # For any other object types not directly serializable
                        row[column_key] = str(
                            field_value
                        )  # Convert object to its string representation to preserve semantics
                except Exception:  # Fallback when value conversion fails for any reason
                    row[column_key] = None  # Assign None as safe fallback for unconvertible field values

        return row  # Return the extracted field dict representing this packet as a row
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def convert_pcap_to_dataframe(input_path: str) -> pd.DataFrame:
    """
    Read a PCAP file packet by packet using Scapy and construct a pandas DataFrame.

    :param input_path: Path to the PCAP binary file to parse.
    :return: pandas DataFrame where each row represents one network packet.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Reading PCAP file: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}"
        )  # Output the verbose message

        rows = []  # Initialize list to accumulate per-packet row dictionaries

        with PcapReader(
            input_path
        ) as reader:  # Open PcapReader in context manager for memory-efficient sequential iteration
            for pkt in reader:  # Iterate each packet from the PCAP file one at a time
                row = extract_packet_fields(pkt)  # Extract all layer fields from the current packet dynamically
                rows.append(row)  # Append the extracted row dict to the accumulator list

        df = pd.DataFrame(rows)  # Construct DataFrame from the accumulated list of per-packet dicts
        return df  # Return the fully constructed packet DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def normalize_dataframe_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize DataFrame column types to ensure homogeneous, PyArrow-compatible types.

    :param df: pandas DataFrame to normalize.
    :return: pandas DataFrame with enforced homogeneous column types.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if df is None:  # If DataFrame is None
            return df  # Return as-is when there is no DataFrame to normalize

        for col in list(df.columns):  # Iterate over a static list of columns to avoid mutation issues
            series = cast(pd.Series, df[col])  # Extract the column series for inspection and transformation

            try:  # Attempt to decode any bytes-like entries in this column
                if bool(
                    cast(Any, series.map(lambda x: isinstance(x, (bytes, bytearray))).any())
                ):  # If any bytes-like objects present
                    series = series.map(
                        lambda x: x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else x
                    )  # Decode bytes while preserving non-bytes
            except Exception:  # If decoding attempt fails for unexpected reasons
                series = series.map(
                    lambda x: x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else x
                )  # Best-effort decode fallback

            non_null = cast(pd.Series, series[~series.isna()])  # Slice non-null values for type inspection

            if non_null.empty:  # If column contains only nulls
                df[col] = series  # Preserve column as-is when empty of values
                continue  # Move to next column when nothing to infer

            types = set(type(v) for v in non_null.tolist())  # Collect concrete Python types present in the column

            if all(t in (int, float, np.integer, np.floating) for t in types):  # Numeric-only column detected
                df[col] = pd.to_numeric(
                    series, errors="coerce"
                )  # Coerce entire column to numeric, preserving NaN for invalid entries
                continue  # Column normalized to numeric, continue to next

            if all(t is bool for t in types):  # Boolean-only column detected
                try:  # Attempt to cast to pandas nullable boolean dtype
                    df[col] = series.astype("boolean")  # Use pandas nullable boolean to preserve NaN
                except Exception:  # Fallback when astype fails due to unexpected values
                    df[col] = series.map(lambda x: True if x else False)  # Best-effort boolean coercion
                continue  # Move to next column after boolean handling

            if all(t is str for t in types):  # String-only column detected
                df[col] = series.map(
                    lambda x: np.nan if pd.isna(x) else str(x)
                )  # Convert non-null entries to string while preserving NaN
                continue  # Move to next column after string normalization

            df[col] = series.map(
                lambda x: np.nan if pd.isna(x) else str(x)
            )  # Convert all non-null values to string while preserving NaN for mixed-type columns

        return df  # Return the normalized DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_pcap_stats_file(input_path: str) -> pd.DataFrame:
    """
    Load a PCAP statistics text file into a pandas DataFrame using safe multi-strategy parsing.

    :param input_path: Path to the PCAP statistics text file to parse.
    :return: pandas DataFrame parsed from the statistics file content.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Loading PCAP stats file: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}"
        )  # Output the verbose message

        try:  # Attempt CSV-style parsing as the first strategy using auto-detected delimiter
            df = pd.read_csv(
                input_path,
                sep=None,
                engine="python",
                low_memory=(DEFAULTS or {}).get("dataset_converter", {}).get("low_memory", False),
            )  # Parse using Python's auto-delimiter detection with safe DEFAULTS access
            if not df.empty and len(df.columns) > 1:  # Verify successful multi-column parse before accepting result
                df.columns = df.columns.str.strip()  # Strip whitespace from all column names
                return df  # Return the DataFrame when CSV-style parse succeeds with multiple columns
        except Exception:  # Fallback when CSV-style parsing fails or yields an unusable single-column result
            pass  # Continue to the next parsing strategy without raising

        rows: list[dict[str, str | None]] = []  # Store parsed key-value rows.

        with open(
            input_path, "r", encoding="utf-8", errors="replace"
        ) as fh:  # Open file with error replacement to handle non-UTF-8 bytes robustly
            for line in fh:  # Iterate each line in the stats file sequentially
                stripped = line.strip()  # Strip surrounding whitespace from each line

                if not stripped or stripped.startswith("#"):  # Skip empty lines and comment lines beginning with hash
                    continue  # Move to the next line when line is empty or a comment

                if ":" in stripped:  # Verify line contains a colon delimiter indicating a key-value pair
                    parts = stripped.split(":", 1)  # Split on the first colon only to preserve value content intact
                    key = parts[0].strip()  # Strip whitespace from the extracted key portion
                    value = (
                        parts[1].strip() if len(parts) > 1 else ""
                    )  # Strip whitespace from the extracted value portion
                    rows.append({"key": key, "value": value})  # Append structured key-value dict to the rows list
                else:  # Handle lines that contain no colon delimiter as raw content entries
                    rows.append(
                        {"key": stripped, "value": None}
                    )  # Append line as key with None value for unstructured lines

        if rows:  # Verify rows were successfully parsed before constructing the DataFrame
            df = pd.DataFrame(rows)  # Construct DataFrame from the list of parsed key-value dicts
            return df  # Return the constructed key-value DataFrame

        with open(
            input_path, "r", encoding="utf-8", errors="replace"
        ) as fh:  # Re-open file for fallback line-by-line parsing as last resort
            all_lines = [
                line.rstrip("\n") for line in fh if line.strip()
            ]  # Read all non-empty lines stripped of trailing newlines

        df = pd.DataFrame({"line": all_lines})  # Construct single-column fallback DataFrame from raw line content
        return df  # Return the fallback single-column DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_pcap_dataset(input_path: str) -> pd.DataFrame:
    """
    Load a PCAP binary file into a pandas DataFrame using Scapy's PcapReader.

    :param input_path: Path to the PCAP file to parse into a DataFrame.
    :return: pandas DataFrame where each row represents one network packet.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Loading PCAP dataset from: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}"
        )  # Output the verbose message

        df = convert_pcap_to_dataframe(input_path)  # Convert the PCAP binary file to a DataFrame using Scapy
        df = normalize_dataframe_types(
            df
        )  # Normalize DataFrame column types to ensure homogeneous types for downstream writers
        return df  # Return the loaded and normalized packet DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_dataset(input_path):
    """
    Load a dataset from a file in CSV, ARFF, TXT, or Parquet format into a pandas DataFrame.

    :param input_path: Path to the input dataset file.
    :return: pandas DataFrame containing the dataset.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Loading dataset from: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}"
        )  # Output the verbose message

        _, ext = os.path.splitext(input_path)  # Get the file extension of the input file
        ext = ext.lower()  # Convert the file extension to lowercase

        if ext == ".arff":  # If the file is in ARFF format
            df = load_arff_file(input_path)
        elif ext == ".csv":  # If the file is in CSV format
            df = load_csv_file(input_path)
        elif ext == ".parquet":  # If the file is in Parquet format
            df = load_parquet_file(input_path)
        elif ext == ".txt":  # If the file is in TXT format
            df = load_txt_file(input_path)
        elif ext == ".pcap":  # If the file is in PCAP binary format
            df = load_pcap_dataset(input_path)
        elif ext == ".stats":  # If the file is a PCAP statistics text file
            df = load_pcap_stats_file(input_path)
        else:  # Unsupported file format
            raise ValueError(f"Unsupported file format: {ext}")

        return df  # Return the loaded DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def convert_to_arff(df, output_path):
    """
    Convert a pandas DataFrame to ARFF format and save it to the specified output path.

    :param df: pandas DataFrame to be converted.
    :param output_path: Path to save the converted ARFF file.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Converting DataFrame to ARFF format and saving to:"
            f" {BackgroundColors.CYAN}{output_path}{Style.RESET_ALL}"
        )  # Output the verbose message

        attributes = [(col, "STRING") for col in df.columns]  # Define all attributes as strings
        df = df.astype(str)  # Ensure all values are strings

        arff_dict = {  # Create a dictionary to hold the ARFF data
            "description": "",  # Description of the dataset (can be left empty)
            "relation": "converted_data",  # Name of the relation (dataset)
            "attributes": attributes,  # List of attributes with their names and types
            "data": df.values.tolist(),  # Convert the DataFrame values to a list of lists for ARFF data
        }

        bytes_needed = estimate_bytes_arff(df, 512, attributes)  # Estimate size needed for ARFF output

        ensure_enough_space(output_path, bytes_needed)  # Ensure enough space to write the ARFF file

        with open(output_path, "w") as f:  # Open the output file for writing
            arff.dump(arff_dict, f)  # Dump the ARFF data into the file using liac-arff
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def convert_to_csv(df, output_path):
    """
    Convert a pandas DataFrame to CSV format and save it to the specified output path.

    :param df: pandas DataFrame to be converted.
    :param output_path: Path to save the converted CSV file.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Converting DataFrame to CSV format and saving to:"
            f" {BackgroundColors.CYAN}{output_path}{Style.RESET_ALL}"
        )  # Output the verbose message

        bytes_needed = estimate_bytes_csv(df, overhead=512)  # Estimate size needed for CSV output
        ensure_enough_space(output_path, bytes_needed)  # Ensure enough space to write the CSV file

        df.to_csv(
            output_path, index=False
        )  # Save the DataFrame to the specified output path in CSV format, without the index
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def convert_to_parquet(df, output_path):
    """
    Convert a pandas DataFrame to PARQUET format and save it to the specified output path.

    :param df: pandas DataFrame to be converted.
    :param output_path: Path to save the converted PARQUET file.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Converting DataFrame to PARQUET format and saving to:"
            f" {BackgroundColors.CYAN}{output_path}{Style.RESET_ALL}"
        )

        bytes_needed = estimate_bytes_parquet(df)  # Estimate size needed for PARQUET output
        ensure_enough_space(output_path, bytes_needed)  # Ensure enough space to write the PARQUET file

        df.to_parquet(
            output_path, index=False
        )  # Save the DataFrame to the specified output path in PARQUET format, without the index
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def convert_to_txt(df, output_path):
    """
    Convert a pandas DataFrame to TXT format and save it to the specified output path.

    :param df: pandas DataFrame to be converted.
    :param output_path: Path to save the converted TXT file.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Converting DataFrame to TXT format and saving to:"
            f" {BackgroundColors.CYAN}{output_path}{Style.RESET_ALL}"
        )  # Output the verbose message

        try:  # Try to estimate size by dumping to a string buffer
            buf = io.StringIO()  # Create an in-memory string buffer
            df.to_csv(buf, sep="\t", index=False)  # Dump DataFrame to TXT in the buffer using tab as separator
            lines = buf.getvalue().splitlines()  # Get lines from the buffer
        except Exception:  # Fallback if dumping fails
            lines = None  # Set lines to None to use memory usage estimation

        if lines is not None:  # If lines were successfully obtained
            bytes_needed = estimate_bytes_from_lines(lines, overhead=512)  # Estimate size based on lines
        else:  # Fallback to memory usage estimation
            bytes_needed = estimate_bytes_parquet(df)  # Estimate size based on DataFrame memory usage

        ensure_enough_space(output_path, bytes_needed)  # Ensure enough space to write the TXT file

        df.to_csv(
            output_path,
            sep="\t",
            index=False,
            # Save the DataFrame to the specified output path in TXT format, using tab as the separator and without the
            # index
        )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_datasets_cfg(cfg: dict) -> dict:
    """
    Resolve datasets mapping from configuration.

    :param cfg: Configuration dictionary containing dataset mappings.
    :return: Mapping of dataset names to path lists or empty dict.
    """

    try:  # Wrap resolution logic to ensure production-safe monitoring
        datasets_cfg = cfg.get("datasets", {})  # Retrieve the datasets mapping from configuration
        if not isinstance(datasets_cfg, dict):  # Verify datasets_cfg is a mapping of dataset names to path lists
            return {}  # Return an empty mapping when datasets configuration is invalid
        return datasets_cfg  # Return the resolved datasets mapping when valid
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def process_dataset_paths(ds_paths: list, context: dict, cfg: dict) -> None:
    """
    Process configured paths for a single dataset entry.

    :param ds_paths: Iterable of paths configured for the dataset.
    :param context: Processing context dictionary with runtime values.
    :param cfg: Full configuration dictionary for fallback values.
    :return: None
    """

    try:  # Wrap processing logic to ensure production-safe monitoring
        if isinstance(ds_paths, str):  # Verify ds_paths is a single string path
            ds_paths = [ds_paths]  # Wrap single string into a list for uniform processing
        elif not isinstance(ds_paths, (list, tuple)):  # Verify dataset entry is an iterable of paths
            return  # Return early when ds_paths is not a valid iterable

        for ds_path in ds_paths:  # Iterate configured paths for this dataset entry
            effective_input = ds_path  # Set effective input directory for this configured path
            out_dir = context.get("output_directory")  # Retrieve output_directory from context which may be None
            effective_output_base = (
                str(out_dir) if out_dir else os.path.join(str(ds_path), cfg.get("output_directory", "Converted"))
            )  # Determine per-dataset base output directory as a string
            dataset_files = resolve_dataset_files(effective_input)  # Resolve dataset files for this configured path
            if not dataset_files:  # If no files found for this configured path
                print(
                    f"{BackgroundColors.RED}No dataset files found in"
                    f" {BackgroundColors.CYAN}{effective_input}{Style.RESET_ALL}"
                )  # Print error message when no files found
                continue  # Continue to next configured path when empty

            formats_list = resolve_formats(
                context.get("formats")
            )  # Normalize and validate output formats for this path
            len_dataset_files = len(dataset_files)  # Count files to process for progress reporting

            pbar = tqdm(
                dataset_files,
                desc=(
                    f"{BackgroundColors.CYAN}Converting"
                    f" {BackgroundColors.CYAN}{len_dataset_files}{BackgroundColors.GREEN}"
                    f" {'file' if len_dataset_files == 1 else 'files'}{Style.RESET_ALL}"
                ),
                unit="file",
                colour="green",
                total=len_dataset_files,
                leave=False,
                dynamic_ncols=True,
            )  # Create a single-line progress bar for the conversion process

            for idx, input_path in enumerate(pbar, start=1):  # Iterate files for this configured path with index
                process_dataset_file(
                    idx, len_dataset_files, input_path, effective_input, effective_output_base, formats_list, pbar
                )  # Delegate per-file processing to function
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def process_dataset_file(
    idx: int,
    len_dataset_files: int,
    input_path: str,
    effective_input: str,
    effective_output_base: str,
    formats_list: list,
    pbar,
) -> None:
    """
    Process a single dataset file: clean, load and convert to requested formats.

    :param idx: Index of the file in the current processing batch.
    :param len_dataset_files: Total number of files in the current batch.
    :param input_path: Path to the input file being processed.
    :param effective_input: Effective input directory used for relative calculations.
    :param effective_output_base: Base output directory for converted files.
    :param formats_list: List of output formats to generate for this file.
    :param pbar: Progress bar instance used to display per-file progress.
    :return: None
    """

    try:  # Wrap per-file logic to ensure production-safe monitoring
        file = os.path.basename(str(input_path))  # Extract the file name from the full path
        name, ext = os.path.splitext(file)  # Split file name into base name and extension
        ext = ext.lower()  # Normalize extension to lowercase for matching

        formats_list = (
            resolve_formats(formats_list) if formats_list is not None else []
        )  # Normalize formats_list to a list when possible
        formats_list = resolve_output_file_formats(
            formats_list
        )  # Apply configured output_file_formats override when present
        orig_format = ext.lstrip('.')  # Compute original extension without leading dot for native-skip logic

        if orig_format in formats_list:  # Verify whether native format is included in requested targets
            formats_list = [
                f for f in formats_list if f != orig_format
            ]  # Remove native format to avoid rewriting original file

        if not is_supported_extension(
            ext
        ):  # Verify the file has an allowed input format extension before any further work
            return  # Return early to the caller when unsupported extension
        reclaim_clean_work_file(str(input_path))

        dest_dir = resolve_destination_directory(
            effective_input, input_path, effective_output_base
        )  # Determine destination directory preserving relative structure
        dest_dir = os.path.abspath(
            os.path.normpath(str(dest_dir))
        )  # Normalize and convert destination directory to absolute path to avoid inconsistencies

        source_identity = conversion_source_identity(str(input_path))
        needed_targets = []  # Initialize list of formats that actually require conversion for this file
        for fmt in formats_list:  # Iterate requested formats to detect missing outputs
            target_path = os.path.join(
                dest_dir, f"{name}.{fmt}"
            )  # Compute full target path for candidate output format using normalized dest_dir
            if conversion_needed(target_path, source_identity):
                needed_targets.append(fmt)  # Append format when output file does not exist and conversion is required
            elif source_identity is not None:
                record_validated_recovery(target_path, f"Validated completed {fmt} conversion")

        if not needed_targets:  # Verify whether any conversion is required after existence verifies
            return  # Return early when the file is already standardized and no conversions are necessary

        size_str = compute_file_size_str(
            str(input_path)
        )  # Retrieve formatted file size string for current input_path now that conversion is required
        send_telegram_message(
            TELEGRAM_BOT,
            f"Converting file [{idx}/{len_dataset_files}]: {input_path} ({size_str}) | Input format: {orig_format} |"
            f" Output formats: {', '.join(needed_targets)}",
        )  # Notify conversion start via Telegram with file index, name, size, input format, and output formats

        if pbar is not None:  # Verify progress bar instance exists before calling set_description
            try:  # Attempt to compute a relative path for the description to show in pbar
                rel = (
                    os.path.relpath(input_path, effective_input)
                    if effective_input and os.path.isdir(effective_input)
                    else os.path.basename(input_path)
                )  # Compute relative path when possible
            except Exception:  # Fallback to basename on error during relpath computation
                rel = os.path.basename(input_path)  # Use basename when relpath fails for pbar description
            pbar.set_description(
                f"{BackgroundColors.GREEN}Processing {BackgroundColors.CYAN}{rel}{Style.RESET_ALL}"
            )  # Update the progress bar description with the relative path

        create_destination_if_missing(
            dest_dir, verify_filepath_exists(dest_dir)
        )  # Verify and create destination directory lazily then update flag using normalized path
        cleaned_path = os.path.join(
            dest_dir, f"{name}{ext}"
        )  # Path for saving the cleaned file prior to conversion using normalized dest_dir
        source_metadata = inspect_source(input_path)  # Observe pre-cleaning source once.
        df, updated_identity = load_prepared_dataset(str(input_path), cleaned_path, source_identity)
        if updated_identity != source_identity:
            needed_targets = formats_list
        source_identity = updated_identity
        if "arff" in needed_targets:  # If ARFF format is required for output after verifies
            record_conversion(
                convert_to_arff,
                df,
                os.path.join(str(dest_dir), f"{name}.arff"),
                source_metadata,
                source_identity,
                str(input_path),
            )  # Convert and save as ARFF format
        if "csv" in needed_targets:  # If CSV format is required for output after verifies
            record_conversion(
                convert_to_csv,
                df,
                os.path.join(str(dest_dir), f"{name}.csv"),
                source_metadata,
                source_identity,
                str(input_path),
            )  # Convert and save as CSV format
        if "parquet" in needed_targets:  # If Parquet format is required for output after verifies
            record_conversion(
                convert_to_parquet,
                df,
                os.path.join(str(dest_dir), f"{name}.parquet"),
                source_metadata,
                source_identity,
                str(input_path),
            )  # Convert and save as Parquet format
        if "txt" in needed_targets:  # If TXT format is required for output after verifies
            record_conversion(
                convert_to_txt,
                df,
                os.path.join(str(dest_dir), f"{name}.txt"),
                source_metadata,
                source_identity,
                str(input_path),
            )  # Convert and save as TXT format

        output_paths_str = ", ".join(
            os.path.relpath(os.path.join(str(dest_dir), f"{name}.{fmt}"), start=str(dest_dir)) for fmt in needed_targets
        )  # Build comma-separated relative output paths string for Telegram success notification
        send_telegram_message(
            TELEGRAM_BOT,
            f"Converted: {file} | Output formats: {', '.join(needed_targets)} | Output paths: {output_paths_str}",
        )  # Notify successful conversion via Telegram with original filename, output formats, and output paths

        print()  # Print a newline for better readability between files in terminal output
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs in case of per-file failure
        send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Send full traceback via Telegram when per-file failure occurs
        raise  # Re-raise to preserve original failure semantics for upstream handling


def process_configured_datasets(context: dict) -> None:
    """
    Process datasets defined in configuration mapping.

    :param context: Dictionary with processing context values.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        cfg = context.get("cfg", {})  # Retrieve configuration section from context for processing
        datasets_cfg = resolve_datasets_cfg(cfg)  # Resolve and validate datasets mapping from config
        if not datasets_cfg:  # Verify datasets_cfg is a mapping of dataset names to path lists
            return  # Return immediately when configured datasets are not present or invalid

        for ds_name, ds_paths in datasets_cfg.items():  # Iterate each dataset entry in configuration mapping
            process_dataset_paths(ds_paths, context, cfg)  # Delegate per-dataset processing to function
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs in case of top-level failure
        send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Send full traceback via Telegram for top-level failures
        raise  # Re-raise to preserve original failure semantics for callers


def prepare_processing_context(context: dict) -> tuple:
    """
    Prepare common processing context values.

    :param context: Processing context dictionary with runtime values.
    :return: Tuple containing (cfg, input_directory, output_directory).
    """

    try:  # Wrap function logic to ensure production-safe monitoring
        cfg = context.get("cfg", {})  # Retrieve configuration section from context for processing
        input_directory, output_directory = prepare_input_context(
            context, cfg
        )  # Prepare input and output directories for processing
        return cfg, input_directory, output_directory  # Return prepared context values
    except Exception as e:  # Catch exceptions inside function
        print(str(e))  # Print function exception to terminal for logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send function exception via Telegram
        raise  # Re-raise to preserve failure semantics


def get_and_verify_dataset_files(input_directory: str, cfg: dict) -> tuple:
    """
    Gather dataset files and verify non-empty, printing message on empty.

    :param input_directory: Path to the input directory to scan for datasets.
    :param cfg: Configuration dictionary used for fallback values.
    :return: Tuple containing (dataset_files_list, len_dataset_files).
    """

    try:  # Wrap function logic to ensure production-safe monitoring
        dataset_files, len_dataset_files = gather_dataset_files(
            input_directory
        )  # Gather dataset files and their count for processing
        if not dataset_files:  # If no dataset files were found
            print(
                f"{BackgroundColors.RED}No dataset files found in"
                f" {BackgroundColors.CYAN}{input_directory}{Style.RESET_ALL}"
            )  # Print error message when directory is empty
            return [], 0  # Return empty results to signal caller to exit early
        return dataset_files, len_dataset_files  # Return discovered dataset files and their count
    except Exception as e:  # Catch exceptions inside function
        print(str(e))  # Print function exception to terminal for logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send function exception via Telegram
        raise  # Re-raise to preserve failure semantics


def create_progress_bar(dataset_files: list, len_dataset_files: int):
    """
    Create a progress bar for the conversion process.

    :param dataset_files: List of dataset files to display in the progress bar.
    :param len_dataset_files: Total number of dataset files for progress reporting.
    :return: A tqdm progress bar instance.
    """

    try:  # Wrap function logic to ensure production-safe monitoring
        bar_format_str = (
            BackgroundColors.CYAN
            + "{l_bar}{bar} "
            + BackgroundColors.CYAN
            + "{percentage:3.0f}%"
            + Style.RESET_ALL
            + "{r_bar}"
        )  # Compose bar_format with cyan percentage field
        pbar = tqdm(
            dataset_files,
            desc=(
                f"{BackgroundColors.CYAN}Converting {BackgroundColors.CYAN}{len_dataset_files}{BackgroundColors.GREEN}"
                f" {'file' if len_dataset_files == 1 else 'files'}{Style.RESET_ALL}"
            ),
            unit="file",
            colour="green",
            total=len_dataset_files,
            leave=False,
            dynamic_ncols=True,
            bar_format=bar_format_str,
        )  # Create a single-line progress bar for the conversion process with colored percentage
        return pbar  # Return the created progress bar instance
    except Exception as e:  # Catch exceptions inside function
        print(str(e))  # Print function exception to terminal for logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send function exception via Telegram
        raise  # Re-raise to preserve failure semantics


def iterate_and_process_with_pbar(
    pbar, input_directory: str, output_directory: str, formats_list: list, len_dataset_files: int
) -> None:
    """
    Iterate progress bar and delegate per-file processing to the per-file function.

    :param pbar: Progress bar instance iterating dataset files.
    :param input_directory: Source input directory used for relative calculations.
    :param output_directory: Base output directory for converted files.
    :param formats_list: List of output formats to generate for this run.
    :param len_dataset_files: Total number of files in the current batch.
    :return: None
    """

    try:  # Wrap function logic to ensure production-safe monitoring
        for idx, input_path in enumerate(pbar, start=1):  # Iterate through each dataset file with index
            process_single_input_file(
                idx,
                {
                    "input_path": input_path,
                    "input_directory": input_directory,
                    "output_directory": output_directory,
                    "formats_list": formats_list,
                    "len_dataset_files": len_dataset_files,
                    "pbar": pbar,
                },
            )  # Delegate per-file work to function
    except Exception as e:  # Catch exceptions inside function
        print(str(e))  # Print function exception to terminal for logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send function exception via Telegram
        raise  # Re-raise to preserve failure semantics


def process_input_directory(context: dict) -> None:
    """
    Process a single explicit input directory for conversion.

    :param context: Dictionary with processing context values.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        cfg, input_directory, output_directory = prepare_processing_context(
            context
        )  # Prepare context and directories for processing

        dataset_files, len_dataset_files = get_and_verify_dataset_files(
            input_directory, cfg
        )  # Gather dataset files and verify non-empty
        if not dataset_files:  # If no dataset files were found after verification
            return  # Exit early when function signaled empty discovery

        formats_list = resolve_formats(context.get("formats"))  # Normalize and validate output formats for the run
        formats_list = resolve_output_file_formats(
            formats_list
        )  # Apply configured output_file_formats override when present

        pbar = create_progress_bar(dataset_files, len_dataset_files)  # Create a progress bar for the conversion process

        iterate_and_process_with_pbar(
            pbar, input_directory, output_directory, formats_list, len_dataset_files
        )  # Iterate and process all files using function
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs when top-level failure occurs
        send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Send full traceback via Telegram for top-level failures
        raise  # Re-raise to preserve original failure semantics


def prepare_input_context(context: dict, cfg: dict) -> tuple:
    """
    Prepare input and output directory values from context and configuration.

    :param context: Processing context dictionary with runtime values.
    :param cfg: Configuration dictionary used for fallback defaults.
    :return: Tuple containing (input_directory, output_directory).
    """

    input_directory = context.get("input_directory")  # Retrieve provided input_directory from context
    output_directory = context.get("output_directory")  # Retrieve provided output_directory from context

    if not output_directory:  # If output directory is not provided, get it from defaults
        output_directory = cfg.get("output_directory", "Converted")  # Default to 'Converted' when not specified

    return input_directory, output_directory  # Return prepared input and output directories


def gather_dataset_files(input_directory: str) -> tuple:
    """
    Gather dataset files from the input directory and return them with count.

    :param input_directory: Path to the input directory to scan for datasets.
    :return: Tuple containing (dataset_files_list, len_dataset_files).
    """

    dataset_files = resolve_dataset_files(input_directory)  # Get all dataset files from the input directory

    try:  # Attempt to sort files case-insensitively for better user experience on case-insensitive file systems
        dataset_files = sorted(
            dataset_files, key=lambda p: str(p).lower()
        )  # Sort files case-insensitively by their string representation for consistent ordering across platforms
    except Exception:  # Fallback to regular sorting if case-insensitive sorting fails for any reason
        dataset_files = sorted(
            dataset_files, key=lambda p: str(p)
        )  # Sort files using regular string representation as a fallback

    len_dataset_files = len(dataset_files)  # Get the number of dataset files found

    return dataset_files, len_dataset_files  # Return both the list and its length


def process_single_input_file(idx: int, params: dict) -> None:
    """
    Process a single input file: clean, load and convert to requested formats.

    :param idx: Index of the file in the current processing batch.
    :param params: Dictionary with keys: input_path, input_directory, output_directory, formats_list, len_dataset_files,
        pbar.
    :return: None
    """

    try:  # Wrap per-file logic to ensure production-safe monitoring
        input_path = params.get("input_path")  # Extract input_path from params for this file
        input_directory = params.get("input_directory")  # Extract input_directory from params for relative pathing
        output_directory = params.get("output_directory")  # Extract output_directory from params for writing outputs
        formats_list = params.get("formats_list")  # Extract formats_list from params to know desired outputs
        len_dataset_files = params.get("len_dataset_files")  # Extract total count for progress messages
        pbar = params.get("pbar")  # Extract progress bar instance for updates

        file = os.path.basename(str(input_path))  # Extract the file name from the full path
        name, ext = os.path.splitext(file)  # Split file name into base name and extension
        ext = ext.lower()  # Normalize extension to lowercase for matching

        formats_list = (
            resolve_formats(formats_list) if formats_list is not None else []
        )  # Normalize formats_list to a list when possible
        formats_list = resolve_output_file_formats(
            formats_list
        )  # Apply configured output_file_formats override when present
        orig_format = ext.lstrip('.')  # Compute original extension without leading dot for native-skip logic

        if orig_format in formats_list:  # Verify whether native format is included in requested targets
            formats_list = [
                f for f in formats_list if f != orig_format
            ]  # Remove native format to avoid rewriting original file

        update_progress_description(pbar, input_path)  # Update progress bar description using function

        if not is_supported_extension(ext):  # Verify the file has an allowed input format extension before further work
            return  # Return early to the caller when unsupported extension
        reclaim_clean_work_file(str(input_path))

        dest_dir = resolve_destination_directory(
            input_directory, input_path, output_directory
        )  # Determine destination directory for converted files
        dest_dir = os.path.abspath(
            os.path.normpath(str(dest_dir))
        )  # Normalize and convert destination directory to absolute path to avoid inconsistencies

        source_identity = conversion_source_identity(str(input_path))
        needed_targets = []  # Initialize list for target formats that must be created for this file
        for fmt in formats_list:  # Iterate requested formats to verify if outputs already exist
            target_path = os.path.join(
                dest_dir, f"{name}.{fmt}"
            )  # Build expected target path for each candidate format using normalized dest_dir
            if conversion_needed(target_path, source_identity):
                needed_targets.append(fmt)  # Add format to needed_targets when output file does not exist
            elif source_identity is not None:
                record_validated_recovery(target_path, f"Validated completed {fmt} conversion")

        if not needed_targets:  # Verify whether any output formats actually need to be generated
            return  # Return early when file is already standardized and no conversion is required

        size_str = compute_file_size_str(
            str(input_path)
        )  # Retrieve formatted file size string for current input_path now that conversion is required
        send_telegram_message(
            TELEGRAM_BOT,
            f"Converting file [{idx}/{len_dataset_files}]: {input_path} ({size_str}) | Input format: {orig_format}",
        )  # Notify progress via Telegram for current file with file size and detected input format

        create_destination_if_missing(
            dest_dir, verify_filepath_exists(dest_dir)
        )  # Verify and create destination directory lazily then update flag using normalized path
        cleaned_path = os.path.join(
            dest_dir, f"{name}{ext}"
        )  # Path for saving the cleaned file prior to conversion using normalized dest_dir
        source_metadata = inspect_source(input_path)  # Observe pre-cleaning source once.
        df, updated_identity = load_prepared_dataset(str(input_path), cleaned_path, source_identity)
        if updated_identity != source_identity:
            needed_targets = formats_list
        source_identity = updated_identity

        perform_conversions(
            df,
            needed_targets,
            dest_dir,
            name,
            source_metadata=source_metadata,
            source_identity=source_identity,
            input_path=str(input_path),
        )  # Perform only the conversions that were detected as necessary
        output_paths_str = ", ".join(
            os.path.relpath(os.path.join(str(dest_dir), f"{name}.{fmt}"), start=str(dest_dir)) for fmt in needed_targets
        )  # Build comma-separated relative output paths string for Telegram success notification
        send_telegram_message(
            TELEGRAM_BOT,
            f"Converted: {file} | Output formats: {', '.join(needed_targets)} | Output paths: {output_paths_str}",
        )  # Notify successful conversion via Telegram with original filename, output formats, and output paths
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert for per-file failures
        print(str(e))  # Print error to terminal for server logs in case of per-file failure
        send_exception_via_telegram(
            type(e), e, e.__traceback__
        )  # Send full traceback via Telegram when per-file failure occurs
        raise  # Re-raise to preserve original failure semantics for upstream handling


def compute_file_size_str(path: str) -> str:
    """
    Return formatted file size in GB.

    :param path: Path to the file to measure.
    :return: Formatted size string like "1.23 GB".
    """

    try:  # Wrap size retrieval to avoid raising and ensure safe fallback
        if path and verify_filepath_exists(path):  # Verify the file exists before getting size
            size_bytes = os.path.getsize(path)  # Get file size in bytes from filesystem
            size_gb = size_bytes / (1024**3)  # Convert bytes to gigabytes
            return f"{size_gb:.2f} GB"  # Return formatted size string with two decimal places
        else:  # When file path is empty or does not exist
            return "0.00 GB"  # Default size string for missing file
    except Exception:  # Fallback if os.path operations throw
        return "0.00 GB"  # Use default size string on error


def update_progress_description(pbar, input_path: Optional[str]) -> None:
    """
    Update the progress bar description with the relative path of the current file.

    :param pbar: The tqdm progress bar instance to update.
    :param input_path: The full path of the current input file.
    :return: None
    """

    if pbar is None:  # Verify that a progress bar instance was provided
        return  # Return immediately when no progress bar is available
    try:  # Wrap path and size retrieval to avoid raising inside progress update
        input_path_str = (
            str(input_path) if input_path is not None else ""
        )  # Normalize input_path to string to satisfy os.path expectations
        rel = input_path_str  # Use the full input path string instead of computing a relative path
        try:  # Attempt to retrieve file size in bytes safely
            size_str = compute_file_size_str(input_path_str)  # Retrieve formatted file size string using function
        except Exception:  # Fallback when size retrieval fails for any reason
            size_str = "0.00 GB"  # Use default size string on error
    except Exception:  # Fallback when unexpected errors occur during path normalization
        input_path_str = (
            str(input_path) if input_path is not None else ""
        )  # Normalize input_path again in exception path
        rel = input_path_str  # Use the full input path string in exception path as well
        try:  # Attempt to retrieve file size in exception path
            size_str = compute_file_size_str(
                input_path_str
            )  # Retrieve formatted file size string using function in exception path
        except Exception:  # Fallback when size retrieval fails in exception path
            size_str = "0.00 GB"  # Use default size string on error
    pbar.set_description(
        f"{BackgroundColors.GREEN}Processing {BackgroundColors.CYAN}{rel}{BackgroundColors.GREEN}"
        f" ({BackgroundColors.CYAN}{size_str}{BackgroundColors.GREEN}){Style.RESET_ALL}"
    )  # Update the progress bar description with the input path and file size


def is_supported_extension(ext: str) -> bool:
    """
    Verify whether the file extension is one of the allowed input dataset formats.

    :param ext: The file extension to evaluate (including leading dot).
    :return: True when extension is supported, otherwise False.
    """

    input_fmts = resolve_input_file_formats(None)  # Resolve allowed input formats from configuration for discovery
    allowed_exts = {
        "." + str(f).lower().lstrip(".") for f in input_fmts
    }  # Build allowed extensions set from input formats
    return ext in allowed_exts  # Return True for allowed input format extensions and False otherwise


def create_destination_if_missing(dest_dir: str, dir_created: bool) -> bool:
    """
    Ensure destination directory exists; create lazily before first write.

    :param dest_dir: Destination directory path string.
    :param dir_created: Boolean flag indicating whether directory already exists.
    :return: Updated boolean flag indicating directory existence.
    """

    try:  # Enter guarded execution block to handle exceptions
        if not dir_created:  # Verify destination directory is missing before creation
            create_directories(dest_dir)  # Create destination directory lazily
            dir_created = True  # Mark destination as created to avoid redundant creation attempts
        return dir_created  # Return updated flag indicating directory existence
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def conversion_source_identity(input_path: str) -> str | None:
    """Bind resumable conversions to source bytes, effective settings, and code."""
    if os.environ.get(SUPERVISED_ENV) != "1":
        return None
    source = Path(input_path).resolve()
    payload = {
        "source": str(source),
        "source_sha256": file_sha256(source),
        "script_sha256": scientific_source_sha256(Path(__file__).resolve()),
        "config": DEFAULTS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def require_unchanged_source(input_path: str, expected_identity: str | None) -> None:
    """Reject cleaned bytes when their source changed during preparation."""
    if expected_identity is not None and conversion_source_identity(input_path) != expected_identity:
        raise RuntimeError("conversion source changed during cleaning")


def clean_with_identity(input_path: str, cleaned_path: str, expected_identity: str | None) -> str | None:
    """Clean under the destination lock and bind output to the observed source."""
    with output_lock(Path(cleaned_path)):
        atomic_write(
            cleaned_path,
            lambda staged: clean_file(input_path, staged),
            lambda _staged: require_unchanged_source(input_path, expected_identity),
        )
        updated_identity = conversion_source_identity(input_path)
        if Path(cleaned_path).resolve() != Path(input_path).resolve() and updated_identity != expected_identity:
            raise RuntimeError("conversion source changed during cleaning")
        return updated_identity


def clean_work_file(input_path: str) -> Path:
    """Use one source-specific scratch file on the source filesystem."""
    source = Path(input_path).resolve()
    key = hashlib.sha256(str(source).encode("utf-8")).hexdigest()
    return source.parent / ".ddos-oom-work" / key / f"cleaned{source.suffix}"


def reclaim_clean_work_file(input_path: str) -> None:
    """Remove a cleaned copy left by a killed earlier attempt."""
    work_file = clean_work_file(input_path)
    if work_file.exists():
        with output_lock(Path(input_path).resolve()):
            work_file.unlink(missing_ok=True)


def load_prepared_dataset(input_path: str, cleaned_path: str, expected_identity: str | None):
    """Prepare data without replacing an in-place source file."""
    if Path(cleaned_path).resolve() != Path(input_path).resolve():
        updated_identity = clean_with_identity(input_path, cleaned_path, expected_identity)
        frame = load_dataset(cleaned_path)
        require_unchanged_source(input_path, updated_identity)
        return frame, updated_identity

    with output_lock(Path(input_path).resolve()):
        work_file = clean_work_file(input_path)
        work_file.parent.mkdir(parents=True, exist_ok=True)
        work_file.unlink(missing_ok=True)
        try:
            clean_file(input_path, str(work_file))
            require_unchanged_source(input_path, expected_identity)
            frame = load_dataset(str(work_file))
            require_unchanged_source(input_path, expected_identity)
            return frame, expected_identity
        finally:
            work_file.unlink(missing_ok=True)


def conversion_target_identity(source_identity: str | None, target_path: str) -> str | None:
    if source_identity is None:
        return None
    return hashlib.sha256(f"{source_identity}:{Path(target_path).resolve()}".encode("utf-8")).hexdigest()


def conversion_needed(target_path: str, source_identity: str | None) -> bool:
    identity = conversion_target_identity(source_identity, target_path)
    return (
        not completed_matches(Path(target_path), identity)
        if identity is not None
        else not verify_filepath_exists(target_path)
    )


def record_conversion(converter, frame, target_path: str, source_metadata, source_identity, input_path: str) -> None:
    identity = conversion_target_identity(source_identity, target_path)
    observed_conversion(
        converter,
        frame,
        target_path,
        source_metadata=source_metadata,
        completion_identity=identity,
        completion_allowed=(
            (lambda: conversion_source_identity(input_path) == source_identity) if identity is not None else None
        ),
    )


def perform_conversions(
    df,
    formats_list: Optional[list],
    dest_dir: Optional[str],
    name: Optional[str],
    *,
    source_metadata=None,
    source_identity=None,
    input_path="",
) -> None:
    """
    Convert a DataFrame into the requested output formats and save to destination directory.

    :param df: The pandas DataFrame to convert.
    :param formats_list: The list of format names to generate (e.g., ['arff','csv']).
    :param dest_dir: The destination directory where outputs will be saved.
    :param name: The base filename (without extension) for output files.
    :return: None
    """

    formats = formats_list or []  # Ensure formats is a list to avoid issues with None
    df = normalize_dataframe_types(
        df
    )  # Normalize DataFrame types before any conversion to ensure homogeneous column types
    dest_dir_str = str(dest_dir) if dest_dir is not None else ""  # Ensure os.path.join receives a string
    dest_dir_str = os.path.abspath(
        os.path.normpath(dest_dir_str)
    )  # Normalize and absolutize dest_dir to ensure consistent writes and space verifies
    name_str = str(name) if name is not None else ""  # Ensure filename component is a string

    dir_created = verify_filepath_exists(dest_dir_str)  # Determine whether destination directory already exists

    if "arff" in formats:  # If ARFF format is requested for output
        dir_created = create_destination_if_missing(
            dest_dir_str, dir_created
        )  # Verify and create destination directory lazily then update flag
        record_conversion(
            convert_to_arff,
            df,
            os.path.join(dest_dir_str, f"{name_str}.arff"),
            source_metadata,
            source_identity,
            input_path,
        )  # Convert and save as ARFF format
    if "csv" in formats:  # If CSV format is requested for output
        dir_created = create_destination_if_missing(
            dest_dir_str, dir_created
        )  # Verify and create destination directory lazily then update flag
        record_conversion(
            convert_to_csv,
            df,
            os.path.join(dest_dir_str, f"{name_str}.csv"),
            source_metadata,
            source_identity,
            input_path,
        )  # Convert and save as CSV format
    if "parquet" in formats:  # If Parquet format is requested for output
        dir_created = create_destination_if_missing(
            dest_dir_str, dir_created
        )  # Verify and create destination directory lazily then update flag
        record_conversion(
            convert_to_parquet,
            df,
            os.path.join(dest_dir_str, f"{name_str}.parquet"),
            source_metadata,
            source_identity,
            input_path,
        )  # Convert and save as Parquet format
    if "txt" in formats:  # If TXT format is requested for output
        dir_created = create_destination_if_missing(
            dest_dir_str, dir_created
        )  # Verify and create destination directory lazily then update flag
        record_conversion(
            convert_to_txt,
            df,
            os.path.join(dest_dir_str, f"{name_str}.txt"),
            source_metadata,
            source_identity,
            input_path,
        )  # Convert and save as TXT format


def batch_convert(input_directory=None, output_directory=None, formats=None):
    """
    Batch converts dataset files from the input directory into multiple output formats

    :param input_directory: Path to the input directory containing dataset files.
    :param output_directory: Path to the output directory where converted files will be saved.
    :param formats: List of output formats to generate (e.g., ["arff", "csv"]). If None, all formats are generated.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Batch converting dataset files from"
            f" {BackgroundColors.CYAN}{input_directory}{BackgroundColors.GREEN} to"
            f" {BackgroundColors.CYAN}{output_directory}{Style.RESET_ALL}"
        )  # Output the verbose message

        cfg = (
            DEFAULTS.get("dataset_converter", {}) if DEFAULTS else {}
        )  # Get default configuration for dataset converter if available

        if not input_directory:  # Verify if no input_directory argument was given
            context = {
                "cfg": cfg,
                "output_directory": output_directory,
                "formats": formats,
            }  # Build context dictionary for configured datasets processing
            process_configured_datasets(context)  # Process datasets defined in configuration
            return  # Completed processing configured datasets, exit early

        context = {
            "cfg": cfg,
            "input_directory": input_directory,
            "output_directory": output_directory,
            "formats": formats,
        }  # Build context dictionary for input-directory processing
        process_input_directory(context)  # Process the explicit input directory
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def to_seconds(obj):
    """
    Converts various time-like objects to seconds.

    :param obj: The object to convert (can be int, float, timedelta, datetime, etc.)
    :return: The equivalent time in seconds as a float, or None if conversion fails
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return runtime_timing.to_seconds(obj)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def calculate_execution_time(start_time, finish_time=None):
    """
    Calculate the execution time and return a human-readable string.

    :param start_time: The start time or duration value (datetime, timedelta, or numeric seconds).
    :param finish_time: Optional finish time; if None, start_time is treated as the total duration.
    :return: Human-readable execution time string formatted as days, hours, minutes, and seconds.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return runtime_timing.calculate_execution_time(start_time, finish_time, convert=to_seconds)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def play_sound():
    """
    Play a sound when the program finishes and skip if the operating system is Windows.

    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        current_os = platform.system()  # Get the current operating system
        if current_os == "Windows":  # If the current operating system is Windows
            return  # Do nothing

        if verify_filepath_exists(SOUND_FILE):  # If the sound file exists
            if current_os in SOUND_COMMANDS:  # If the platform.system() is in the SOUND_COMMANDS dictionary
                os.system(f"{SOUND_COMMANDS[current_os]} {SOUND_FILE}")  # Play the sound
            else:  # If the platform.system() is not in the SOUND_COMMANDS dictionary
                print(
                    f"{BackgroundColors.RED}The {BackgroundColors.CYAN}{current_os}{BackgroundColors.RED} is not in the"
                    f" {BackgroundColors.CYAN}SOUND_COMMANDS dictionary{BackgroundColors.RED}. Please add"
                    f" it!{Style.RESET_ALL}"
                )
        else:  # If the sound file does not exist
            print(
                f"{BackgroundColors.RED}Sound file {BackgroundColors.CYAN}{SOUND_FILE}{BackgroundColors.RED} not found."
                f" Make sure the file exists.{Style.RESET_ALL}"
            )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def main():
    """
    Main function.

    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        print(
            f"{BackgroundColors.CLEAR_TERMINAL}{BackgroundColors.BOLD}{BackgroundColors.GREEN}Welcome to the"
            f" {BackgroundColors.CYAN}Multi-Format Dataset Converter{BackgroundColors.GREEN}!{Style.RESET_ALL}\n"
        )  # Output the Welcome message
        start_time = datetime.datetime.now()  # Get the start time of the program

        config_parser = argparse.ArgumentParser(add_help=False)
        config_parser.add_argument("--config")
        config_cli, _ = config_parser.parse_known_args()
        initialize_defaults(
            config_cli.config or "config.yaml"
        )  # Resolve defaults from the same file as the supervisor.
        set_runtime_process_name(
            None, script_path=__file__, config=DEFAULTS
        )  # Apply config.yaml process name when present before CLI parsing can optionally override it.

        setup_telegram_bot()  # Setup Telegram bot if configured

        args = parse_cli_arguments()  # Parse CLI arguments

        resolved_low_memory = resolve_low_memory(
            args, DEFAULTS
        )  # Resolve low_memory setting from CLI arguments and configuration

        # Attempt to store resolved low_memory back into DEFAULTS for use in other functions that read from it, but
        # don't fail if this doesn't work (e.g., if DEFAULTS is not a dict or is immutable)
        try:
            if isinstance(DEFAULTS, dict):  # Only attempt to set if DEFAULTS is a dict to avoid errors
                DEFAULTS.setdefault(
                    "dataset_converter", {}
                )  # Ensure the 'dataset_converter' section exists in DEFAULTS
                DEFAULTS["dataset_converter"][
                    "low_memory"
                    # Store the resolved low_memory value in DEFAULTS for use in other functions that read from it
                ] = resolved_low_memory
        except (
            Exception
            # Catch any exception that occurs during this storage attempt to avoid crashing the program,
            # since the resolved
            # value is already stored in the local variable and can be used directly by functions that need it without
            # relying on DEFAULTS
        ):
            # Silently ignore any errors that occur while trying to store the resolved low_memory value back into
            # DEFAULTS, since this is a best-effort attempt to make it available for functions that read from DEFAULTS,
            # but the program can still function correctly using the local variable without this storage if necessary
            pass

        input_paths, output_path = resolve_io_paths(args)  # Resolve and validate paths, returning list of inputs
        if input_paths is None or output_path is None:  # If either resolution failed
            return  # Exit early when inputs/outputs are invalid

        configure_verbose_mode(args)  # Enable verbose mode if requested

        configure_input_output_formats(args)  # Update DEFAULTS with input and output file formats from CLI

        send_telegram_message(
            TELEGRAM_BOT,
            f"Multi-Format Dataset Converter started for input: {', '.join(input_paths)} and output: {output_path} |"
            f" Input formats: {', '.join(resolve_input_file_formats(None))} | Output formats:"
            f" {', '.join(resolve_output_file_formats(None))} at {start_time.strftime('%Y-%m-%d %H:%M:%S')}",
        )  # Notify start via Telegram with input paths, output directory, start time, input formats, and output formats

        output_formats = (
            args.output_file_formats if args.output_file_formats else (args.formats if args.formats else None)
        )  # Preference: --output-file-formats > --formats > config fallback

        for input_path in input_paths:  # Iterate through each resolved input path
            batch_convert(input_path, output_path, formats=output_formats)  # Perform batch conversion per input path

        finish_time = datetime.datetime.now()  # Get the finish time of the program
        print(
            f"{BackgroundColors.GREEN}Start time:"
            f" {BackgroundColors.CYAN}{start_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{BackgroundColors.GREEN}Finish"
            " time:"
            f" {BackgroundColors.CYAN}{finish_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{BackgroundColors.GREEN}Execution"
            f" time: {BackgroundColors.CYAN}{calculate_execution_time(start_time, finish_time)}{Style.RESET_ALL}"
        )  # Output the start and finish times
        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Program finished.{Style.RESET_ALL}"
        )  # Output the end of the program message

        send_telegram_message(
            TELEGRAM_BOT,
            f"Multi-Format Dataset Converter finished for input: {', '.join(input_paths)} and output: {output_path}."
            f" Execution time: {calculate_execution_time(start_time, finish_time)}.",
        )  # Notify finish via Telegram

        (
            atexit.register(play_sound) if RUN_FUNCTIONS["Play Sound"] else None
        )  # Register the play_sound function to be called when the program exits if RUN_FUNCTIONS["Play Sound"] is True
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


if __name__ == "__main__":
    """
    This is the standard boilerplate that calls the main() function.

    :return: None
    """

    try:  # Protect main execution to ensure errors are reported and notified
        main()  # Call the main function
    except Exception as e:  # Catch any unhandled exception from main
        print(str(e))  # Print the exception message to terminal for logs
        try:  # Attempt to send full exception via Telegram
            send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback and message
        except Exception:  # If sending the notification fails, print traceback to stderr
            traceback.print_exc()  # Print full traceback to stderr as final fallback
        exit_if_memory_exhaustion(e)
        raise  # Re-raise to avoid silent failure and preserve original crash behavior
