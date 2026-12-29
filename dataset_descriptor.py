"""
================================================================================
Dataset Descriptor and Report Generator - dataset_descriptor.py
================================================================================
Author      : Breno Farias da Silva
Created     : 2025-10-07

What this module does
    - Recursively scans a directory (or single CSV file) and collects all
        matching CSV datasets.
    - Extracts metadata and summaries per file: sample/feature counts,
        feature types, missing values, detected label column and class
        distributions.
    - Embeds one proportional sample in 2D and 3D only after every class passes
        the variance check. See TSNE_DEFAULTS and the per-file sampling JSON.
    - Optionally computes cross-dataset compatibility reports comparing
        feature unions/intersections between dataset groups (`CROSS_DATASET_VALIDATE`).

Key defaults and globals
    - File discovery default extension: .csv
    - Results saved under each dataset base directory in `RESULTS_DIR`
        (default: ./Dataset_Description/). The per-dataset CSV is named
        `Dataset_Descriptor.csv` (config: `RESULTS_FILENAME`).
    - Cross-group report: saved as `Cross_{RESULTS_FILENAME}` in each
        group's results directory when `CROSS_DATASET_VALIDATE = True`.
    - t-SNE: uses sklearn.manifold.TSNE and adapts to `n_iter`/`max_iter`
        parameter name differences across scikit-learn versions.

Behavioral notes & guarantees
    - Check within-class variance before embedding. See downsample_with_class_awareness.
    - Numeric extraction tries `select_dtypes(include=["number"])` and
        attempts coercion of object/string columns to numeric when needed.
    - The script performs disk-space verification before writing large outputs.
    - The generator writes one cross-dataset CSV per dataset group and
        normalizes rows so the file's group appears as "Dataset A".

Usage
    - Run the script directly: `python3 dataset_descriptor.py` (adjust
        `DATASETS` constant or call `generate_dataset_report()` programmatically).

Dependencies
    - Python 3.9+
    - pandas, numpy, matplotlib, scikit-learn, tqdm, colorama

Limitations / TODO
    - Header detection and CSV parsing are pragmatic; malformed CSVs may
        require preprocessing.
    - Add CLI flags for `sample_size`, `CROSS_DATASET_VALIDATE`.
    - Consider structured logging instead of printing/redirecting stdout.
"""

if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle

        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass

if __name__ == "__main__":
    from utils.oom_supervisor import maybe_supervise

    maybe_supervise(__file__, "dataset_descriptor")


from utils import notification_context
from utils import label_detection
from utils import feature_names
from utils import runtime_logging
from utils import configuration
from utils.atomic_file import atomic_write
from utils.oom_artifact import (
    compatible_source_digest,
    recovery_configs,
    bundle_completed_matches,
    file_sha256,
    record_validated_recovery,
    scientific_source_sha256,
    output_lock,
    publish_bundle_completion,
)
from utils.oom_policy import add_oom_recovery_arguments
from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV
from utils.oom_supervisor import SUPERVISED_ENV, exit_if_memory_exhaustion, is_memory_exhaustion
import argparse  # For parsing CLI arguments
import shlex
import subprocess
from utils import runtime_timing
from utils import run_metadata
from utils import dataset_paths
from utils.table_images import (
    preflight_table_images,
    render_table_image,
)  # Shared venv-local browser setup and PNG export
import datetime  # For timestamping
import gc  # For explicit garbage collection
import hashlib
import json
import math  # For ceiling division in batch count computation
import matplotlib.pyplot as plt  # For plotting t-SNE results
import multiprocessing as mp  # For explicit process and semaphore resource finalization
import numpy as np  # For numerical operations
import os  # For running a command in the terminal
import pandas as pd  # For data manipulation
import platform  # For getting the operating system name
import psutil  # Local import to avoid global dependency if not needed
import re as re  # For regex operations  # noqa: F401 - shared runtime namespace dependency
import sys  # For system-specific parameters and functions
import telegram_bot as telegram_module  # For setting Telegram prefix and device info

import warnings
from contextlib import closing, contextmanager
import threading
import time
import sklearn
from threadpoolctl import threadpool_limits
import traceback  # For printing full exception tracebacks
import yaml  # For optional config.yaml loading when locating WGANGP outputs
from colorama import Style  # For coloring the terminal
from inspect import signature  # For inspecting function signatures and verifying generator objects
from Logger import Logger, SAO_PAULO_TIMEZONE_NAME  # For logging output to both terminal and file
from tempfile import TemporaryDirectory
from pathlib import Path  # For handling file paths
from PIL import Image  # For verifying image dimensions and upscaling if necessary
from sklearn.manifold import TSNE  # For t-SNE dimensionality reduction
from sklearn.preprocessing import StandardScaler  # For feature scaling
from telegram_bot import (
    TelegramBot,
    send_exception_via_telegram,
    send_telegram_message,
    setup_global_exception_hook,
)  # For sending progress messages and exceptions to Telegram
from utils.descriptor_checkpoint import FileCheckpoint
from utils.descriptor_groups import run_group
from utils.descriptor_inputs import configured_paths, input_rules, iter_csv_files
from utils.descriptor_neighbors import build_graph
from utils.descriptor_retry import restore_file, restore_projection
from utils.descriptor_sampling import _rank, sample_stream, target_label, variance_tolerance
from utils.oom_restart import read_cgroup_paths
from utils.descriptor_statistics import resolve_label, sampling_diagnostics, stream_statistics
from utils.descriptor_summary import SamplingSummary
from utils.runtime_progress import DurableTqdm as tqdm, emit_progress_record
from typing import (
    Any,
    cast,
    ContextManager,
    Hashable,
    Iterator,
    Optional,
)  # For type hinting and streaming batch generator
from utils.process_name import set_runtime_process_name  # Apply optional htop-visible process identities.

setup_global_exception_hook()  # Install global exception handler to catch unhandled exceptions


# Macros:
class BackgroundColors:  # Colors for the terminal
    CYAN = "\033[96m"  # Cyan
    GREEN = "\033[92m"  # Green
    YELLOW = "\033[93m"  # Yellow
    RED = "\033[91m"  # Red
    BOLD = "\033[1m"  # Bold
    UNDERLINE = "\033[4m"  # Underline
    CLEAR_TERMINAL = "\033[H\033[J"  # Clear the terminal


# Execution Constants will be sourced from configuration (CLI > config.yaml > defaults)
TELEGRAM_BOT: TelegramBot | None = None  # Optional until setup_telegram_bot runs.


SOUND_COMMANDS = {
    "Darwin": "afplay",
    "Linux": "aplay",
    "Windows": "start",
}

SOUND_FILE = "./.assets/Sounds/NotificationSound.wav"


TSNE_DEFAULTS = {
    "tsne_max_samples": 2000000,
    "tsne_variability_percent": 95,
    "tsne_max_iter": 1000,
    "tsne_jobs": 1,
    "tsne_heartbeat_seconds": 60,
}


def _tsne_options(config, n_iter=1000):
    section = (config or {}).get("dataset_descriptor", {})
    options = {key: section.get(key, value) for key, value in TSNE_DEFAULTS.items()}
    options["tsne_max_iter"] = section.get("tsne_max_iter", n_iter)
    for key, value in options.items():
        if key == "tsne_variability_percent":
            variance_tolerance(value)
            continue
        minimum = {"tsne_max_iter": 251, "tsne_max_samples": 32}.get(key, 1)
        if type(value) is not int or value < minimum:
            raise ValueError(f"dataset_descriptor.{key} must be an integer >= {minimum}")
    return options


@contextmanager
def _descriptor_stage(filename, stage, interval):
    """Emit progress even during synchronous native calls. Stop the timer on every exit."""
    proc = psutil.Process()
    cpu_start = time.process_time()
    started = time.monotonic()
    stop = threading.Event()

    def log(event):
        rss = proc.memory_info().rss / 2**30
        elapsed = time.monotonic() - started
        emit_progress_record(
            f"[DESCRIPTOR] {event} file={filename} stage={stage} elapsed={elapsed:.1f}s "
            f"cpu={time.process_time() - cpu_start:.1f}s RSS={rss:.2f}GiB "
            f"available={psutil.virtual_memory().available / 2**30:.2f}GiB"
        )

    def heartbeat():
        while not stop.wait(interval):
            log("heartbeat")

    log("start")
    timer = threading.Thread(target=heartbeat, name="descriptor-heartbeat", daemon=True)
    timer.start()
    event = "failed"
    try:
        yield
        event = "done"
    finally:
        stop.set()
        timer.join()
        log(event)


def get_default_config() -> dict:
    """
    Return default configuration used by dataset_descriptor.py.

    :return: A dictionary containing default configuration values for dataset_descriptor.py.
    """

    return {
        "dataset_descriptor": {
            **TSNE_DEFAULTS,
            "descriptor_memory_mb": 24576,
            "dataset_tsne": True,
            "tsne_drop_empty_columns": False,
            "dataset_labels": {},
            "benign_labels": {},
            "retry_skipped": False,
            "low_memory": True,
            "include_preprocessing_metrics": True,
            "include_data_augmentation_info": True,
            "generate_table_image": True,
            "table_image_format": "png",
            "table_image_timeout_ms": 30000,
            "csv_output_suffix": "_description",
            "class_column_name": "Label",
            "dropna_before_analysis": False,
            "compute_class_distribution": True,
            "compute_feature_statistics": True,
            "round_decimals": 4,
            "batch_threshold_gb": None,
        },
        "paths": {
            "dataset_description_subdir": "Dataset_Description",
            "preprocessing_summary_subdir": "Preprocessing_Summary",
            "data_augmentation_dir": "Data_Augmentation",
            "data_augmentation_sample_dir": "Samples",
            "logs_dir": "./Logs",
        },
        "execution": {
            "verbose": True,
            "cross_dataset_validate": True,
        },
        "datasets": {},
    }


def deep_merge_dicts(base: dict, override: dict) -> dict:
    """
    Recursively merge override into base and return new dict.

    :param base: The base dictionary to merge into (not modified).
    :param override: The dictionary with override values (not modified).
    :return: A new dictionary resulting from deep merging override into base.
    """

    return configuration.merge_dicts(base, override, deep_merge_dicts, allow_empty_override=True)


def load_config_file(path: str = "config.yaml") -> dict:
    """
    Load configuration from a YAML file if it exists, otherwise return an empty dict.

    :param path: Path to the YAML configuration file (default: "config.yaml").
    :return: Configuration dictionary loaded from the file, or empty dict if file does not exist or fails to load.
    """

    if path and verify_filepath_exists(path):  # Verify the path is non-empty and the file exists
        try:  # Attempt to open and parse the YAML file
            return configuration.read_yaml(path, yaml.safe_load)
        except Exception:  # Ignore any parse or read errors and return empty dict
            return {}  # Return empty dict on parse failure
    return {}  # Return empty dict when file path is missing or file does not exist


def parse_cli_args(argv=None) -> dict:
    """
    Parse CLI arguments and return a dictionary of config overrides.

    :param argv: List of command-line arguments (default: None, which uses sys.argv).
    :return: Dictionary of config overrides based on CLI arguments.
    """

    parser = argparse.ArgumentParser(add_help=False)  # Create argument parser without default help option
    parser.add_argument(
        "--process-name", type=str, default=None
    )  # Allow concurrent runs to have distinct operating-system identities.
    low_memory_group = parser.add_mutually_exclusive_group()
    low_memory_group.add_argument("--low-memory", dest="low_memory", action="store_true", default=None)
    low_memory_group.add_argument("--no-low-memory", dest="low_memory", action="store_false", default=None)
    parser.add_argument(
        "--include_preprocessing_metrics", dest="include_preprocessing_metrics", action="store_true", default=None
    )
    parser.add_argument(
        "--no-include_preprocessing_metrics", dest="include_preprocessing_metrics", action="store_false", default=None
    )
    parser.add_argument(
        "--include_data_augmentation_info", dest="include_data_augmentation_info", action="store_true", default=None
    )
    parser.add_argument(
        "--no-include_data_augmentation_info", dest="include_data_augmentation_info", action="store_false", default=None
    )
    parser.add_argument("--generate_table_image", dest="generate_table_image", action="store_true", default=None)
    parser.add_argument("--no-generate_table_image", dest="generate_table_image", action="store_false", default=None)
    parser.add_argument("--table_image_format", dest="table_image_format", default=None)
    parser.add_argument("--csv_output_suffix", dest="csv_output_suffix", default=None)
    parser.add_argument("--class_column_name", dest="class_column_name", default=None)
    parser.add_argument("--dropna_before_analysis", dest="dropna_before_analysis", action="store_true", default=None)
    parser.add_argument(
        "--no-dropna_before_analysis", dest="dropna_before_analysis", action="store_false", default=None
    )
    parser.add_argument(
        "--compute_class_distribution", dest="compute_class_distribution", action="store_true", default=None
    )
    parser.add_argument(
        "--no-compute_class_distribution", dest="compute_class_distribution", action="store_false", default=None
    )
    parser.add_argument(
        "--compute_feature_statistics", dest="compute_feature_statistics", action="store_true", default=None
    )
    parser.add_argument(
        "--no-compute_feature_statistics", dest="compute_feature_statistics", action="store_false", default=None
    )
    parser.add_argument("--round_decimals", dest="round_decimals", type=int, default=None)
    parser.add_argument(
        "--batch_threshold_gb", dest="batch_threshold_gb", type=float, default=None
    )  # Threshold in GB above which batched loading is activated
    parser.add_argument("--config", dest="config", default="config.yaml")
    parser.add_argument("--descriptor-memory-mb", type=int, help="Descriptor workspace budget in MiB (default 24576)")
    parser.add_argument(
        "--tsne-drop-empty-columns",
        action="store_true",
        default=None,
        help="When no rows survive, retry projections without entirely missing non-target columns",
    )
    parser.add_argument("--retry-skipped", action="store_true", default=None, help="Recheck skipped t-SNE samples")
    parser.add_argument("--dataset-tsne", action="store_true", default=None, help="Pool files by dataset for t-SNE")
    parser.add_argument("--no-dataset-tsne", dest="dataset_tsne", action="store_false", default=None)
    parser.add_argument(
        "--tsne-variability-percent",
        type=float,
        help="Minimum per-class variance agreement in percent (0, 100], default 95",
    )
    parser.add_argument("--tsne-max-samples", type=int, help="Maximum rows per embedding (default 2000000)")
    parser.add_argument("--tsne-max-iter", type=int, help="Maximum iterations per embedding (minimum 251)")
    parser.add_argument("--tsne-jobs", type=int, help="Worker count for t-SNE (default 1)")
    parser.add_argument("--tsne-heartbeat-seconds", type=int, help="Stage heartbeat interval (default 60 seconds)")
    add_oom_recovery_arguments(parser)
    args, _ = parser.parse_known_args(argv)  # Parse known args and discard unknown entries
    set_runtime_process_name(
        args.process_name, script_path=__file__
    )  # Apply the generated htop identity before configuration and logging initialization.
    delattr(args, "process_name")  # Keep the runtime-only option out of descriptor configuration overrides.
    return {k: v for k, v in vars(args).items() if v is not None}  # Return only non-None values as overrides


def get_config(file_path: str = "config.yaml", cli_args: dict | None = None) -> dict:
    """
    Load and merge configuration with precedence CLI > config.yaml > defaults.

    :param file_path: Path to the configuration YAML file (default: "config.yaml").
    :param cli_args: Dictionary of CLI arguments that were parsed (optional).
    :return: Merged configuration dictionary.
    """

    defaults = get_default_config()  # Load hard-coded default configuration
    file_conf = load_config_file(file_path)  # Load configuration from disk
    merged = deep_merge_dicts(defaults, file_conf)  # Deep-merge file config over defaults

    if cli_args:  # Apply CLI overrides when provided
        dd = merged.setdefault("dataset_descriptor", {})  # Access or create dataset_descriptor section
        for key in [
            *TSNE_DEFAULTS,
            "descriptor_memory_mb",
            "retry_skipped",
            "tsne_drop_empty_columns",
            "dataset_tsne",
            "low_memory",
            "include_preprocessing_metrics",
            "include_data_augmentation_info",
            "generate_table_image",
            "table_image_format",
            "csv_output_suffix",
            "class_column_name",
            "dropna_before_analysis",
            "compute_class_distribution",
            "compute_feature_statistics",
            "round_decimals",
            "batch_threshold_gb",
        ]:  # Iterate over keys that may be overridden by CLI
            if key in cli_args and cli_args[key] is not None:  # Verify the CLI arg key is present and non-None
                dd[key] = cli_args[key]  # Apply the CLI override for this key
        if "verbose" in cli_args and cli_args["verbose"] is not None:  # Verify verbose CLI arg is present and non-None
            merged.setdefault("execution", {})["verbose"] = cli_args[
                "verbose"
            ]  # Apply verbose CLI override to execution section
    return merged  # Return the fully merged configuration dictionary


def resolve_low_memory(cli_args: "argparse.Namespace", config: dict) -> bool:
    """
    Resolve the effective low_memory boolean using CLI overrides and config.

    Priority: CLI (if provided) -> config.dataset_descriptor.low_memory -> default

    :param cli_args: argparse.Namespace or dict of parsed CLI args (may be partial)
    :param config: merged configuration dict
    :return: final boolean for low_memory
    """

    try:  # Wrap full function logic to ensure production-safe monitoring and fallback to defaults on any error
        cli_val = None  # Initialize cli_val to None to detect if it was provided in CLI arguments
        if isinstance(
            cli_args, dict
        ):  # Support both argparse.Namespace and dict for CLI arguments to allow flexible calling contexts
            cli_val = cli_args.get(
                "low_memory", None
            )  # Attempt to get low_memory from dict, defaulting to None if not present
        else:  # Assume argparse.Namespace and attempt to get low_memory attribute, defaulting to None if not present
            cli_val = getattr(
                cli_args, "low_memory", None
            )  # Attempt to get low_memory from argparse.Namespace, defaulting to None if not present

        if cli_val is not None:  # If CLI provided a value (even if False), it takes precedence over config and defaults
            return bool(cli_val)  # Return the CLI value as boolean when it is explicitly provided, even if it is False

        if isinstance(config, dict):  # Verify config is a dictionary before accessing nested keys to avoid type errors
            return bool(
                config.get("dataset_descriptor", {}).get(
                    "low_memory", get_default_config().get("dataset_descriptor", {}).get("low_memory", True)
                )
            )  # Return the config value for low_memory if it exists, otherwise fallback to default config value

        return bool(
            get_default_config().get("dataset_descriptor", {}).get("low_memory", True)
        )  # Fallback to default config value when config is not a dict or does not contain the expected keys
    except Exception:  # Catch any exception during resolution to ensure production safety and fallback to defaults
        return bool(
            get_default_config().get("dataset_descriptor", {}).get("low_memory", True)
        )  # On any error during resolution, fallback to default config value for low_memory


def init_runtime(config: dict):
    """
    Initialize runtime artifacts (logger) based on provided config.

    :param config: The merged configuration dictionary.
    :return: A dictionary containing runtime artifacts and settings.
    """

    validate_config_structure(config)  # Validate required config keys before accessing them

    logs_dir = config.get("paths", {}).get("logs_dir", "./Logs")  # Resolve logs directory from config with default
    os.makedirs(logs_dir, exist_ok=True)  # Create logs directory if it does not exist
    logger = Logger(
        os.path.join(logs_dir, f"{Path(__file__).stem}.log"),
        clean=os.environ.get(AUTO_RESTART_ATTEMPT_ENV, "0") == "0",
        timestamp_timezone=SAO_PAULO_TIMEZONE_NAME,
    )  # Initialize a fresh logger for this run

    runtime = {
        "logger": logger,  # Logger instance for output redirection
        "verbose": bool(config.get("execution", {}).get("verbose", False)),  # Verbose flag from config
        "results_dir": os.path.join(
            ".", config.get("paths", {}).get("dataset_description_subdir", "Dataset_Description")
        ),  # Results output directory
        "results_filename_suffix": (
            config.get("dataset_descriptor", {}).get("csv_output_suffix", "_description")
        ),  # CSV output filename suffix
        "ignore_files": list(config.get("paths", {}).get("ignore_files", []) or []),  # Files to ignore during scanning
        "ignore_dirs": list(
            config.get("execution", {}).get("ignore_dirs", []) or []
        ),  # Directories to ignore during scanning
    }  # Assemble runtime dictionary with all required artifacts
    return runtime  # Return the fully assembled runtime dictionary


def log_config_sources(config: dict, cli_args: dict | None = None):
    """
    Log configuration values with their source (CLI/config/default).

    :param config: The merged configuration dictionary.
    :param cli_args: The dictionary of CLI arguments that were parsed (optional).
    :return: None.
    """

    dd = config.get("dataset_descriptor", {})  # Extract dataset_descriptor section from config for logging
    for k, v in dd.items():  # Iterate over each configuration key-value pair
        src = "config"  # Assume configuration file as the default source
        if cli_args and k in cli_args and cli_args[k] is not None:  # Verify if key was overridden via CLI
            src = "CLI"  # Mark source as CLI when overridden
        elif k not in (load_config_file().get("dataset_descriptor") or {}):  # Verify if key is absent from config file
            src = "default"  # Mark source as default when not present in config file
        print(
            f"{BackgroundColors.GREEN}[CONFIG] {BackgroundColors.CYAN}{k}{BackgroundColors.GREEN} ="
            f" {BackgroundColors.CYAN}{v}{BackgroundColors.GREEN} (source:"
            f" {BackgroundColors.CYAN}{src}{BackgroundColors.GREEN})"
        )  # Log configuration key and value with colored output


def validate_config_structure(config: dict):
    """
    Ensure required keys exist and have correct types for dataset_descriptor.

    :param config: The configuration dictionary to validate.
    :return: None, raises ValueError if validation fails.
    """

    if not isinstance(config, dict):  # Verify config is a dictionary before accessing keys
        raise ValueError("config must be a dictionary")  # Raise when config is not a dict
    dd = config.get("dataset_descriptor")  # Extract the dataset_descriptor section
    if not isinstance(dd, dict):  # Verify dataset_descriptor section is a mapping
        raise ValueError("config.dataset_descriptor must be a mapping")  # Raise when section is missing or invalid

    _tsne_options(config)
    for key in ("dataset_tsne", "retry_skipped", "tsne_drop_empty_columns"):
        if key in dd and type(dd[key]) is not bool:
            raise ValueError(f"dataset_descriptor.{key} must be boolean")
    for key in ("dataset_labels", "benign_labels"):
        mapping = dd.get(key, {})
        if not isinstance(mapping, dict):
            raise ValueError(f"dataset_descriptor.{key} must map dataset names to labels")
        for name, value in mapping.items():
            labels = value if key == "benign_labels" else [value]
            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(labels, list)
                or not labels
                or any(not isinstance(label, str) or not label.strip() for label in labels)
            ):
                raise ValueError(f"Invalid dataset_descriptor.{key} entry for {name!r}")
    budget = dd.get("descriptor_memory_mb", 24576)
    if type(budget) is not int or budget < 256:
        raise ValueError("dataset_descriptor.descriptor_memory_mb must be an integer >= 256")
    expected = {
        "include_preprocessing_metrics": bool,  # Boolean flag for preprocessing metrics
        "include_data_augmentation_info": bool,  # Boolean flag for augmentation info
        "generate_table_image": bool,  # Boolean flag for table image generation
        "table_image_format": str,  # String format for table images
        "csv_output_suffix": str,  # String suffix for CSV output files
        "class_column_name": str,  # String name of the class column
        "dropna_before_analysis": bool,  # Boolean flag for NaN dropping
        "compute_class_distribution": bool,  # Boolean flag for class distribution computation
        "compute_feature_statistics": bool,  # Boolean flag for feature statistics computation
        "round_decimals": int,  # Integer number of decimal places for rounding
    }  # Expected key-to-type mapping for validation

    for key, typ in expected.items():  # Iterate over required keys and their expected types
        if key not in dd:  # Verify required key is present in the section
            raise ValueError(f"Missing required config key: dataset_descriptor.{key}")  # Raise when key is absent
        if not isinstance(dd[key], typ):  # Verify the value has the correct type
            raise ValueError(
                f"Invalid type for dataset_descriptor.{key}: expected {typ.__name__}"
            )  # Raise on type mismatch

    if dd["round_decimals"] < 0:  # Verify round_decimals is non-negative
        raise ValueError("dataset_descriptor.round_decimals must be >= 0")  # Raise when value is negative

    if (
        "batch_threshold_gb" in dd and dd["batch_threshold_gb"] is not None
    ):  # Verify batch_threshold_gb type when explicitly provided
        if not isinstance(dd["batch_threshold_gb"], (int, float)):  # Verify batch_threshold_gb is numeric when present
            raise ValueError(
                "dataset_descriptor.batch_threshold_gb must be a float or None"
            )  # Raise on type mismatch for batch_threshold_gb
        if float(dd["batch_threshold_gb"]) <= 0.0:  # Verify batch_threshold_gb is positive when specified
            raise ValueError(
                "dataset_descriptor.batch_threshold_gb must be greater than 0.0 when specified"
            )  # Raise when threshold is non-positive


def verbose_output(true_string="", false_string=""):
    """
    Output a message based on whether verbose mode is enabled via environment variable.

    :param true_string: The string to be outputted if verbose mode is enabled.
    :param false_string: The string to be outputted if verbose mode is disabled.
    :return: None.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_flag = os.environ.get("DD_DESCRIPTOR_VERBOSE", "False").lower() in (
            "1",
            "true",
            "yes",
        )  # Resolve verbose flag from environment variable
        runtime_logging.emit_verbose(verbose_flag, true_string, false_string, print)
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
    config = {} if config is None else config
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


def collect_matching_files(
    input_dir,
    file_format=".csv",
    ignore_files: list | None = None,
    ignore_dirs: list | None = None,
    config: dict | None = None,
):
    """
    Recursively collect all files in the specified directory and subdirectories
    that match the given file format and are not in the ignore list.

    :param input_dir: Directory to search.
    :param file_format: File format to include (default: .csv).
    :param ignore_files: List of filenames to ignore.
    :param ignore_dirs: List of directory names to ignore.
    :param config: Optional configuration dictionary for ignore list resolution.
    :return: Sorted list of matching file paths.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Collecting all files with format"
            f" {BackgroundColors.CYAN}{file_format}{BackgroundColors.GREEN} in directory:"
            f" {BackgroundColors.CYAN}{input_dir}{Style.RESET_ALL}"
        )  # Output the verbose message

        cfg = config or get_default_config()
        rules = input_rules(cfg, ignore_files, ignore_dirs)
        unique_files = set(iter_csv_files(input_dir, rules, file_format))

        files_with_size = []  # Prepare list to hold (path, size) tuples for robust sorting
        for f in unique_files:  # Iterate files to resolve their sizes
            try:  # Attempt to get file size and handle any filesystem issues gracefully
                size = os.path.getsize(f)  # Get the file size in bytes for sorting by magnitude
            except Exception:  # If size retrieval fails for any file
                size = 0  # Fallback to zero size to avoid breaking the sort when file is inaccessible
            files_with_size.append((f, size))  # Store tuple of file path and its size for later sorting

        sorted_matching_files = [
            p for p, _ in sorted(files_with_size, key=lambda x: (-x[1], x[0]))
        ]  # Sort by size descending then by path for determinism

        return sorted_matching_files  # Return the list of matching files ordered from biggest to smallest by file size
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_headers_map(filepaths, low_memory=None):
    """
    Build a mapping of file path -> list of header columns.

    Attempts a lightweight header-only read (`pd.read_csv(..., nrows=0)`)
    and falls back to `load_dataset` if that fails.

    :param filepaths: Iterable of file paths
    :param low_memory: Retained for compatibility. Only headers are read.
    :return: dict mapping filepath -> list of column names
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Building headers map for provided file paths.{Style.RESET_ALL}"
        )  # Output the verbose message

        headers = {}  # Dictionary that will map each filepath to its list of columns
        for fp in filepaths:  # Iterate over all given file paths
            try:  # Try header-only read
                try:  # Attempt UTF-8 header read first to prefer standard encoding
                    df_headers = pd.read_csv(fp, nrows=0, encoding="utf-8")  # Read header with UTF-8 encoding
                except UnicodeDecodeError:  # Handle UTF-8 decode failures specifically
                    try:  # Attempt Latin-1 decoding as first fallback for legacy CSVs
                        df_headers = pd.read_csv(fp, nrows=0, encoding="latin1")  # Read header with Latin-1 encoding
                    except UnicodeDecodeError:  # Handle Latin-1 decode failures specifically
                        df_headers = pd.read_csv(
                            fp, nrows=0, encoding="cp1252"
                        )  # Read header with CP1252 encoding as final fallback
                df_headers.columns = (
                    df_headers.columns.str.strip()
                )  # Remove leading/trailing whitespace from column names
                cols = df_headers.columns.tolist()  # Get column list
            except Exception as error:
                if is_memory_exhaustion(error):
                    raise
                raise ValueError(f"Cannot read CSV header for {fp}") from error
            headers[fp] = cols  # Store the resolved column list for this file

        return headers  # Return filepath->headers mapping
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_common_features(headers_map):
    """
    Compute the intersection of headers across all files and determine
    whether all headers match exactly (ignoring case and surrounding whitespace).

    :param headers_map: dict mapping filepath -> list of column names
    :return: tuple (common_features_set, headers_match_all_bool)
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        try:  # Normalize all headers to lowercase and strip whitespace
            normalized_sets = [
                set(col.strip().lower() for col in v) for v in headers_map.values() if v
            ]  # List of normalized header sets
            if normalized_sets:  # If there are valid header sets
                common = set.intersection(*normalized_sets)  # Compute intersection across all files
            else:  # If no headers available
                common = set()  # Empty intersection
        except Exception:  # Catch unexpected failures
            common = set()  # Fallback to empty set

        unique_normalized_sets = {
            frozenset(col.strip().lower() for col in v) for v in headers_map.values() if v
        }  # Unique normalized header sets
        match_all = len(unique_normalized_sets) <= 1  # True if all header sets are identical

        return common, match_all  # Return shared features and match flag
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def _count_csv_rows_and_encoding(filepath: str) -> tuple[int, str]:
    """
    Count all CSV rows and establish the encoding before streaming any batches.

    :param filepath: Path to the CSV file to count rows in.
    :return: Total data rows excluding the header and the successfully decoded encoding.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        total = 0  # Initialize row counter for incremental accumulation
        encoding = "utf-8"

        try:  # Attempt chunked UTF-8 read for accurate row counting
            with pd.read_csv(
                filepath, encoding="utf-8", chunksize=10000, low_memory=False
            ) as reader:  # Close the parser even when decoding fails before exhaustion.
                for chunk in reader:
                    total += len(chunk)  # Accumulate row count from each chunk
                    del chunk  # Release each chunk immediately after counting to free memory
        except UnicodeDecodeError:  # Handle UTF-8 decode failures
            total = 0  # Reset counter before retrying with Latin-1 encoding
            encoding = "latin1"
            try:  # Attempt chunked Latin-1 read as first fallback encoding
                with pd.read_csv(filepath, encoding="latin1", chunksize=10000, low_memory=False) as reader:
                    for chunk in reader:
                        total += len(chunk)  # Accumulate row count from each chunk
                        del chunk  # Release each chunk immediately after counting to free memory
            except UnicodeDecodeError:  # Handle Latin-1 decode failures
                total = 0  # Reset counter before final encoding attempt
                encoding = "cp1252"
                with pd.read_csv(filepath, encoding="cp1252", chunksize=10000, low_memory=False) as reader:
                    for chunk in reader:
                        total += len(chunk)  # Accumulate row count from each chunk
                        del chunk  # Release each chunk immediately after counting to free memory

        gc.collect()  # Trigger garbage collection after counting loop to reclaim chunk memory
        return max(0, int(total)), encoding  # Publish a count only after the entire file decodes.
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def count_csv_rows(filepath: str) -> int:
    """Count CSV data rows using bounded chunks, propagating read failures.

    :param filepath: Path to the CSV file to count.
    :return: Total data rows excluding the header.
    """
    return _count_csv_rows_and_encoding(filepath)[0]


def get_file_size_gb(filepath: str) -> float:
    """
    Determine the size of a file in gigabytes.

    :param filepath: Path to the file to measure.
    :return: File size in gigabytes as a float, or 0.0 on failure.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        size_bytes = os.path.getsize(filepath)  # Retrieve raw file size in bytes from filesystem
        size_gb = float(size_bytes) / (1024.0**3)  # Convert bytes to gigabytes using binary prefix
        return size_gb  # Return file size as a float in gigabytes
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_batch_count(file_size_gb: float, threshold: float) -> int:
    """
    Compute the number of batches required based on file size and batch threshold.

    :param file_size_gb: File size in gigabytes.
    :param threshold: Batch threshold in gigabytes; each batch covers at most this many GB.
    :return: Number of batches as an integer, always at least 1.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if threshold <= 0.0:  # Verify threshold is positive to avoid division by zero
            return 1  # Return single batch when threshold is non-positive
        batches = int(
            math.ceil(float(file_size_gb) / float(threshold))
        )  # Compute ceiling of file size divided by threshold
        return max(1, batches)  # Ensure at least one batch is always returned
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def _read_csv_frames(filepath, encoding, low_memory, chunksize=None):
    """Retry inconsistent parser inference once, preserving emitted batch boundaries."""
    delivered = 0
    while True:
        with pd.read_csv(
            filepath, encoding=encoding, low_memory=low_memory, chunksize=chunksize, iterator=True
        ) as reader:
            # On retry, consume the same logical records, including quoted newlines.
            for _ in range(delivered):
                next(reader)
            while True:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", pd.errors.DtypeWarning)
                        frame = next(reader)
                except StopIteration:
                    return
                except pd.errors.DtypeWarning:
                    if not low_memory:
                        raise
                    low_memory = False
                    break
                delivered += 1
                yield frame
                del frame


def load_dataset_in_batches(filepath: str, num_batches: int, low_memory=None) -> "Iterator[pd.DataFrame]":
    """
    Stream a CSV dataset in row-based batches, yielding one DataFrame per batch.

    :param filepath: Path to the CSV file to load.
    :param num_batches: Number of batches to split the dataset into.
    :param low_memory: Whether to use low memory mode during reading (default: True).
    :return: Generator yielding one batch DataFrame at a time; yields nothing when the file is empty or unreadable.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        low_memory_resolved = (
            True if low_memory is None else bool(low_memory)
        )  # Normalize low_memory to boolean with default True

        total_rows, encoding = _count_csv_rows_and_encoding(filepath)  # Validate the entire encoding before yielding.

        if total_rows <= 0:  # Verify there are rows to process before computing chunk size
            verbose_output(
                f"{BackgroundColors.YELLOW}Batch stream: zero rows detected in {filepath}, no batches"
                f" yielded.{Style.RESET_ALL}"
            )  # Warn about empty file detection
            return  # Yield nothing when file has no processable rows

        chunksize = max(
            1, int(math.ceil(float(total_rows) / float(max(1, num_batches))))
        )  # Compute row-based chunksize ensuring at least 1 row per chunk

        print(
            f"{BackgroundColors.GREEN}[BATCH] Streaming"
            f" {BackgroundColors.CYAN}{os.path.basename(filepath)}{BackgroundColors.GREEN} in"
            f" {BackgroundColors.CYAN}{num_batches}{BackgroundColors.GREEN} batch(es) of"
            f" ~{BackgroundColors.CYAN}{chunksize}{BackgroundColors.GREEN} rows each.{Style.RESET_ALL}"
        )  # Log batch streaming parameters with file and chunk details

        if encoding == "latin1":
            encoding = "latin-1"  # Preserve the batch reader's existing spelling of the validated codec.
        with closing(_read_csv_frames(filepath, encoding, low_memory_resolved, chunksize)) as reader:
            for chunk in tqdm(
                reader,
                total=num_batches,
                desc=f"[BATCH] {os.path.basename(filepath)}",
                unit="batch",
            ):  # Iterate over CSV chunks with the fully validated source encoding
                chunk.columns = chunk.columns.str.strip()  # Remove leading/trailing whitespace from column names
                yield chunk  # Yield each batch DataFrame immediately without accumulation
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_dataset_loader(
    filepath: str, batch_threshold_gb, low_memory=None
) -> "pd.DataFrame | Iterator[pd.DataFrame] | None":
    """
    Decide whether to load a dataset fully or stream it in batches based on the configured threshold.

    :param filepath: Path to the CSV file to load.
    :param batch_threshold_gb: Threshold in gigabytes above which batch streaming is used, or None to always load
        normally.
    :param low_memory: Whether to use low memory mode during reading (default: True).
    :return: Full pandas DataFrame for small files, batch generator for large files, or None on failure.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if batch_threshold_gb is None:  # Preserve existing behavior exactly when no threshold is configured
            return load_dataset(filepath, low_memory)  # Use normal load when batch_threshold_gb is not set

        file_size_gb = get_file_size_gb(filepath)  # Determine file size in gigabytes for threshold comparison

        if file_size_gb <= float(batch_threshold_gb):  # Verify file fits within the configured threshold
            return load_dataset(filepath, low_memory)  # Load normally when file size does not exceed threshold

        num_batches = compute_batch_count(
            file_size_gb, float(batch_threshold_gb)
        )  # Compute number of batches from file size and threshold

        return load_dataset_in_batches(
            filepath, num_batches, low_memory
        )  # Return batch generator for files exceeding the threshold
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def aggregate_batch_dataset_info(batch_info_list: list, filepath: str) -> "dict | None":
    """
    Aggregate a list of per-batch dataset info dicts into a single combined info dict.

    :param batch_info_list: List of info dicts produced by get_dataset_file_info for each batch.
    :param filepath: Path to the original CSV file used for context in error reporting.
    :return: Aggregated info dict with summed row counts, merged class distributions, and combined label lists, or None
        when batch_info_list is empty.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if not batch_info_list:  # Verify that at least one batch result is available before aggregation
            return None  # Return None when no batch results were collected

        first = batch_info_list[0]  # Take the first batch as the base for schema-stable fields

        total_original_rows = sum(
            b.get("original_num_rows", 0) for b in batch_info_list
        )  # Sum original row counts across all batches
        total_rows_after_nan_removal = sum(
            b.get("rows_after_nan_removal", 0) for b in batch_info_list
        )  # Sum post-NaN-removal row counts across all batches
        total_removed_rows_nan = sum(
            b.get("removed_rows_nan", 0) for b in batch_info_list
        )  # Sum removed-by-NaN row counts across all batches
        total_rows_after_inf_removal = sum(
            b.get("rows_after_inf_removal", 0) for b in batch_info_list
        )  # Sum post-infinite-removal row counts across all batches
        total_removed_rows_inf = sum(
            b.get("removed_rows_inf", 0) for b in batch_info_list
        )  # Sum removed-by-infinite row counts across all batches
        total_rows_after_nan_inf_removal = sum(
            b.get("rows_after_nan_inf_removal", 0) for b in batch_info_list
        )  # Sum post-NaN+infinite-removal row counts across all batches
        total_removed_rows_nan_inf = sum(
            b.get("removed_rows_nan_inf", 0) for b in batch_info_list
        )  # Sum combined NaN+infinite removed row counts across all batches
        total_rows_after_preprocessing = sum(
            b.get("rows_after_preprocessing", 0) for b in batch_info_list
        )  # Sum post-preprocessing row counts across all batches

        removed_rows_nan_proportion = (
            round(total_removed_rows_nan / float(total_original_rows), 6) if total_original_rows > 0 else 0.0
        )  # Recompute NaN removal proportion from aggregated totals
        removed_rows_nan_inf_proportion = (
            round(total_removed_rows_nan_inf / float(total_original_rows), 6) if total_original_rows > 0 else 0.0
        )  # Recompute NaN+infinite removal proportion from aggregated totals

        original_num_features = first.get(
            "original_num_features", 0
        )  # Use first batch feature count as schema is consistent across batches
        features_after_preprocessing = first.get(
            "features_after_preprocessing", 0
        )  # Use first batch post-preprocessing feature count
        features_after_zero_variance_removal = first.get(
            "features_after_zero_variance_removal", 0
        )  # Use first batch zero-variance-removal feature count
        removed_zero_variance_features = first.get(
            "removed_zero_variance_features", 0
        )  # Use first batch zero-variance removed feature count
        removed_zero_variance_features_proportion = first.get(
            "removed_zero_variance_features_proportion", 0.0
        )  # Use first batch zero-variance removal proportion
        dropped_non_informative_features = first.get(
            "dropped_non_informative_features", 0
        )  # Use first batch non-informative dropped feature count
        dropped_non_informative_features_proportion = first.get(
            "dropped_non_informative_features_proportion", 0.0
        )  # Use first batch non-informative dropped feature proportion
        features_transformed_for_experiment = first.get(
            "features_transformed_for_experiment", 0
        )  # Use first batch transformed feature count
        features_transformed_for_experiment_proportion = first.get(
            "features_transformed_for_experiment_proportion", 0.0
        )  # Use first batch transformed feature proportion
        features_cast_to_float64_int64 = first.get(
            "features_cast_to_float64_int64", 0
        )  # Use first batch cast-to-float64/int64 feature count
        features_encoded_categorical = first.get(
            "features_encoded_categorical", 0
        )  # Use first batch encoded categorical feature count

        merged_raw_class_counts: dict[Any, int] = (
            {}
        )  # Initialize accumulator for raw per-class counts across all batches
        for batch_info in batch_info_list:  # Iterate over all per-batch info dicts to accumulate class counts
            for cls, cnt in batch_info.get(
                "_raw_class_counts", {}
            ).items():  # Iterate over per-class raw counts from this batch
                merged_raw_class_counts[cls] = merged_raw_class_counts.get(cls, 0) + int(
                    cnt
                )  # Accumulate raw count for this class

        merged_labels_set = set()  # Initialize set for merged unique labels across all batches
        for batch_info in batch_info_list:  # Iterate over all per-batch info dicts to union label sets
            merged_labels_set.update(batch_info.get("_raw_labels_list", []))  # Union label sets from all batches
        merged_labels_sorted = sorted(
            merged_labels_set, key=lambda x: str(x)
        )  # Sort merged labels deterministically by string representation

        labels_list_str = format_labels_list(merged_labels_sorted)  # Format merged labels list into stable CSV string
        num_labels = len(merged_labels_sorted)  # Compute total count of distinct labels across all batches

        merged_class_series = (
            pd.Series(merged_raw_class_counts, dtype=int) if merged_raw_class_counts else pd.Series(dtype=int)
        )  # Build pandas Series from aggregated raw class counts for distribution formatting
        merged_class_series = merged_class_series.sort_values(
            ascending=False
        )  # Sort classes by count descending for consistent output order
        classes_str = (
            ", ".join(str(k) for k in merged_class_series.index.tolist()) if not merged_class_series.empty else ""
        )  # Build comma-separated classes string from sorted index
        class_dist_str = (
            build_class_distribution_string(merged_class_series) if not merged_class_series.empty else ""
        )  # Build formatted class distribution string from aggregated counts

        merged_missing: dict[str, int] = (
            {}
        )  # Initialize accumulator for per-column missing value counts across all batches
        for batch_info in batch_info_list:  # Iterate over all per-batch info dicts to accumulate missing counts
            for col, cnt in batch_info.get(
                "_raw_missing_count_by_col", {}
            ).items():  # Iterate over per-column missing counts from this batch
                merged_missing[col] = merged_missing.get(col, 0) + int(cnt)  # Accumulate missing count for this column
        missing_summary = (  # Build missing values summary string from aggregated per-column counts
            ", ".join(f"{col} ({cnt})" for col, cnt in merged_missing.items() if cnt > 0)
            if any(v > 0 for v in merged_missing.values())
            else "None"
        )  # Produce "None" when no missing values are present across all batches

        result = {  # Assemble the aggregated dataset info dict from all accumulated batch metrics
            "Dataset Name": first.get("Dataset Name"),  # Carry dataset name from first batch
            "Size (GB)": first.get("Size (GB)"),  # Carry file size from first batch
            "Number of Samples": (
                f"{total_rows_after_preprocessing:,}"
            ),  # Total samples as aggregated post-preprocessing row count
            "Number of Features": f"{features_after_preprocessing:,}",  # Feature count consistent across batches
            "Number of Labels": f"{num_labels:,}",  # Total distinct labels merged across all batches
            "Labels List": labels_list_str,  # Merged labels formatted as stable CSV string
            "original_num_rows": total_original_rows,  # Total original rows summed across all batches
            "rows_after_nan_removal": (
                total_rows_after_nan_removal
            ),  # Total rows after NaN removal summed across all batches
            "removed_rows_nan": total_removed_rows_nan,  # Total rows removed by NaN filtering summed across all batches
            "removed_rows_nan_proportion": (
                removed_rows_nan_proportion
            ),  # Recomputed NaN removal proportion from aggregated totals
            "rows_after_inf_removal": (
                total_rows_after_inf_removal
            ),  # Total rows after infinite removal summed across all batches
            "removed_rows_inf": (
                total_removed_rows_inf
            ),  # Total rows removed by infinite filtering summed across all batches
            "rows_after_nan_inf_removal": (
                total_rows_after_nan_inf_removal
            ),  # Total rows after NaN+infinite removal summed across all batches
            "removed_rows_nan_inf": (
                total_removed_rows_nan_inf
            ),  # Total rows removed by combined NaN+infinite filtering summed across all batches
            "removed_rows_nan_inf_proportion": (
                removed_rows_nan_inf_proportion
            ),  # Recomputed NaN+infinite removal proportion from aggregated totals
            "rows_after_preprocessing": (
                total_rows_after_preprocessing
            ),  # Total rows after preprocessing summed across all batches
            "original_num_features": (
                original_num_features
            ),  # Original feature count from first batch as schema is stable
            "features_after_zero_variance_removal": (
                features_after_zero_variance_removal
            ),  # Post-zero-variance-removal feature count from first batch
            "removed_zero_variance_features": (
                removed_zero_variance_features
            ),  # Zero-variance removed feature count from first batch
            "removed_zero_variance_features_proportion": (
                removed_zero_variance_features_proportion
            ),  # Zero-variance removal proportion from first batch
            "features_after_preprocessing": (
                features_after_preprocessing
            ),  # Post-preprocessing feature count from first batch
            "dropped_non_informative_features": (
                dropped_non_informative_features
            ),  # Non-informative dropped feature count from first batch
            "dropped_non_informative_features_proportion": (
                dropped_non_informative_features_proportion
            ),  # Non-informative dropped feature proportion from first batch
            "features_transformed_for_experiment": (
                features_transformed_for_experiment
            ),  # Transformed feature count from first batch
            "features_transformed_for_experiment_proportion": (
                features_transformed_for_experiment_proportion
            ),  # Transformed feature proportion from first batch
            "features_cast_to_float64_int64": (
                features_cast_to_float64_int64
            ),  # Cast-to-float64/int64 feature count from first batch
            "features_encoded_categorical": (
                features_encoded_categorical
            ),  # Encoded categorical feature count from first batch
            "preprocessing_metrics": first.get("preprocessing_metrics"),  # Preprocessing step metrics from first batch
            "Feature Types": first.get("Feature Types"),  # Feature type summary from first batch as schema is stable
            "Categorical Features (object/string)": first.get(
                "Categorical Features (object/string)"
            ),  # Categorical feature names from first batch
            "Missing Values": missing_summary,  # Missing values summary aggregated across all batches
            "Classes": classes_str,  # Classes string rebuilt from aggregated class counts
            "Class Distribution": class_dist_str,  # Class distribution string rebuilt from aggregated counts
            "data_augmentation_samples": int(
                first.get("data_augmentation_samples", 0)
            ),  # Augmented sample count from first batch as it is file-level not batch-level
        }  # Aggregated info dict fully assembled

        return result  # Return the combined result dict to the caller
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def process_batches_and_aggregate(dataset_result, filepath, low_memory, total_batches: Optional[int] = None) -> tuple:
    """
    Process a batch generator, accumulate per-batch metadata, aggregate, and clean up.

    :param dataset_result: Generator yielding one batch DataFrame at a time.
    :param filepath: Path to the CSV file being processed.
    :param low_memory: Boolean flag for memory optimization in get_dataset_file_info.
    :param total_batches: Total number of batches for progress display in extraction log messages.
    :return: Tuple (info, df_for_enrich) where info is the aggregated metadata dict and df_for_enrich is always None.
    """

    batch_info_list = []  # Initialize accumulator for per-batch metadata dicts

    for current_batch, batch_df in enumerate(
        dataset_result, start=1
    ):  # Enumerate batches to provide batch index for logging
        batch_info = get_dataset_file_info(
            filepath, df=batch_df, low_memory=low_memory, current_batch=current_batch, total_batches=total_batches
        )  # Extract metadata and pass batch index and total batch count for full progress display
        if batch_info is not None:  # Accumulate only valid per-batch results
            batch_info_list.append(batch_info)  # Append batch metadata dict to accumulator
        del batch_df  # Immediately discard batch DataFrame to release memory
        gc.collect()  # Force garbage collection after each batch discard

    info = (
        aggregate_batch_dataset_info(batch_info_list, filepath) if batch_info_list else None
    )  # Aggregate per-batch metadata into a single combined info dict

    del batch_info_list  # Release accumulated metadata list after aggregation
    gc.collect()  # Force garbage collection after releasing accumulated batch metadata

    df_for_enrich = None  # No single DataFrame available in batch mode for t-SNE enrichment

    return info, df_for_enrich  # Return aggregated info and None for downstream compatibility


def load_dataset(filepath, low_memory=None):
    """
    Loads a dataset from a CSV file.

    :param filepath: Path to the CSV file
    :param low_memory: Whether to use low memory mode (default: True)
    :return: Pandas DataFrame
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        low_memory = True if low_memory is None else bool(low_memory)  # Default to True if low_memory is not provided

        try:  # Try to load the dataset
            for encoding in ("utf-8", "latin1", "cp1252"):
                try:
                    with closing(_read_csv_frames(filepath, encoding, low_memory)) as frames:
                        df = next(frames)
                    break
                except UnicodeDecodeError:
                    if encoding == "cp1252":
                        raise
            df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names

            return df  # Return the DataFrame
        except Warning:  # Respect callers that explicitly escalate parser diagnostics to errors.
            raise
        except Exception as e:  # If an error occurs
            print(f"{BackgroundColors.RED}Error loading {BackgroundColors.GREEN}{filepath}: {e}{Style.RESET_ALL}")
            return None  # Return None if an error occurs
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def sanitize_feature_names(columns):
    r"""
    Sanitize column names by removing special JSON characters that LightGBM doesn't support.
    Replaces: { } [ ] : , " \ with underscores.

    :param columns: pandas Index or list of column names
    :return: list of sanitized column names
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return feature_names.sanitize_feature_names(columns)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def finalize_multiprocessing_resources() -> None:
    """
    Finalize multiprocessing children and tracked shared resources.

    :return: None.
    """

    try:  # Wrap function body to preserve exception-handling conventions
        try:  # Iterate active children to avoid orphan processes at interpreter shutdown
            for child in mp.active_children():  # Traverse active multiprocessing child processes
                try:  # Join quickly when a child is already exiting
                    child.join(timeout=0.2)  # Wait briefly for graceful child completion
                except Exception:  # Ignore join failures to preserve best-effort semantics
                    pass  # Continue with remaining children when join fails

                if child.is_alive():  # Determine if child remained alive after short grace period
                    try:  # Attempt forced termination when child does not exit naturally
                        child.terminate()  # Terminate child process to avoid orphan resources
                    except Exception:  # Ignore terminate failures to continue cleanup attempts
                        pass  # Continue cleanup even when termination raises
                    try:  # Attempt final join after termination request
                        child.join(timeout=0.5)  # Wait briefly for terminated child to finalize
                    except Exception:  # Ignore final join failures to preserve best-effort semantics
                        pass  # Continue cleanup sequence
        except Exception:  # Ignore failures while enumerating or joining children
            pass  # Continue with shared-resource tracker cleanup path

        gc.collect()  # Trigger garbage collection after resource finalization attempts
    except Exception as e:  # Catch outer exceptions to preserve module-wide telemetry behavior
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def configure_multiprocessing_startup() -> None:
    """
    Configure multiprocessing startup behavior for safe macOS process semantics.

    :return: None.
    """

    try:  # Wrap startup configuration with module-consistent error handling
        mp.set_start_method(
            "spawn", force=True
        )  # Force spawn context to prevent macOS fork-related semaphore lifecycle conflicts
    except RuntimeError:  # Ignore context configuration errors when method is already fixed in this process
        pass  # Preserve startup flow when start method cannot be changed
    except Exception as e:  # Capture unexpected failures and keep telemetry behavior consistent
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def preprocess_dataframe(df, remove_zero_variance=True):
    """
    Preprocess a DataFrame by removing rows with NaN or infinite values and
    dropping zero-variance numeric features.

    :param df: pandas DataFrame to preprocess
    :param remove_zero_variance: whether to drop numeric columns with zero variance
    :return: cleaned DataFrame
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if remove_zero_variance:  # If remove_zero_variance is set to True
            verbose_output(
                f"{BackgroundColors.GREEN}Preprocessing DataFrame: "  # Verify intent message
                f"{BackgroundColors.CYAN}normalizing and sanitizing column names, removing NaN rows, removing infinite"
                " rows, and dropping zero-variance numeric features"
                f"{BackgroundColors.GREEN}.{Style.RESET_ALL}"
            )  # Emit verbose message when zero-variance removal is requested
        else:  # If remove_zero_variance is set to False
            verbose_output(
                f"{BackgroundColors.GREEN}Preprocessing DataFrame: "  # Verify intent message
                f"{BackgroundColors.CYAN}normalizing and sanitizing column names, removing NaN rows, and removing"
                " infinite rows"
                f"{BackgroundColors.GREEN}.{Style.RESET_ALL}"
            )  # Emit verbose message when zero-variance removal is not requested

        if df is None:  # If the DataFrame is None
            return df  # Return None when no DataFrame provided

        df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names

        df.columns = sanitize_feature_names(df.columns)  # Sanitize column names to remove special characters

        original_row_count = int(len(df))  # Record original row count for metric computations
        original_feature_count = (
            int(df.shape[1]) if hasattr(df, "shape") else 0
        )  # Record original feature count for metric computations
        preprocessing_metrics: dict[Any, Any] = {
            "nan_removal": {},
            "infinite_removal": {},
            "nan_inf": {},
            "zero_variance": {},
            "final": {},
        }  # Initialize structured per-step metrics container

        rows_before_nan_removal = int(len(df))  # Capture row count before NaN/null filtering step
        missing_mask = df.isna().any(axis=1)  # Identify rows that contain any NaN/null values
        df_no_nan = df.loc[~missing_mask]  # Remove rows that contain NaN/null values
        rows_after_nan_removal = int(len(df_no_nan))  # Capture row count after NaN/null filtering step
        removed_rows_nan = int(
            rows_before_nan_removal - rows_after_nan_removal
        )  # Compute rows removed by NaN/null filtering step
        if rows_before_nan_removal > 0:  # Guard division by zero for NaN/null removed-row proportion
            removed_rows_nan_proportion = round(
                float(removed_rows_nan) / float(rows_before_nan_removal), 6
            )  # Compute NaN/null removed-row proportion
        else:  # Handle empty datasets before NaN/null filtering
            removed_rows_nan_proportion = 0.0  # Set NaN/null removed-row proportion to zero
        preprocessing_metrics["nan_removal"] = {
            "rows_before_step": rows_before_nan_removal,
            "rows_after_step": rows_after_nan_removal,
            "removed_rows_step": removed_rows_nan,
            "removed_rows_step_proportion": removed_rows_nan_proportion,
        }  # Store isolated NaN/null step metrics

        rows_before_inf_removal = int(len(df_no_nan))  # Capture row count before infinite-value filtering step
        numeric_cols = df_no_nan.select_dtypes(
            include=["number"]
        ).columns  # Identify numeric columns to detect infinite values
        if len(numeric_cols) > 0:  # Only compute infinite masks when numeric columns exist
            inf_mask = (
                df_no_nan[numeric_cols].isin([np.inf, -np.inf]).any(axis=1)
            )  # Identify rows with any +/-inf in numeric columns
        else:  # When no numeric columns exist
            inf_mask = pd.Series([False] * len(df_no_nan), index=df_no_nan.index)  # Create false mask to avoid errors
        df_no_inf = df_no_nan.loc[~inf_mask]  # Remove rows that contain infinite values in numeric columns
        # Release NaN-filtered intermediate DataFrame to reduce memory footprint after infinite-value filtering is
        # applied
        del df_no_nan
        rows_after_inf_removal = int(len(df_no_inf))  # Capture row count after infinite-value filtering step
        removed_rows_inf = int(
            rows_before_inf_removal - rows_after_inf_removal
        )  # Compute rows removed by infinite-value filtering step
        if rows_before_inf_removal > 0:  # Guard division by zero for infinite-value removed-row proportion
            removed_rows_inf_proportion = round(
                float(removed_rows_inf) / float(rows_before_inf_removal), 6
            )  # Compute infinite-value removed-row proportion
        else:  # Handle empty datasets before infinite-value filtering
            removed_rows_inf_proportion = 0.0  # Set infinite-value removed-row proportion to zero
        preprocessing_metrics["infinite_removal"] = {
            "rows_before_step": rows_before_inf_removal,
            "rows_after_step": rows_after_inf_removal,
            "removed_rows_step": removed_rows_inf,
            "removed_rows_step_proportion": removed_rows_inf_proportion,
        }  # Store isolated infinite-value step metrics

        removed_rows_nan_inf = int(
            original_row_count - rows_after_inf_removal
        )  # Compute rows removed by NaN+infinite filtering sequence
        if original_row_count > 0:  # Guard division by zero for NaN+infinite removed-row proportion
            removed_rows_nan_inf_proportion = round(
                float(removed_rows_nan_inf) / float(original_row_count), 6
            )  # Compute NaN+infinite removed-row proportion
        else:  # Handle empty original datasets
            removed_rows_nan_inf_proportion = 0.0  # Set NaN+infinite removed-row proportion to zero
        preprocessing_metrics["nan_inf"] = {
            "rows_before_step": original_row_count,
            "rows_after_step": rows_after_inf_removal,
            "removed_rows_step": removed_rows_nan_inf,
            "removed_rows_step_proportion": removed_rows_nan_inf_proportion,
        }  # Store aggregated NaN+infinite step metrics

        df_clean = df_no_inf.replace([np.nan], np.nan)  # Ensure canonical NaN representation after removal steps
        # Release infinite-filtered intermediate DataFrame to reduce memory footprint after NaN normalization is applied
        del df_no_inf
        features_before_zero_variance = (
            int(df_clean.shape[1]) if hasattr(df_clean, "shape") else 0
        )  # Capture feature count before zero-variance removal
        features_after_zero_variance = (
            features_before_zero_variance  # Initialize feature count after zero-variance removal
        )
        removed_zero_variance_features = 0  # Initialize removed zero-variance feature counter

        if remove_zero_variance:  # If zero-variance removal is requested
            numeric_cols_post = df_clean.select_dtypes(
                include=["number"]
            ).columns  # Identify numeric columns for variance computation
            if len(numeric_cols_post) > 0:  # Only compute variances when numeric columns exist
                variances = df_clean[numeric_cols_post].var(axis=0, ddof=0)  # Calculate variances for numeric columns
                zero_var_cols = variances[variances == 0].index.tolist()  # Collect column names with zero variance
                if zero_var_cols:  # If there are zero-variance columns found
                    df_clean = df_clean.drop(columns=zero_var_cols)  # Drop the zero-variance columns from DataFrame
        features_after_zero_variance = (
            int(df_clean.shape[1]) if hasattr(df_clean, "shape") else 0
        )  # Capture feature count after zero-variance removal step
        removed_zero_variance_features = int(
            features_before_zero_variance - features_after_zero_variance
        )  # Compute removed zero-variance feature count
        removed_zero_variance_features = (
            removed_zero_variance_features if removed_zero_variance_features >= 0 else 0
        )  # Clamp negative removed feature count to zero
        if features_before_zero_variance > 0:  # Guard division by zero for zero-variance removed-feature proportion
            removed_zero_variance_features_proportion = round(
                float(removed_zero_variance_features) / float(features_before_zero_variance), 6
            )  # Compute zero-variance removed-feature proportion
        else:  # Handle empty feature spaces before zero-variance removal
            removed_zero_variance_features_proportion = 0.0  # Set zero-variance removed-feature proportion to zero
        preprocessing_metrics["zero_variance"] = {
            "features_before_step": features_before_zero_variance,
            "features_after_step": features_after_zero_variance,
            "removed_features_step": removed_zero_variance_features,
            "removed_features_step_proportion": removed_zero_variance_features_proportion,
        }  # Store isolated zero-variance feature step metrics

        rows_after_preprocessing = int(len(df_clean))  # Capture final row count after preprocessing pipeline
        removed_rows_total = int(
            original_row_count - rows_after_preprocessing
        )  # Compute total removed rows across preprocessing pipeline
        removed_rows_total = (
            removed_rows_total if removed_rows_total >= 0 else 0
        )  # Clamp negative total removed rows to zero
        if original_row_count > 0:  # Guard division by zero for total removed-row proportion
            removed_rows_total_proportion = round(
                float(removed_rows_total) / float(original_row_count), 6
            )  # Compute total removed-row proportion
        else:  # Handle empty original datasets
            removed_rows_total_proportion = 0.0  # Set total removed-row proportion to zero
        preprocessing_metrics["final"] = {
            "rows_before_step": original_row_count,
            "rows_after_step": rows_after_preprocessing,
            "removed_rows_step": removed_rows_total,
            "removed_rows_step_proportion": removed_rows_total_proportion,
            "features_before_step": original_feature_count,
            "features_after_step": int(df_clean.shape[1]) if hasattr(df_clean, "shape") else 0,
        }  # Store final aggregated preprocessing metrics
        df_clean.attrs["preprocessing_metrics"] = (
            preprocessing_metrics  # Attach structured preprocessing metrics to DataFrame metadata
        )

        return df_clean  # Return the cleaned DataFrame after sequential preprocessing
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def detect_label_column(columns):
    """
    Try to guess the label column based on common naming conventions.

    :param columns: List of column names
    :return: The name of the label column if found, else None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        candidates = [
            "label",
            "class",
            "target",
            "y",
            "category",
        ]  # Common label column names to verify for exact matches

        return label_detection.detect_label(columns, candidates, missing="")
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def summarize_features(df):
    """
    Summarizes number of samples, features, and feature types.
    Ensures the sum of feature types matches the number of columns.

    :param df: pandas DataFrame
    :return: Tuple containing:
             n_samples, n_features, n_numeric, n_int, n_categorical, n_other, categorical columns string
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        n_samples, n_features = df.shape  # Get number of samples and features
        dtypes = df.dtypes  # Get data types of each column

        n_numeric = dtypes[dtypes == "float64"].count()  # Count float64 types
        n_int = dtypes[dtypes == "int64"].count() + dtypes[dtypes == "Int64"].count()  # Count int64 and Int64 types
        n_categorical = dtypes[dtypes.isin(["object", "category", "bool", "string"])].count()  # Count categorical types

        n_other = n_features - (n_numeric + n_int + n_categorical)  # Anything else goes to "other"

        categorical_cols = df.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()  # List of categorical columns
        categorical_cols_str = (
            ", ".join(categorical_cols) if categorical_cols else "None"
        )  # Create string of categorical columns or "None"

        return (
            n_samples,
            n_features,
            n_numeric,
            n_int,
            n_categorical,
            n_other,
            categorical_cols_str,
        )  # Return the summary values
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def summarize_missing_values(df):
    """
    Summarizes missing values for the dataset.

    :param df: The pandas DataFrame
    :return: Summary string of missing values
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        missing_vals = df.isnull().sum()  # Get count of missing values per column
        missing_summary = (
            ", ".join([f"{col} ({cnt})" for col, cnt in missing_vals.items() if cnt > 0])
            if missing_vals.sum() > 0
            else "None"
        )  # Create summary string or "None"

        return missing_summary  # Return the missing values summary
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def summarize_classes(df, label_col):
    """
    Summarizes classes and class distributions if a label column exists.

    :param df: The pandas DataFrame
    :param label_col: The name of the label column
    :return: Tuple containing string of classes and class distribution summary
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if label_col and label_col in df.columns:  # If a label column exists
            classes = df[label_col].unique()  # Get unique classes
            classes_str = ", ".join(map(str, classes))  # Create string of classes
            class_counts = df[label_col].value_counts()  # Get counts of each class
            total = class_counts.sum()  # Total number of samples
            class_dist_list = [
                f"{cls}: {cnt} ({cnt/total*100:.2f}%)" for cls, cnt in class_counts.items()
            ]  # Create class distribution list
            class_dist_str = ", ".join(class_dist_list)  # Create class distribution string
            return classes_str, class_dist_str  # Return the classes and class distribution

        return "None", "None"  # Return "None" if no label column
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def extract_labels_info(df: pd.DataFrame) -> tuple:  # Define function to extract label info with type hints
    """
    Extract number of unique labels and label list.

    :param df: pandas DataFrame containing potential label column.
    :return: Tuple of (num_labels, labels_list).
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        label_col = detect_label_column(df.columns)  # Detect potential label column using existing heuristic
        if label_col and label_col in df.columns:  # If label column exists in the DataFrame
            labels = df[label_col].dropna().unique().tolist()  # Extract unique non-NaN labels preserving types
            labels_sorted = sorted(
                labels, key=lambda x: str(x)
            )  # Sort labels deterministically by string representation
            return int(len(labels_sorted)), labels_sorted  # Return integer count and sorted list of labels
        return 0, []  # Return zero and empty list when no label column is detected
    except Exception as e:  # Catch any exception to preserve existing telemetry behavior
        print(str(e))  # Print exception to terminal for visibility
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception via Telegram hook for monitoring
        raise  # Re-raise exception to maintain original semantics


def format_labels_list(labels_list: list) -> str:  # Define function to format labels list into stable CSV string
    """
    Format labels list into stable CSV string.

    :param labels_list: List of labels to format.
    :return: String representation suitable for CSV.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if not labels_list:  # If the provided labels list is empty
            return "[]"  # Return empty list representation for CSV
        escaped = ", ".join(
            repr(x) for x in labels_list
        )  # Create comma-separated repr string to preserve types and quoting
        return f"[{escaped}]"  # Return bracketed representation suitable for CSV ingestion
    except Exception as e:  # Catch any exception to preserve existing telemetry behavior
        print(str(e))  # Print exception to terminal for visibility
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception via Telegram hook for monitoring
        raise  # Re-raise exception to maintain original semantics


def coerce_numeric_columns(df):
    """
    Try to extract numeric columns from `df`. If no numeric columns are
    present, attempt to coerce object/string columns to numeric values.

    :param df: pandas DataFrame
    :return: DataFrame with numeric columns (may be empty)
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Extracting or coercing numeric columns from the DataFrame.{Style.RESET_ALL}"
        )  # Output the verbose message

        numeric_df = df.select_dtypes(
            include=["number"]
            # Select numeric columns from the DataFrame; select_dtypes returns a new object so an explicit copy is not
            # needed
        )
        if numeric_df.empty:  # If there are no numeric columns found
            obj_cols = df.select_dtypes(
                include=["object", "string"]
            ).columns.tolist()  # List object/string columns as candidates
            for c in obj_cols:  # Iterate over candidate object/string columns
                coerced = cast(
                    pd.Series, pd.to_numeric(df[c], errors="coerce")
                )  # Attempt to coerce the column to numeric, invalid -> NaN
                if int(cast(Any, coerced.notna().sum())) > 0:  # If coercion produced any non-NaN values
                    numeric_df[c] = coerced  # Add the coerced column to the numeric DataFrame

        return numeric_df  # Return the numeric-only DataFrame (may be empty)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def fill_replace_and_drop(numeric_df):
    """
    Replace infinities, drop all-NaN columns, and fill remaining NaNs with
    the column median (or 0 when median is NaN).

    :param numeric_df: DataFrame with numeric columns
    :return: cleaned DataFrame (may be empty)
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Replacing {BackgroundColors.CYAN}infinities, dropping all-NaN columns, and"
            f" filling NaNs{BackgroundColors.GREEN} with column medians.{Style.RESET_ALL}"
        )  # Output the verbose message

        numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)  # Replace +/-infinity with NaN
        numeric_df = numeric_df.loc[:, numeric_df.notna().any(axis=0)]  # Drop columns that are entirely NaN
        if numeric_df.shape[1] == 0:  # If no columns remain after dropping
            return numeric_df  # Return the (empty) DataFrame

        for col in numeric_df.columns:  # Iterate over numeric columns
            med = numeric_df[col].median()  # Compute column median
            numeric_df[col] = numeric_df[col].fillna(0 if pd.isna(med) else med)  # Fill NaNs with median or 0

        return numeric_df  # Return cleaned numeric DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def proportional_alloc(counts, max_samples):
    """
    Compute a proportional allocation across classes by largest remainder.

    This function computes a proportional distribution of `max_samples` across
    classes according to their relative counts. It floors fractional values
    to integers and then distributes leftover units by descending fractional
    remainder to ensure the total sums to `max_samples` (subject to class
    availability caps).

    :param counts: pandas Series with per-class counts
    :param max_samples: total maximum samples to allocate
    :return: dict mapping class -> final allocation
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        total_local = int(counts.sum())  # Total samples available across classes
        float_alloc_local = {
            c: max_samples * int(counts[c]) / total_local for c in counts.index
        }  # Fractional proportional allocation
        base_alloc_local = {c: int(float_alloc_local[c]) for c in counts.index}  # Base integer allocation
        assigned_local = sum(base_alloc_local.values())  # Sum of base allocations
        leftover_local = max_samples - assigned_local  # Leftover to distribute due to flooring
        remainders_local = sorted(
            counts.index, key=lambda c: (float_alloc_local[c] - base_alloc_local[c]), reverse=True
        )  # Order by fractional remainder

        for c in remainders_local:  # Distribute leftover one-by-one
            if leftover_local <= 0:  # Stop when leftover exhausted
                break  # Exit loop
            if base_alloc_local[c] < int(counts[c]):  # Only increase if class has remaining samples
                base_alloc_local[c] += 1  # Increment base allocation
                leftover_local -= 1  # Decrement leftover

        final_alloc_local = {
            c: min(int(counts[c]), base_alloc_local[c]) for c in counts.index
        }  # Cap by class availability

        return final_alloc_local  # Return proportional allocations
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def prepare_numeric_dataset(filepath, low_memory=None, sample_size=5000, random_state=42, sampling=None):
    """
    Load CSV dataset, clean it, extract numeric features, optionally downsample,
    and return numeric DataFrame and labels.

    :param filepath: path to CSV file
    :param low_memory: whether to use low-memory mode when loading CSV
    :param sample_size: initial sampling target
    :param random_state: random seed for reproducibility
    :return: tuple (numeric_df, labels) or (None, None) on failure
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        df = load_dataset(filepath, low_memory=low_memory)  # Load CSV into DataFrame
        if df is None:  # If loading failed
            return None, None  # Abort

        return prepare_numeric_dataset_from_df(df, sample_size, random_state, sampling)
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def prepare_numeric_dataset_from_df(df, sample_size=5000, random_state=42, sampling=None):
    """
    Prepare numeric DataFrame and labels from an already-loaded DataFrame.

    :param df: Pandas DataFrame to prepare numeric features from.
    :param sample_size: Initial sampling target.
    :param random_state: Random seed for reproducible downsampling.
    :return: Tuple of (numeric_df, labels) or (None, None) on failure.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if df is None:  # Verify that a valid DataFrame was provided
            return None, None  # Abort when no DataFrame is available

        cleaned = preprocess_dataframe(
            df, remove_zero_variance=False
        )  # Apply basic cleaning without removing zero-variance columns
        if cleaned is None:  # Verify preprocessing did not fail
            return None, None  # Abort if preprocessing produced no valid output

        requested = (sampling or {}).get("requested_label", "Label")
        label_col = next((c for c in cleaned.columns if str(c).casefold() == requested.casefold()), None)
        if label_col is None and requested.casefold() not in ("", "label"):
            sampling["reason"] = f"Configured label column {requested!r} is missing"
            return None, None
        if label_col is None:
            label_col = detect_label_column(cleaned.columns)
        labels = cleaned.pop(label_col) if label_col in cleaned.columns else None
        if labels is None:
            print("[t-SNE] Unlabeled input, checking overall variance only", flush=True)
        numeric_df = coerce_numeric_columns(cleaned)
        if numeric_df is None:  # Verify coercion did not fail
            del cleaned  # Release cleaned DataFrame before returning from failed coercion path
            return None, None  # Abort when no numeric columns could be obtained

        numeric_df = fill_replace_and_drop(
            numeric_df
        )  # Replace infinities, drop all-NaN columns and fill remaining NaNs
        if numeric_df is None:  # Verify fill and drop did not fail
            del cleaned  # Release cleaned DataFrame before returning from failed numeric cleanup path
            return None, None  # Abort when numeric frame became invalid after cleaning

        if (
            numeric_df.shape[0] == 0 or numeric_df.shape[1] == 0
        ):  # Verify numeric frame is not empty after all cleaning steps
            del numeric_df  # Release empty numeric DataFrame before returning
            del cleaned  # Release cleaned DataFrame before returning
            return None, None  # Abort when no usable rows or columns remain

        del cleaned
        numeric_df, labels = downsample_with_class_awareness(
            numeric_df, labels, sample_size, random_state, sampling=sampling
        )
        gc.collect()  # Trigger garbage collection after releasing large intermediate DataFrame

        return numeric_df, labels  # Return numeric features and corresponding labels
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def scale_features(numeric_df):
    """
    Standardize numeric features to zero mean and unit variance. Fall back to
    converting to float64 array if scaling fails.

    :param numeric_df: DataFrame with numeric features
    :return: Numpy array with scaled features
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Scaling numeric features to zero mean and unit variance.{Style.RESET_ALL}"
        )  # Output the verbose message

        try:  # Try scaling with sklearn StandardScaler
            scaler = StandardScaler()  # Create scaler instance
            X_scaled = scaler.fit_transform(numeric_df.values)  # Fit and transform numeric values
        except Exception as error:  # Fallback if scaling fails
            if is_memory_exhaustion(error):
                raise
            X_scaled = np.asarray(numeric_df.values, dtype=np.float64)  # Convert to a float64 numpy array

        return X_scaled  # Return the scaled array
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def downsample_with_class_awareness(numeric_df, labels, sample_size, random_state, *, sampling=None):
    """Apply the same two-pass class validation to callers supplying an in-memory frame."""

    def batches():
        for start in range(0, len(numeric_df), 16384):
            rows = slice(start, start + 16384)
            yield numeric_df.iloc[rows], None if labels is None else labels.iloc[rows]

    record = {} if sampling is None else sampling
    limit = record.get("tsne_max_samples", max(1, len(numeric_df)))
    sample, classes = sample_stream(batches, sample_size, random_state, record, limit)
    if sample is not None and len(sample) == len(numeric_df):
        return numeric_df, labels
    return sample, classes


def initialize_and_fit_tsne(
    X, n_components=2, perplexity=30, n_iter=1000, random_state=42, jobs=1, *, precomputed=False
):
    """
    Initialize t-SNE with proper parameters and compute 2D or 3D embedding.

    Handles compatibility with different TSNE versions by inspecting the constructor
    signature and setting 'n_iter' or 'max_iter' accordingly.

    :param X: numpy array of scaled numeric features
    :param n_components: number of dimensions for embedding (2 or 3)
    :param perplexity: t-SNE perplexity parameter
    :param n_iter: number of t-SNE optimization iterations
    :param random_state: random seed for reproducibility
    :return: numpy array of t-SNE embeddings (n_samples, n_components)
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        try:  # Inspect TSNE init signature for compatibility
            sig = dict(signature(TSNE.__init__).parameters)  # Get TSNE init signature
        except Exception:  # If inspection fails
            sig = {}  # Fallback to empty signature

        tsne_kwargs = {
            "verbose": 2,
            "n_jobs": jobs,
            "n_components": n_components,
            "perplexity": perplexity,
            "random_state": random_state,
            "init": "pca" if not precomputed and X.shape[1] >= n_components and np.any(np.ptp(X, axis=0)) else "random",
        }  # Base t-SNE args
        if precomputed:
            tsne_kwargs.update(metric="precomputed", method="barnes_hut")
        if "n_iter" in sig:  # Verifies for n_iter parameter
            tsne_kwargs["n_iter"] = n_iter  # Set n_iter if supported
        elif "max_iter" in sig:  # Verifies for max_iter parameter
            tsne_kwargs["max_iter"] = n_iter  # Set max_iter if supported
        else:  # Neither parameter supported
            tsne_kwargs["max_iter"] = n_iter  # Default to max_iter

        tsne = TSNE(**tsne_kwargs)  # Initialize t-SNE with compatible args
        # Nearest-neighbor search uses n_jobs. Barnes-Hut uses OpenMP independently.
        with threadpool_limits(limits=jobs, user_api="openmp"), threadpool_limits(limits=1, user_api="blas"):
            X_emb = tsne.fit_transform(X)
        return X_emb  # Return the embedding
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def sanitize_plot_text(text: str) -> str:
    """
    Normalize text to safe UTF-8 for matplotlib rendering.

    :param text: Original text string.
    :return: Sanitized text string.
    """

    if text is None:  # Handle None inputs gracefully
        return ""  # Return empty string for None inputs

    try:  # Try explicit replacements and UTF-8 normalization
        sanitized = str(text).replace("\x96", "-")  # Replace CP1252 EN DASH with ASCII hyphen
        sanitized = sanitized.replace("–", "-")  # Replace Unicode EN DASH with ASCII hyphen
        sanitized = sanitized.replace("—", "-")  # Replace EM DASH with ASCII hyphen
        sanitized = sanitized.replace("\x92", "'")  # Replace CP1252 smart quote with apostrophe
        sanitized = sanitized.encode("utf-8", "ignore").decode("utf-8")  # Remove invalid UTF-8 sequences
        sanitized = "".join(ch for ch in sanitized if (ch.isprintable() or ch in "\t\n\r"))  # Remove control characters
        return sanitized  # Return cleaned text
    except Exception:  # In case of unexpected errors during sanitization
        try:  # Best-effort fallback to safe ASCII representation
            return str(text).encode("ascii", "ignore").decode("ascii")  # Fallback to ASCII-only string
        except Exception:  # If fallback also fails
            return ""  # Return empty string as ultimate fallback


def save_tsne_plot(X_emb, labels, output_path, title):
    """
    Create and save a 2D t-SNE scatter plot.

    If labels are provided, points are colored by class with a legend.
    Otherwise, all points are plotted uniformly.

    :param X_emb: 2D numpy array of t-SNE embeddings (shape: [n_samples, 2])
    :param labels: pandas Series of class labels or None
    :param output_path: absolute path where PNG will be saved
    :param title: plot title string
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        target_width_px = 3840  # Desired width in pixels for the output image (e.g., 3840 for 4K UHD)
        target_height_px = 2160  # Desired height in pixels for the output image (e.g., 2160 for 4K UHD)
        dpi_given = 1000  # High DPI to ensure the output image has the desired pixel dimensions when saved

        figsize = (
            target_width_px / float(dpi_given),
            target_height_px / float(dpi_given),
        )  # Calculate figure size in inches to achieve target pixel dimensions at the given DPI
        fig = plt.figure(figsize=figsize)  # Create matplotlib figure (DPI preserved by savefig)

        try:  # Try plotting and saving to ensure figure is closed even if an error occurs
            if labels is not None:  # Plot colored by class
                labels_ser = pd.Series(labels)  # Ensure labels are a pandas Series
                counts = labels_ser.value_counts()  # Count samples per class
                unique = list(labels_ser.unique())  # Unique class labels (preserve order)
                for cls in unique:  # Plot each class separately
                    mask = labels_ser == cls  # Boolean mask for class
                    plt.scatter(
                        X_emb[mask, 0],
                        X_emb[mask, 1],
                        label=sanitize_plot_text(f"{cls} ({int(cast(Any, counts.get(cls, 0)))})"),
                        s=8,
                    )  # Scatter plot for class with sanitized count label
                plt.legend(markerscale=2, fontsize="small")  # Add legend for classes
                try:  # Try to add counts text box
                    counts_text = "\n".join(
                        [f"{str(c)}: {int(counts[c])}" for c in counts.index]
                    )  # Prepare counts text
                    counts_text = sanitize_plot_text(counts_text)  # Sanitize counts text before rendering
                    fig.text(
                        0.99,
                        0.01,
                        counts_text,
                        ha="right",
                        va="bottom",
                        fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"),
                    )  # Add text box with counts
                except Exception:  # Ignore any errors in adding counts text
                    pass  # Do nothing
            else:  # No labels provided
                plt.scatter(X_emb[:, 0], X_emb[:, 1], s=8)  # Plot all points uniformly

            title = sanitize_plot_text(title)  # Sanitize incoming title before plotting
            plt.title(title, fontsize=9)  # Reserve space for the target and sampling caveat
            plt.xlabel(sanitize_plot_text("t-SNE 1"))  # X-axis label sanitized
            plt.ylabel(sanitize_plot_text("t-SNE 2"))  # Y-axis label sanitized
            plt.tight_layout()  # Adjust layout
            try:  # Try saving the figure
                atomic_write(output_path, lambda staged: fig.savefig(staged, dpi=300, bbox_inches="tight"))
            finally:  # Ensure the figure is closed to free memory
                plt.close(fig)  # Close the figure to free memory
        except Exception:  # Catch any exception during plotting or saving to ensure the figure is closed
            try:  # Attempt to close the figure if an error occurs during plotting/saving
                plt.close(fig)  # Close the figure to free memory
            except Exception:  # Ignore any exceptions that occur while trying to close the figure
                pass  # Do nothing if closing the figure fails
            raise  # Re-raise the original exception to be caught by the outer block for logging and Telegram alert
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def save_tsne_3d_plot(X_emb, labels, output_path, title):
    """
    Create and save a 3D t-SNE scatter plot.

    If labels are provided, points are colored by class with a legend.
    Otherwise, all points are plotted uniformly.

    :param X_emb: 3D numpy array of t-SNE embeddings (shape: [n_samples, 3])
    :param labels: pandas Series of class labels or None
    :param output_path: absolute path where PNG will be saved
    :param title: plot title string
    :return: None
    """

    fig = None
    try:  # Wrap full function logic to ensure production-safe monitoring
        fig = plt.figure(figsize=(10, 8))  # Create matplotlib figure
        ax = fig.add_subplot(111, projection='3d')  # Create 3D axis

        if labels is not None:  # Plot colored by class
            labels_ser = pd.Series(labels)  # Ensure labels are a pandas Series
            counts = labels_ser.value_counts()  # Count samples per class
            unique = list(labels_ser.unique())  # Unique class labels (preserve order)
            for cls in unique:  # Plot each class separately
                mask = labels_ser == cls  # Boolean mask for class
                cast(Any, ax).scatter(
                    X_emb[mask, 0],
                    X_emb[mask, 1],
                    X_emb[mask, 2],
                    label=sanitize_plot_text(
                        f"{cls} ({int(cast(Any, counts.get(cls, 0)))})"
                    ),  # Sanitize class label before passing to matplotlib
                    s=8,
                )  # 3D scatter plot for class with count in label
            ax.legend(markerscale=2, fontsize="small")  # Add legend for classes
        else:  # No labels provided
            cast(Any, ax).scatter(X_emb[:, 0], X_emb[:, 1], X_emb[:, 2], s=8)  # Plot all points uniformly

        ax.set_title(sanitize_plot_text(title))  # Set sanitized plot title
        ax.set_xlabel(sanitize_plot_text("t-SNE 1"))  # X-axis label sanitized
        ax.set_ylabel(sanitize_plot_text("t-SNE 2"))  # Y-axis label sanitized
        cast(Any, ax).set_zlabel(sanitize_plot_text("t-SNE 3"))  # Z-axis label sanitized (cast to Any for typing)
        plt.tight_layout()  # Adjust layout to fit everything within the figure area
        try:  # Attempt to save the figure and guarantee the figure is closed
            atomic_write(output_path, lambda staged: fig.savefig(staged, dpi=300, bbox_inches="tight", pad_inches=0.45))
        finally:  # Ensure figure is always closed to free memory
            plt.close(fig)  # Close the figure to free memory
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def _use_sparse_graph(rows, perplexity):
    return rows >= 50_000 and int(3 * perplexity + 1) <= 256


def generate_and_save_tsne_embeddings(
    X,
    labels,
    base,
    output_dir,
    perplexity,
    n_iter,
    random_state,
    jobs,
    interval,
    *,
    constrained=False,
    variability_percent=95,
):
    """Use the identical validated sample for both projections."""
    names = []
    sparse = _use_sparse_graph(len(X), perplexity)
    if sparse:
        with _descriptor_stage(base, "neighbors", interval):
            X = build_graph(X, perplexity, jobs, random_state)
    for dimension, render in ((2, save_tsne_plot), (3, save_tsne_3d_plot)):
        name = f"TSNE_{dimension}D_{base}.png"
        with _descriptor_stage(base, f"fit-{dimension}D", interval):
            embedded = initialize_and_fit_tsne(
                X,
                n_components=dimension,
                perplexity=perplexity,
                n_iter=n_iter,
                random_state=random_state,
                jobs=jobs,
                precomputed=sparse,
            )
        with _descriptor_stage(base, f"render-{dimension}D", interval):
            title = (
                f"t-SNE {dimension}D: {base}\nPer-class variance agreement target: {target_label(variability_percent)}"
            )
            if constrained:
                title += "\nStratified sample • counts do not show prevalence"
            render(embedded, labels, os.path.join(output_dir, name), title)
        names.append(name)
    return tuple(names)


def resolve_tsne_output_directory(filepath, output_dir, config):
    """
    Resolve the t-SNE output directory from an explicit path or from the configuration, and create it.

    :param filepath: Path to the source CSV file used to derive the default output directory location.
    :param output_dir: Explicit output directory path when already known; None triggers config-based resolution.
    :param config: Configuration dictionary used to read the data separability subdirectory name; None loads the
        default.
    :return: Resolved absolute output directory path that is guaranteed to exist on disk.
    """

    if output_dir is None:  # Verify when no explicit directory was provided by the caller
        cfg = config or get_default_config()  # Load the default config when no external config was passed
        tsne_subdir = cfg.get("paths", {}).get(
            "data_separability_subdir", "Data_Separability"
        )  # Read the configured t-SNE subdirectory name with fallback
        output_dir = os.path.join(
            os.path.dirname(os.path.abspath(filepath)), tsne_subdir
        )  # Build the output path relative to the dataset's directory
    os.makedirs(output_dir, exist_ok=True)  # Create the output directory and any missing parents if they do not exist
    return output_dir  # Return the resolved and created output directory path


def _descriptor_available():
    """Bound host availability by visible unified cgroup limits, including parents."""
    available = psutil.virtual_memory().available
    root = Path("/sys/fs/cgroup")
    for group in set(read_cgroup_paths() + [root]):
        while group == root or root in group.parents:
            try:
                maximum = (group / "memory.max").read_text().strip()
                if maximum != "max":
                    current = int((group / "memory.current").read_text())
                    # Sequential scans populate the page cache. Count only
                    # clean inactive file pages as potentially reclaimable.
                    try:
                        stats = dict(line.split() for line in (group / "memory.stat").read_text().splitlines())
                        clean = int(stats["inactive_file"]) - int(stats["file_dirty"]) - int(stats["file_writeback"])
                    except (OSError, KeyError, ValueError):
                        clean = 0
                    working = current - min(current, max(0, clean))
                    available = min(available, max(0, int(maximum) - working))
            except FileNotFoundError:
                pass
            group = group.parent
    return available


def _sample_limit(config, width, record):
    """Plan quotas independently of transient free RAM and CSV chunk boundaries."""
    budget = config.get("dataset_descriptor", {}).get("descriptor_memory_mb", 24576) * 2**20
    limit = min(record["tsne_max_samples"], budget // (8192 + 192 * width))
    record.update(memory_limited=limit < record["tsne_max_samples"], effective_limit=limit)
    return limit


def _check_sample_budget(budget, limit, width):
    if limit * (8192 + 192 * width) > budget:
        raise MemoryError("Insufficient available workspace for reproducible t-SNE sampling")


def _sample_with_budget(batches, initial, seed, record, config, budget, width, population):
    """Grow only after a failed search. Never let free memory alter a chosen sample."""
    ceiling = _sample_limit(config, width, record)
    record["planned_limit"] = ceiling
    record["memory_limited"] = ceiling < min(population, record["tsne_max_samples"])
    upper = min(population, ceiling)
    # Keep the first search reproducible across higher server ceilings. Rebuild
    # pools only when expanding, and skip tiers below a proven quota bound.
    limit = min(150_000, upper)
    tiers: list[dict[str, Any]] = []
    last_search = None
    while True:
        try:
            _check_sample_budget(budget, limit, width)
        except MemoryError as error:
            if last_search is not None:
                record.update(last_search)
            record.update(memory_limited=True, reason=str(error), deferred_limit=limit, search_tiers=tiers)
            return None, None
        if not population or limit <= int(record["perplexity"]) + 1:
            record.update(population=population, reason="Insufficient usable rows or workspace for t-SNE perplexity")
            return None, None
        trial = dict(record)
        result = sample_stream(batches, initial, seed, trial, limit)
        if result[0] is None and last_search and "best_candidate" in last_search:
            previous = last_search["best_candidate"]
            if "best_candidate" not in trial or _rank(previous) < _rank(trial["best_candidate"]):
                trial.update(best_candidate=previous, allocation=previous["allocation"])
        last_search = trial
        tiers.append({"limit": limit, "attempts": trial["attempts"], "reason": trial.get("reason")})
        if result[0] is not None or limit >= upper or not trial["attempts"]:
            record.update(trial)
            record["search_tiers"] = tiers
            return result
        lower = trial.get("coverage_bound", 0)
        if lower > upper:
            trial["reason"] = f"Minimum class coverage requires at least {lower} rows, available limit={upper}"
            record.update(trial)
            record["search_tiers"] = tiers
            return result
        limit = min(upper, max(lower, 2 * limit))
        print(f"[t-SNE] Expanding sampling search to {limit} rows", flush=True)


class _DescriptorCSV:
    """Plan repeatable bounded scans. The budget covers workspace, not the OS or imports."""

    def __init__(self, filepath, cfg, source_sha256):
        self.path = Path(filepath)
        self.config = cfg
        self.sha = source_sha256
        section = cfg.get("dataset_descriptor", {})
        self.requested = section.get("class_column_name", "Label").strip()
        self.schema = {}
        self.encoding = "utf-8"
        self.proc = psutil.Process()
        self.start_rss = self.proc.memory_info().rss
        self.budget = min(section.get("descriptor_memory_mb", 24576) * 2**20, _descriptor_available() // 4)
        self._check_pressure()
        try:
            header = pd.read_csv(self.path, nrows=0, encoding=self.encoding).columns
        except UnicodeDecodeError:
            self.encoding = "latin1"
            header = pd.read_csv(self.path, nrows=0, encoding=self.encoding).columns
        stripped = header.str.strip()
        if not stripped.is_unique:
            raise ValueError(f"Duplicate column names after trimming in {self.path}")
        self.label = resolve_label(stripped, self.requested)
        label = next((c for c in header if c.strip() == self.label), None)
        self.excluded = []
        # Preserve leading zeros and mixed class names identically across batches.
        self.dtype: dict[Hashable, type[str]] | None = {label: str} if label is not None else None
        threshold = section.get("batch_threshold_gb")
        # pandas infers mixed types per chunk. Keep boundaries stable across
        # retries even when another experiment changes available memory.
        frame_bytes = min(4096, section.get("descriptor_memory_mb", 24576)) * 2**20 // 32
        if threshold is not None:
            frame_bytes = min(frame_bytes, int(threshold * 2**30))
        if frame_bytes > self.budget // 4:
            raise MemoryError("Insufficient workspace for configured descriptor chunk size")
        # Reserve space for object columns, conversion, masks and per-class copies.
        self.rows = max(1, min(65536, frame_bytes // (128 * len(header))))
        print(f"[DESCRIPTOR] stream file={self.path} chunk_rows={self.rows} workspace_MiB={self.budget // 2**20}")

    def _check_pressure(self):
        used = self.proc.memory_info().rss - self.start_rss
        available = _descriptor_available()
        if self.budget < 64 * 2**20 or used > self.budget or available < 128 * 2**20:
            message = (
                f"[DESCRIPTOR] memory pressure file={self.path} growth={used // 2**20}MiB "
                f"budget={self.budget // 2**20}MiB available={available // 2**20}MiB"
            )
            print(message, flush=True)
            raise MemoryError(message)

    def chunks(self):
        with pd.read_csv(
            self.path, chunksize=self.rows, encoding=self.encoding, dtype=self.dtype, low_memory=False
        ) as reader:
            for chunk in reader:
                self._check_pressure()
                chunk.columns = chunk.columns.str.strip()
                if self.excluded:
                    if chunk[self.excluded].notna().any().any():
                        raise ValueError("Previously empty columns changed during descriptor scan")
                    chunk = chunk.drop(columns=self.excluded)
                yield chunk
                del chunk

    def statistics(self, low_memory, augmented=0):
        """Keep report statistics intact when an optional projection-only retry recovers rows."""
        self.excluded = []
        report = self._statistics(low_memory, augmented)
        enabled = self.config.get("dataset_descriptor", {}).get("tsne_drop_empty_columns", False)
        if enabled and report and self.label and not self.population:
            original = self.schema["cleaning"]
            empty = original["all_missing_columns"]
            if empty and self.label not in empty:
                self.excluded = list(empty)
                print(f"[t-SNE] Retrying {self.path} without entirely missing predictors {empty}", flush=True)
                self._statistics(low_memory, augmented)
                if self.schema["label"] != self.label:
                    raise ValueError("Class column changed while checking empty predictors")
                self.schema.update(excluded_empty_predictors=self.excluded, original_cleaning=original)
        return report

    def _statistics(self, low_memory, augmented):
        # Restart only this unpublished accumulator on a late decoding error.
        for encoding in dict.fromkeys((self.encoding, "latin1")):
            self.encoding = encoding
            self.schema.clear()
            with closing(self.chunks()) as chunks:
                try:
                    result = stream_statistics(
                        chunks,
                        str(self.path),
                        low_memory,
                        sys.modules[__name__],
                        self.requested,
                        self.schema,
                        augmented,
                    )
                    self.population = (result or {}).get("rows_after_preprocessing", 0)
                    return result
                except UnicodeDecodeError:
                    if encoding == "latin1":
                        raise

    @property
    def predictors(self):
        """Exclude secondary class indicators such as Label alongside Category."""
        return [
            c
            for c in self.schema["numeric"]
            if c != self.label and not resolve_label([c]) and not detect_label_column([c])
        ]

    def batches(self):
        features = self.predictors
        with closing(self.chunks()) as chunks:
            for chunk in chunks:
                # Select by position so sanitizing a name cannot leak a numeric label into features.
                numeric = chunk.columns.get_indexer(features)
                label_index = chunk.columns.get_loc(self.label) if self.label is not None else None
                clean = preprocess_dataframe(chunk, remove_zero_variance=False)
                if clean.empty:
                    continue
                labels = clean.iloc[:, label_index].rename(self.label) if label_index is not None else None
                frame = clean.iloc[:, numeric]
                frame.columns = features
                yield frame, labels

    def sample(self, initial, seed, record):
        record.update(source_sha256=self.sha, chunk_rows=self.rows, workspace_bytes=self.budget)
        if self.excluded:
            record.update(excluded_empty_predictors=self.excluded, original_cleaning=self.schema["original_cleaning"])
        reason = sampling_diagnostics(self.schema, record)
        if reason:
            record["reason"] = reason
            return None, None
        if self.schema.get("too_many_classes"):
            record["reason"] = "Class cardinality exceeds the streaming statistics limit"
            return None, None
        features = self.predictors
        if not features:
            record["reason"] = "No globally numeric features after excluding labels"
            return None, None

        result = _sample_with_budget(
            self.batches, initial, seed, record, self.config, self.budget, len(features), self.population
        )
        if "deferred_limit" not in record:
            self._check_pressure()
        return result


def _restore_verified_projection(checkpoint, record):
    """Try the exact projection first, keeping the actual source hash in new records."""
    verified = restore_projection(checkpoint, record)
    if verified is None:
        raw = record["descriptor_sha256"]
        previous = compatible_source_digest(Path(__file__).resolve(), raw)
        if previous != raw:
            verified = restore_projection(checkpoint, dict(record, descriptor_sha256=previous))
    return verified


def generate_tsne_plot(
    filepath,
    df=None,
    low_memory=None,
    sample_size=5000,
    perplexity=30,
    n_iter=1000,
    random_state=42,
    output_dir=None,
    config: dict | None = None,
    raise_on_failure=False,
    report_info=None,
    stream=None,
    checkpoint=None,
):
    """
    Generate and save both 2D and 3D t-SNE visualizations of a CSV dataset.

    This function loads a dataset, extracts numeric features, performs class-aware
    downsampling (if needed), computes 2D and 3D t-SNE embeddings, and saves both
    as PNG scatter plots with per-class coloring (if labels are detected).

    Try proportional and constrained allocations within the row limit. Both
    views must use the same verified rows.

    :param filepath: path to CSV file
    :param low_memory: whether to use low-memory mode when loading CSV
    :param sample_size: initial total sample size before adaptive growth
    :param perplexity: t-SNE perplexity parameter (typically 5-50)
    :param n_iter: number of t-SNE optimization iterations
    :param random_state: random seed for reproducible results
    :param output_dir: directory for saving PNGs (defaults to dataset's RESULTS_DIR)
    :return: tuple of (2D_filename, 3D_filename) or (None, None) on failure
    """

    options = _tsne_options(config, n_iter)
    interval = options["tsne_heartbeat_seconds"]
    n_iter = options["tsne_max_iter"]
    base = Path(filepath).stem
    directory = Path(resolve_tsne_output_directory(filepath, output_dir, config))
    metadata = directory / f"TSNE_sampling_{base}.json"
    sample_size = max(sample_size, int(perplexity) + 2, 4)
    record = dict(
        options,
        source=str(filepath),
        requested_label=(config or {}).get("dataset_descriptor", {}).get("class_column_name", "Label"),
        seed=random_state,
        initial_target=sample_size,
        perplexity=perplexity,
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        descriptor_sha256=file_sha256(Path(__file__).resolve()),
        implementation_sha256=_descriptor_code_digest(),
        criterion=(
            "sum absolute standardized variance errors / class total <="
            f" {variance_tolerance(options['tsne_variability_percent'])}, all classes present"
        ),
        selected=0,
        attempts=[],
    )

    def publish(status, *, reused=False):
        record["status"] = status
        if status == "skipped":
            if "deferred_limit" in record:
                record["outcome"] = "insufficient_memory"
            elif record.get("best_candidate"):
                record["outcome"] = "search_exhausted"
            elif record.get("quota_infeasible") or record.get("reason", "").startswith("More classes"):
                record["outcome"] = "insufficient_budget"
            else:
                record["outcome"] = "unavailable"
        else:
            record["outcome"] = "generated" if status == "completed" else status
        if not reused:
            payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
            atomic_write(metadata, lambda path: Path(path).write_text(payload, encoding="utf-8"))
        if report_info is not None:
            report_info["t-SNE Status"] = status
            report_info["t-SNE Samples"] = record["selected"]
            report_info["t-SNE Metadata"] = metadata.name
            report_info["t-SNE Reason"] = record.get("reason", "")
            if status == "skipped" and record.get("memory_limited"):
                report_info["_oom_plot_incomplete"] = True

    # Preserve completed provenance across interrupted sample verification.
    verifying = checkpoint is not None and checkpoint.path.is_file()
    try:
        if not verifying:
            publish("preparing")
        with _descriptor_stage(base, "prepare-and-sample", interval):
            if stream is None and df is None and Path(filepath).is_file():
                stream = _DescriptorCSV(filepath, config or {}, file_sha256(Path(filepath).resolve()))
                stream.statistics(low_memory)
            if stream is not None:
                numeric_df, labels = stream.sample(sample_size, random_state, record)
            elif df is not None:
                numeric_df, labels = prepare_numeric_dataset_from_df(df, sample_size, random_state, sampling=record)
            else:
                if Path(filepath).is_file():
                    record["source_sha256"] = file_sha256(Path(filepath).resolve())
                numeric_df, labels = prepare_numeric_dataset(
                    filepath, low_memory, sample_size, random_state, sampling=record
                )

        if numeric_df is None or len(numeric_df) <= max(3, int(perplexity) + 1):
            if verifying and "deferred_limit" in record:
                prior = checkpoint.projection()
                if prior and prior.get("source_sha256") == record.get("source_sha256"):
                    # Record this skip separately so pressure cannot invalidate a
                    # completed pair or turn it into a success for the current run.
                    metadata = directory / f".deferred-{checkpoint.path.name}"
                    print(f"[DESCRIPTOR] Preserved completed projection {filepath} during memory deferral", flush=True)
            record.setdefault("reason", "Insufficient usable numeric rows or features for this perplexity")
            print(f"[t-SNE] SKIPPED file={base} reason={record['reason']}", flush=True)
            publish("skipped")
            return None, None

        record["neighbors"] = (
            "approximate-projection-trees" if _use_sparse_graph(len(numeric_df), perplexity) else "sklearn-exact"
        )
        if checkpoint is not None:
            verified = _restore_verified_projection(checkpoint, record)
            if verified is not None:
                from utils.provenance import record_cache_hit

                record_cache_hit()
                publish("completed", reused=True)
                if report_info is not None:
                    report_info["_projection_reused"] = True
                print(f"[DESCRIPTOR] Reusing verified projection {filepath}", flush=True)
                return verified
        verifying = False
        publish("fitting")
        with _descriptor_stage(base, "scale", interval):
            X = scale_features(numeric_df)
        del numeric_df
        workspace = (
            stream.budget
            if stream is not None
            else min(
                (config or {}).get("dataset_descriptor", {}).get("descriptor_memory_mb", 24576) * 2**20,
                _descriptor_available() // 4,
            )
        )
        # The pinned stubs describe the generator before its contextmanager decorator.
        with (
            cast(ContextManager[None], sklearn.config_context(working_memory=max(1, workspace // (16 * 2**20)))),
            TemporaryDirectory(dir=directory) as staging,
        ):
            names = generate_and_save_tsne_embeddings(
                X,
                labels,
                base,
                staging,
                perplexity,
                n_iter,
                random_state,
                options["tsne_jobs"],
                interval,
                variability_percent=options["tsne_variability_percent"],
                constrained=record.get("allocation") == "constrained",
            )
            # The completed JSON is the commit marker. A failed second render cannot
            # mix new and old views. An interruption during replacement leaves "fitting".
            record["plot_sha256"] = {name: file_sha256(Path(staging) / name) for name in names}
            for name in names:
                (Path(staging) / name).replace(directory / name)
        record["plots"] = names
        publish("completed")
        return names
    except Exception as error:
        if is_memory_exhaustion(error):
            raise
        record["reason"] = type(error).__name__
        if not verifying:
            publish("failed")
        if raise_on_failure:
            raise
        print(f"[t-SNE] Failed for {filepath}: {error}", flush=True)
        return None, None


def get_augmented_sample_count(original_csv_path, config=None) -> int:
    """
    Determine the total number of augmented samples produced for a given original CSV.

    :param original_csv_path: Path to the original CSV dataset file.
    :param config: Optional configuration dictionary for resolving augmentation directory paths.
    :return: Total number of augmented samples found, or 0 when no augmentation is present.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        p = Path(original_csv_path)  # Convert original CSV path to a Path object

        cfg = {}  # Initialize empty config dict as base
        if config and isinstance(config, dict):  # Verify caller-provided config is a valid dict
            cfg = config  # Use the caller-provided config
        else:  # Load config from disk when caller did not provide one
            cfg_path = Path(__file__).parent / "config.yaml"  # Build path to config.yaml next to this file
            if cfg_path.exists():  # Verify config file exists before attempting read
                try:  # Attempt to load and parse the config file
                    with open(cfg_path, "r", encoding="utf-8") as _f:  # Open config file for reading
                        cfg = yaml.safe_load(_f) or {}  # Parse YAML safely with empty dict fallback
                except Exception:  # Ignore errors when loading config to preserve fallback behavior
                    cfg = {}  # Reset config to empty dict on read failure

        data_aug_dir = cfg.get("paths", {}).get(
            "data_augmentation_dir", "Data_Augmentation"
        )  # Resolve augmentation base directory from config
        data_aug_sample_dir = cfg.get("paths", {}).get(
            "data_augmentation_sample_dir", "Samples"
        )  # Resolve augmentation samples subdirectory from config
        results_suffix = cfg.get("execution", {}).get(
            "results_suffix", "_data_augmented"
        )  # Resolve results suffix from config

        aug_dir = (
            p.parent / data_aug_dir / data_aug_sample_dir
        )  # Build full augmentation directory path using both config variables

        candidate = (
            aug_dir / f"{p.stem}{results_suffix}{p.suffix}"
        )  # Build candidate augmented CSV path using full directory and stem

        if (
            candidate.exists() and candidate.is_file() and candidate.suffix.lower() == ".csv"
        ):  # Verify augmented CSV exists, is a file, and has .csv extension
            try:  # Attempt chunked reading to avoid loading the entire augmented CSV into memory
                total_rows = 0  # Initialize row counter for incremental chunk accumulation
                try:  # Attempt chunked UTF-8 read to avoid loading the entire augmented CSV into memory
                    for chunk in pd.read_csv(
                        candidate, encoding="utf-8", chunksize=10000, low_memory=False
                    ):  # Read fixed-size chunks to limit peak RAM usage per file
                        total_rows += len(chunk)  # Accumulate row count from each individual chunk
                        del chunk  # Release each chunk immediately after counting to free memory
                except UnicodeDecodeError:  # Handle UTF-8 decode failures specifically
                    total_rows = 0  # Reset counter before retrying with fallback encoding
                    try:  # Attempt chunked Latin-1 read as first fallback for legacy CSVs
                        for chunk in pd.read_csv(
                            candidate, encoding="latin1", chunksize=10000, low_memory=False
                        ):  # Read fixed-size chunks using Latin-1 encoding
                            total_rows += len(chunk)  # Accumulate row count from each individual chunk
                            del chunk  # Release each chunk immediately after counting to free memory
                    except UnicodeDecodeError:  # Handle Latin-1 decode failures specifically
                        total_rows = 0  # Reset counter before retrying with CP1252 encoding
                        for chunk in pd.read_csv(
                            candidate, encoding="cp1252", chunksize=10000, low_memory=False
                        ):  # Read fixed-size chunks using CP1252 encoding as final fallback
                            total_rows += len(chunk)  # Accumulate row count from each individual chunk
                            del chunk  # Release each chunk immediately after counting to free memory
                return (
                    int(total_rows) if total_rows > 0 else 0
                )  # Return total accumulated row count when read successfully
            except Exception as e:  # Raise RuntimeError when augmented CSV cannot be read
                raise RuntimeError(
                    f"Failed to read augmented CSV '{candidate}': {e}"
                )  # Propagate as RuntimeError with context

        return 0  # Return 0 when no augmented CSV was found for this dataset
    except Exception:  # Re-raise all exceptions to preserve original failure semantics
        raise  # Re-raise to preserve original failure semantics


def format_percentage(p: float) -> str:
    """
    Format a float as a percentage string without unnecessary trailing zeros.

    :param p: Float value to format.
    :return: Formatted percentage string.
    """

    string = f"{p:.4f}"  # Format with 4 decimal places
    string = string.rstrip("0").rstrip(".") if "." in string else string  # Trim trailing zeros and dot
    return string  # Return the cleaned percentage string


def build_class_distribution_string(counts: "pd.Series") -> str:
    """
    Build a dictionary-like class distribution string from a pandas Series of counts.

    The returned string follows the exact format used in dataset reports:
    "{ClassA: 100 (62.5%), ClassB: 50 (31.25%), ClassC: 10 (6.25%)}"

    :param counts: pandas Series where index are class labels and values are counts.
    :return: Formatted distribution string or None when counts is empty/None.
    """

    try:
        if counts is None or counts.empty:  # Return empty string when counts is missing or empty
            return ""  # No distribution can be built

        total = int(counts.sum())  # Compute total number of samples from counts
        if total == 0:  # Guard against division by zero when total is zero
            return ""  # No distribution to build for zero total

        counts_sorted = counts.sort_values(ascending=False)  # Sort classes by count descending

        parts = []  # Initialize list to accumulate formatted class parts
        for cls, cnt in counts_sorted.items():  # Iterate over (class, count) pairs in sorted order
            cls_key = str(cls)  # Convert class label to string for stable formatting
            pct = (float(cnt) / float(total)) * 100.0  # Compute percentage of total for this class
            pct_str = format_percentage(pct)  # Format percentage to trimmed string representation
            parts.append(f"{cls_key}: {int(cnt)} ({pct_str}%)")  # Append formatted entry to parts list

        return (
            "{" + ", ".join(parts) + "}" if parts else ""
        )  # Join parts into final dictionary-like string or return empty string
    except Exception as e:
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise  # Re-raise to preserve original failure semantics


def extract_classes_and_distribution(df: "pd.DataFrame") -> tuple:
    """
    Identify label column and extract classes and their distribution.

    :param df: pandas DataFrame to inspect for label column and classes.
    :return: Tuple (label_col_or_None, classes_str_or_None, class_dist_str_or_None).
    """

    try:  # Guard logic with module-standard exception handling
        if df is None or df.empty:  # Handle empty DataFrame edge case
            return "", "", ""  # No label and no class info

        found_col = detect_label_column(df.columns)  # Use existing detector to find label column when possible

        if not isinstance(found_col, str) or not found_col:  # If detector failed, fallback heuristics
            last_col = str(df.columns[-1]) if len(df.columns) > 0 else ""  # Determine last column when available
            if last_col and (
                pd.api.types.is_object_dtype(df[last_col].dtype)
                or isinstance(df[last_col].dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(df[last_col].dtype)
            ):  # Accept last column as label when non-numeric
                found_col = last_col  # Use last column as fallback label

        if not isinstance(found_col, str) or not found_col:  # When still no label candidate found
            return "", "", ""  # No class information available

        series = df[found_col]  # Reference label series directly to avoid copy
        counts = series.value_counts(dropna=False)  # Counts including NaN as a key when present
        total = int(counts.sum())  # Total samples as int

        if total == 0:  # Handle degenerate case with zero total
            return found_col, "", ""  # Return label column but no class info

        counts_sorted = counts.sort_values(ascending=False)  # Ensure highest-to-lowest ordering

        classes_list = [str(x) for x in counts_sorted.index.tolist()]  # Convert index values to strings
        classes_str = ", ".join(classes_list) if classes_list else ""  # Comma-separated classes string or empty string

        class_dist_str = build_class_distribution_string(
            counts_sorted
        )  # Build class distribution string in the exact format used in reports

        return found_col, classes_str, class_dist_str  # Return detected label col and formatted class info
    except Exception as e:  # Preserve exception reporting pattern
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def get_process_cpu_usage(process: psutil.Process) -> tuple[int, int, float]:
    """
    Compute CPU usage and logical CPU count for a given process.

    :param process: psutil process instance.
    :return: Tuple containing (used_cpu_cores, total_cpu_cores, cpu_percent)
    """

    process.cpu_times()  # Retrieve CPU time statistics for process

    cpu_percent = process.cpu_percent(interval=0.1)  # Compute CPU usage over short sampling interval

    total_cpu_cores = os.cpu_count() or 1  # Detect total system logical CPU cores

    cpu_affinity = (
        process.cpu_affinity() if hasattr(process, "cpu_affinity") else None
    )  # Retrieve CPU affinity if available

    used_cpu_cores = (
        len(cpu_affinity) if cpu_affinity else total_cpu_cores
    )  # Estimate active/assigned cores or fallback to total

    return used_cpu_cores, total_cpu_cores, cpu_percent  # Return CPU usage metrics


def format_bytes_to_best_unit(byte_value: int) -> tuple[float, str]:
    """
    Convert a byte value into the most appropriate human-readable unit.

    :param byte_value: Size in bytes to be converted.
    :return: Tuple containing the converted value and its unit label.
    """

    if byte_value < 0:  # Verify if byte value is negative before conversion
        byte_value = 0  # Normalize negative values to zero to avoid invalid memory representation

    kb_value = byte_value / 1024  # Compute kilobyte representation
    mb_value = kb_value / 1024  # Compute megabyte representation
    gb_value = mb_value / 1024  # Compute gigabyte representation
    tb_value = gb_value / 1024  # Compute terabyte representation

    if tb_value >= 1:  # Verify if value fits into terabyte range
        return tb_value, "TB"  # Return terabyte formatted value and unit

    if gb_value >= 1:  # Verify if value fits into gigabyte range
        return gb_value, "GB"  # Return gigabyte formatted value and unit

    if mb_value >= 1:  # Verify if value fits into megabyte range
        return mb_value, "MB"  # Return megabyte formatted value and unit

    if kb_value >= 1:  # Verify if value fits into kilobyte range
        return kb_value, "KB"  # Return kilobyte formatted value and unit

    return float(byte_value), "B"  # Return raw bytes when below kilobyte threshold


def report_resources_usage(stage: str, filepath: str) -> tuple[int, int, float, int, int, float]:
    """
    Report and return process memory usage, system RAM percentage, CPU core usage, and CPU utilization.

    Prints a verbose output line with CPU usage and memory usage for the given stage and file.

    :param stage: Description of the measurement stage (e.g., "Before loading").
    :param filepath: Path to the file being processed (for output context).
    :return: Tuple (rss_bytes, total_bytes, percent_used, used_cpu_cores, total_cpu_cores, cpu_percent)
    """

    process = psutil.Process(os.getpid())  # Get current process

    mem_bytes = process.memory_info().rss  # Resident Set Size in bytes

    total_bytes = psutil.virtual_memory().total  # Total system RAM in bytes

    percent = (mem_bytes / total_bytes) * 100 if total_bytes else 0.0  # Compute percent of RAM used

    mem_value, mem_unit = format_bytes_to_best_unit(mem_bytes)  # Convert memory usage to best unit

    used_cpu_cores, total_cpu_cores, cpu_percent = get_process_cpu_usage(process)  # Retrieve CPU metrics

    verbose_output(
        f"{BackgroundColors.YELLOW}[MEMORY]{Style.RESET_ALL} {stage}"
        f" {BackgroundColors.CYAN}{filepath}{Style.RESET_ALL}: {cpu_percent:.2f}% CPU using"
        f" {used_cpu_cores}/{total_cpu_cores} cores | {mem_value:.2f} {mem_unit} ({percent:.4f}%) RAM."
    )  # Print CPU first, then memory usage with structured format

    return mem_bytes, total_bytes, percent, used_cpu_cores, total_cpu_cores, cpu_percent  # Return full resource metrics


def get_dataset_file_info(
    filepath, df=None, low_memory=None, current_batch: Optional[int] = None, total_batches: Optional[int] = None
):
    """
    Extract dataset information from a CSV file and return it as a dictionary.

    :param filepath: Path to the CSV file.
    :param df: Optional pre-loaded pandas DataFrame to avoid redundant disk reads.
    :param low_memory: Whether to use low memory mode when loading the CSV (default: True).
    :param current_batch: Optional current batch index for batch-aware logging.
    :param total_batches: Optional total number of batches for batch-aware logging.
    :return: Dictionary containing dataset information.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        batch_suffix = ""  # Initialize batch suffix empty string for logging context
        if current_batch is not None and total_batches is not None:  # When both current and total batches are provided
            batch_suffix = f" [Batch {current_batch}/{total_batches}]"  # Append full batch index and total
        elif current_batch is not None:  # When only current batch is provided
            batch_suffix = f" [Batch {current_batch}]"  # Append only current batch index

        verbose_output(
            f"{BackgroundColors.GREEN}Extracting dataset information from:"
            f" {BackgroundColors.CYAN}{filepath}{Style.RESET_ALL}{batch_suffix}"
        )  # Output start message for dataset info extraction with batch context
        send_telegram_message(
            TELEGRAM_BOT, [f"Extracting dataset information from: {os.path.basename(filepath)}{batch_suffix}"]
        )  # Send Telegram notification indicating start with batch context

        mem_before, total_mem, percent_before, used_cores_before, total_cores_before, cpu_percent_before = (
            report_resources_usage("Before Loading Dataset File", filepath)
        )  # Capture full resource state before dataset load

        if df is None:
            df = load_dataset(filepath, low_memory)  # Load the dataset

        if df is None:  # If the dataset could not be loaded
            return None  # Return None

        mem_after, total_mem_after, percent_after, used_cores_after, total_cores_after, cpu_percent_after = (
            report_resources_usage("After Loading Dataset File", filepath)
        )  # Capture full resource state after dataset load

        original_num_rows = len(df)  # Capture original number of rows immediately after read
        original_num_features = df.shape[1] if hasattr(df, "shape") else 0  # Capture original feature count

        nan_mask = df.isna().any(axis=1)  # Build boolean mask for rows containing any NaN/null values
        rows_after_nan_removal = int(
            np.asarray(~nan_mask).sum()
        )  # Capture rows remaining after NaN/null filtering via mask count
        removed_rows_nan = (
            original_num_rows - rows_after_nan_removal
        )  # Compute removed row count due to NaN/null filtering
        removed_rows_nan = removed_rows_nan if removed_rows_nan >= 0 else 0  # Clamp negative values to zero for safety
        if original_num_rows > 0:  # Verify original row count is non-zero before percentage division
            removed_rows_nan_proportion = round(
                removed_rows_nan / float(original_num_rows), 6
            )  # Compute rounded removed-row proportion for NaN/null filtering
        else:  # Handle zero-row datasets without division
            removed_rows_nan_proportion = 0.0  # Set removed-row proportion to zero when no rows are present

        numeric_cols_after_nan = df.select_dtypes(
            include=["number"]
        ).columns  # Identify numeric columns to detect infinite values after NaN removal
        if len(numeric_cols_after_nan) > 0:  # Only compute infinite masks when numeric columns exist
            inf_mask_after_nan = (
                df[numeric_cols_after_nan].isin([np.inf, -np.inf]).any(axis=1)
            )  # Identify rows with any +/-inf in numeric columns
        else:  # When no numeric columns exist
            inf_mask_after_nan = pd.Series([False] * len(df), index=df.index)  # Create false mask to avoid errors
        valid_nan_mask = ~nan_mask  # Build non-NaN mask to reuse across metric computations
        valid_inf_mask = ~inf_mask_after_nan  # Build non-infinite mask to reuse across metric computations
        valid_nan_inf_mask = (
            valid_nan_mask & valid_inf_mask
        )  # Combine masks to represent rows surviving NaN and infinite filtering
        rows_after_nan_inf_removal = int(
            np.asarray(valid_nan_inf_mask).sum()
        )  # Capture rows remaining after NaN+infinite filtering
        removed_rows_inf = (
            rows_after_nan_removal - rows_after_nan_inf_removal
        )  # Compute rows removed due to infinite filtering specifically
        rows_after_inf_removal = (
            rows_after_nan_inf_removal  # Record rows after infinite removal (applied after NaN removal)
        )
        removed_rows_nan_inf = (
            original_num_rows - rows_after_nan_inf_removal
        )  # Compute total rows removed by NaN+infinite filtering combined
        removed_rows_nan_inf = (
            removed_rows_nan_inf if removed_rows_nan_inf >= 0 else 0
        )  # Clamp negative values to zero for safety
        if original_num_rows > 0:  # Verify original row count is non-zero before percentage division
            removed_rows_nan_inf_proportion = round(
                removed_rows_nan_inf / float(original_num_rows), 6
            )  # Compute rounded removed-row proportion for NaN+infinite filtering
        else:  # Handle zero-row datasets without division
            removed_rows_nan_inf_proportion = 0.0  # Set removed-row proportion to zero when no rows are present

        numeric_cols_after_nan_inf = (
            numeric_cols_after_nan  # Reuse numeric columns for zero-variance analysis after NaN+inf removals
        )
        zero_var_cols = []  # Initialize zero-variance feature list
        if len(numeric_cols_after_nan_inf) > 0:  # Verify numeric features are available before variance computation
            df_after_nan_inf_numeric = df.loc[
                valid_nan_inf_mask, numeric_cols_after_nan_inf
            ]  # Materialize filtered numeric frame only for variance computation
            variances_after_nan_inf = df_after_nan_inf_numeric.var(
                axis=0, ddof=0
            )  # Compute variance for each numeric feature after NaN+inf filtering
            zero_var_cols = variances_after_nan_inf[
                variances_after_nan_inf == 0
            ].index.tolist()  # Collect numeric features with zero variance
            del df_after_nan_inf_numeric  # Release filtered numeric frame immediately after variance computation
            # Release variance series immediately after extracting zero-variance column names
            del variances_after_nan_inf
        removed_zero_variance_features = len(
            zero_var_cols
        )  # Capture number of removed zero-variance numerical features
        if original_num_features > 0:  # Verify original feature count is non-zero before percentage division
            removed_zero_variance_features_proportion = round(
                removed_zero_variance_features / float(original_num_features), 6
            )  # Compute rounded removed-feature proportion for zero-variance removal
        else:  # Handle zero-feature datasets without division
            removed_zero_variance_features_proportion = (
                0.0  # Set removed-feature proportion to zero when no features are present
            )

        # Preserve current behavior because non-informative identifier/metadata dropping is not applied in this module
        dropped_non_informative_features = 0
        if original_num_features > 0:  # Verify original feature count is non-zero before percentage division
            dropped_non_informative_features_proportion = round(
                dropped_non_informative_features / float(original_num_features), 6
            )  # Compute rounded dropped-feature proportion for identifier/metadata step
        else:  # Handle zero-feature datasets without division
            dropped_non_informative_features_proportion = (
                0.0  # Set dropped-feature proportion to zero when no features are present
            )

        features_after_zero_variance_removal = int(df.shape[1]) - int(
            removed_zero_variance_features
        )  # Compute feature count after zero-variance removal using original feature count baseline
        features_after_zero_variance_removal = (
            features_after_zero_variance_removal if features_after_zero_variance_removal >= 0 else 0
        )  # Clamp negative values to zero for safety

        cleaned_df = preprocess_dataframe(df)  # Preprocess the DataFrame
        # Release original DataFrame local reference to reduce memory footprint after preprocessing produces the cleaned
        # copy
        del df

        rows_after_preprocessing = len(cleaned_df)  # Capture rows after preprocessing
        features_after_preprocessing = (
            cleaned_df.shape[1] if hasattr(cleaned_df, "shape") else 0
        )  # Capture features after preprocessing
        preprocessing_step_metrics = (
            cleaned_df.attrs.get("preprocessing_metrics", {}) if hasattr(cleaned_df, "attrs") else {}
        )  # Capture structured preprocessing step metrics from DataFrame metadata

        label_col, classes_str, class_dist_str = extract_classes_and_distribution(
            cleaned_df
        )  # Identify label column and extract classes/distribution
        n_samples, n_features, n_numeric, n_int, n_categorical, n_other, categorical_cols_str = summarize_features(
            cleaned_df
        )  # Summarize features
        missing_summary = summarize_missing_values(cleaned_df)  # Summarize missing values

        num_labels, labels_list = extract_labels_info(
            cleaned_df
        )  # Extract number of unique labels and the sorted labels list

        labels_list_str = format_labels_list(labels_list)  # Format labels list into stable string for CSV inclusion

        raw_class_counts = (
            cleaned_df[label_col].value_counts().to_dict() if label_col and label_col in cleaned_df.columns else {}
        )  # Extract raw per-class count dict for per-batch aggregation
        raw_missing_count_by_col = {
            col: int(cnt) for col, cnt in cleaned_df.isnull().sum().items()
        }  # Extract raw per-column missing count dict for per-batch aggregation

        feature_view_df = (
            cleaned_df.drop(columns=[label_col], errors="ignore") if label_col else cleaned_df
        )  # Build feature-only frame by excluding the label column when available
        numeric_feature_view = feature_view_df.select_dtypes(
            include=["number"]
        )  # Extract numeric features for cast-to-float64/int64 accounting
        categorical_feature_view = feature_view_df.select_dtypes(
            exclude=["number"]
        )  # Extract non-numeric features for categorical encoding accounting
        features_cast_to_float64_int64 = (
            int((~numeric_feature_view.dtypes.isin([np.dtype("float64"), np.dtype("int64")])).sum())
            if not numeric_feature_view.empty
            else 0
        )  # Count numeric features whose dtypes differ from float64/int64
        features_encoded_categorical = int(
            categorical_feature_view.shape[1]
        )  # Count categorical features that require ordinal or one-hot encoding
        features_transformed_for_experiment = int(features_cast_to_float64_int64) + int(
            features_encoded_categorical
        )  # Compute total transformed feature count for experiment-level preprocessing
        if (
            features_after_preprocessing > 0
        ):  # Verify post-preprocessing feature count is non-zero before percentage division
            features_transformed_for_experiment_proportion = round(
                features_transformed_for_experiment / float(features_after_preprocessing), 6
            )  # Compute rounded transformed-feature proportion after preprocessing
        else:  # Handle zero-feature datasets without division
            features_transformed_for_experiment_proportion = (
                0.0  # Set transformed-feature proportion to zero when no features are present
            )

        try:  # Try to get file size in GB
            size_bytes = os.path.getsize(filepath)  # Get file size in bytes
            size_gb = size_bytes / (1024**3)  # Convert bytes to gigabytes
            size_gb_str = f"{size_gb:.3f}"  # Format size to 3 decimal places
        except Exception:  # If an error occurs
            size_gb_str = "N/A"  # Set size to N/A if error occurs

        result = {  # Return the dataset information as a dictionary
            "Dataset Name": os.path.basename(filepath),
            "Size (GB)": size_gb_str,
            "Number of Samples": f"{n_samples:,}",  # Format with commas for readability
            "Number of Features": f"{n_features:,}",  # Format with commas for readability
            "Number of Labels": f"{num_labels:,}",  # Format with commas for readability for label count
            "Labels List": labels_list_str,  # Stable string representation of detected labels
            "original_num_rows": original_num_rows,  # Rows immediately after reading CSV
            "rows_after_nan_removal": rows_after_nan_removal,  # Rows remaining after removing NaN/null values only
            "removed_rows_nan": removed_rows_nan,  # Rows removed by NaN/null filtering step
            "removed_rows_nan_proportion": (
                removed_rows_nan_proportion
            ),  # Proportion of rows removed by NaN/null filtering step
            "rows_after_inf_removal": rows_after_inf_removal,  # Rows remaining after removing infinite values only
            "removed_rows_inf": removed_rows_inf,  # Rows removed by infinite-value filtering step
            "rows_after_nan_inf_removal": (
                rows_after_nan_inf_removal
            ),  # Rows remaining after removing NaN+infinite values
            "removed_rows_nan_inf": removed_rows_nan_inf,  # Rows removed by combined NaN+infinite filtering step
            "removed_rows_nan_inf_proportion": (
                removed_rows_nan_inf_proportion
            ),  # Proportion of rows removed by combined NaN+infinite filtering step
            "rows_after_preprocessing": rows_after_preprocessing,  # Rows after preprocessing
            "original_num_features": original_num_features,  # Features before preprocessing
            "features_after_zero_variance_removal": (
                features_after_zero_variance_removal
            ),  # Features remaining after zero-variance numerical feature removal
            "removed_zero_variance_features": (
                removed_zero_variance_features
            ),  # Zero-variance numerical features removed in preprocessing
            "removed_zero_variance_features_proportion": (
                removed_zero_variance_features_proportion
            ),  # Proportion of zero-variance numerical features removed
            "features_after_preprocessing": features_after_preprocessing,  # Features after preprocessing
            "dropped_non_informative_features": (
                dropped_non_informative_features
            ),  # Non-informative identifier/metadata features removed in this module
            "dropped_non_informative_features_proportion": (
                dropped_non_informative_features_proportion
            ),  # Proportion of non-informative identifier/metadata features removed
            "features_transformed_for_experiment": (
                features_transformed_for_experiment
            ),  # Features transformed for dtype enforcement and categorical encoding per experiment
            "features_transformed_for_experiment_proportion": (
                features_transformed_for_experiment_proportion
            ),  # Proportion of transformed features for dtype enforcement and categorical encoding per experiment
            "features_cast_to_float64_int64": (
                features_cast_to_float64_int64
            ),  # Numeric features requiring cast to float64/int64
            "features_encoded_categorical": (
                features_encoded_categorical
            ),  # Categorical features requiring ordinal or one-hot encoding
            "preprocessing_metrics": (
                preprocessing_step_metrics
            ),  # Structured per-step preprocessing metrics for isolated CSV mapping
            "Feature Types": (
                f"{n_numeric} numeric (float64), {n_int} integer (int64), {n_categorical} categorical"
                f" (object/category/bool/string), {n_other} other"
            ),
            "Categorical Features (object/string)": categorical_cols_str,
            "Missing Values": missing_summary,
            "Classes": classes_str,
            "Class Distribution": class_dist_str,
            "_raw_labels_list": labels_list,  # Raw labels list for per-batch aggregation
            "_raw_class_counts": raw_class_counts,  # Raw per-class count dict for per-batch aggregation
            "_raw_missing_count_by_col": (
                raw_missing_count_by_col
            ),  # Raw per-column missing count dict for per-batch aggregation
        }

        try:  # Attempt to retrieve augmented sample count for this dataset
            aug_count = get_augmented_sample_count(
                filepath, None
            )  # Get augmented sample count from WGANGP output directory
        except Exception:  # Re-raise on failure to preserve original semantics
            raise  # Re-raise to preserve original failure semantics
        result["data_augmentation_samples"] = int(aug_count)  # Store integer augmented sample count in result dict

        del cleaned_df  # Release preprocessed DataFrame to reduce memory footprint after all metrics are extracted
        del nan_mask  # Release NaN mask to reduce retained memory after metrics extraction
        del inf_mask_after_nan  # Release infinite-value mask to reduce retained memory after metrics extraction
        del valid_nan_mask  # Release non-NaN mask to reduce retained memory after metrics extraction
        del valid_inf_mask  # Release non-infinite mask to reduce retained memory after metrics extraction
        del valid_nan_inf_mask  # Release combined valid-row mask to reduce retained memory after metrics extraction
        del feature_view_df  # Release feature-view DataFrame reference after derived metrics are computed
        del numeric_feature_view  # Release numeric feature view reference after dtype accounting
        del categorical_feature_view  # Release categorical feature view reference after dtype accounting
        gc.collect()  # Trigger garbage collection after releasing large intermediate objects

        verbose_output(
            f"{BackgroundColors.GREEN}Finished processing dataset:"
            f" {BackgroundColors.CYAN}{filepath}{Style.RESET_ALL}{batch_suffix}"
        )  # Print message indicating completion with batch context
        send_telegram_message(
            TELEGRAM_BOT, [f"Finished processing dataset: {os.path.basename(filepath)}{batch_suffix}"]
        )  # Send Telegram notification indicating completion with batch context
        return result  # Return the dataset information
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def get_file_common_and_extras(headers_map, filepath, common_features):
    """
    Return the sorted common features list and extra columns for a specific file, using normalized feature names
    (lowercase + strip).

    :param headers_map: dict mapping filepath -> list of column names
    :param filepath: path for which to compute extras
    :param common_features: set of features present in all files
    :return: tuple (common_list, extras_list)
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        file_cols = headers_map.get(filepath, [])  # Get headers for this file

        if file_cols is not None:  # Normalize file columns
            normalized_file_cols = set(col.strip().lower() for col in file_cols)  # Normalize file columns
            normalized_common = set(col.strip().lower() for col in common_features)  # Normalize common features
            extras = sorted(normalized_file_cols - normalized_common)  # Compute non-common extras
        else:  # If no columns found for this file
            extras = []  # No extras

        common_list = (
            sorted(col.strip().lower() for col in common_features) if common_features else []
        )  # Sorted normalized shared features

        return common_list, extras  # Return common + extras lists
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def reorder_report_columns(report_df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Reorder report DataFrame columns to place preprocessing columns at the end.

    :param report_df: DataFrame to reorder.
    :return: Reordered DataFrame.
    """

    try:  # Guard the helper with same exception handling pattern used across module
        preprocessing_keys = [  # Known preprocessing-related keys to move to the end when present
            "original_num_rows",
            "rows_after_nan_removal",
            "removed_rows_nan",
            "removed_rows_nan_proportion",
            "rows_after_inf_removal",
            "removed_rows_inf",
            "rows_after_nan_inf_removal",
            "removed_rows_nan_inf",
            "removed_rows_nan_inf_proportion",
            "rows_after_preprocessing",
            "original_num_features",
            "features_after_zero_variance_removal",
            "removed_zero_variance_features",
            "removed_zero_variance_features_proportion",
            "features_after_preprocessing",
            "dropped_non_informative_features",
            "dropped_non_informative_features_proportion",
            "features_transformed_for_experiment",
            "features_transformed_for_experiment_proportion",
            "features_cast_to_float64_int64",
            "features_encoded_categorical",
            "preprocessing_metrics",
        ]  # End preprocessing key list

        desired_front = [  # Desired primary header order before preprocessing columns
            "#",
            "Dataset Name",
            "Size (GB)",
            "Number of Samples",
            "Number of Features",
            "Feature Types",
            "Categorical Features (object/string)",
            "Missing Values",
            "Classes",
            "Class Distribution",
            "data_augmentation_samples",
            "Headers Match All Files",
            "Common Features (in all files)",
            "Extra Features (not in all files)",
            "t-SNE Plot",
            "t-SNE Status",
            "t-SNE Samples",
            "t-SNE Metadata",
            "t-SNE Reason",
        ]  # End desired front columns

        ordered_cols: list[str] = []  # Initialize ordered columns accumulator
        for column in desired_front:  # Iterate desired front list
            if column in report_df.columns and column not in ordered_cols:  # Add when present and not duplicated
                ordered_cols.append(column)  # Append desired front column when found

        for (
            column
        ) in report_df.columns:  # Preserve original column discovery order for remaining non-preprocessing fields
            if (
                column not in ordered_cols and column not in preprocessing_keys
            ):  # Only include non-preprocessing and not-yet-added columns
                ordered_cols.append(column)  # Append the remaining non-preprocessing column

        for column in preprocessing_keys:  # Iterate known preprocessing keys to place them at the end
            if (
                column in report_df.columns and column not in ordered_cols
            ):  # Add only when present and not already added
                ordered_cols.append(column)  # Append preprocessing column

        if ordered_cols:  # If we built an ordering
            return report_df.loc[
                :, [column for column in ordered_cols if column in report_df.columns]
            ]  # Return reordered DataFrame
        return report_df  # Return original DataFrame when no ordering was computed
    except Exception as e:  # Preserve module-wide exception handling semantics
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def write_report(report_rows, base_dir, output_filename, config: dict | None = None, artifacts=None):
    """
    Write the report rows to a CSV file.

    :param report_rows: List of dictionaries containing report data.
    :param base_dir: Base directory for saving the report.
    :param output_filename: Name of the output CSV file.
    :param config: Optional configuration dictionary for resolving output subdirectory.
    :return: None.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        report_df = pd.DataFrame(report_rows)  # Create a DataFrame from the report rows
        report_df = reorder_report_columns(
            report_df
        )  # Reorder DataFrame columns to place preprocessing metrics at the end for better readability
        cfg = config or get_default_config()
        results_subdir = cfg.get("paths", {}).get("dataset_description_subdir", "Dataset_Description")
        results_dir = os.path.join(base_dir, results_subdir)
        os.makedirs(results_dir, exist_ok=True)
        report_csv_path = os.path.join(results_dir, output_filename)
        generate_csv_and_image(report_df, report_csv_path, config=cfg, artifacts=artifacts)
        del report_df  # Release report DataFrame immediately after saving to reduce post-write memory retention
        gc.collect()  # Trigger garbage collection after releasing the report DataFrame
        pass  # No-op here; preprocessing summary is handled by the caller
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def collect_preprocessing_metrics(
    filepath,
    original_num_rows,
    rows_after_preprocessing,
    original_num_features,
    features_after_preprocessing,
    rows_after_nan_inf_removal=0,
    removed_rows_nan_inf=0,
    removed_rows_nan_inf_proportion=0.0,
    features_after_zero_variance_removal=0,
    removed_zero_variance_features=0,
    removed_zero_variance_features_proportion=0.0,
    dropped_non_informative_features=0,
    dropped_non_informative_features_proportion=0.0,
    features_transformed_for_experiment=0,
    features_transformed_for_experiment_proportion=0.0,
    features_cast_to_float64_int64=0,
    features_encoded_categorical=0,
    preprocessing_step_metrics=None,
):
    """
    Collect preprocessing metrics for a single file and return a dict matching the required CSV schema.

    :param filepath: Path to the processed CSV file
    :param original_num_rows: Number of rows immediately after reading the CSV
    :param rows_after_preprocessing: Number of rows after preprocessing steps
    :param original_num_features: Number of features before preprocessing
    :param features_after_preprocessing: Number of features after preprocessing
    :param rows_after_nan_inf_removal: Number of rows remaining after removing NaN and infinite rows.
    :param removed_rows_nan_inf: Number of rows removed by NaN/infinite filtering.
    :param removed_rows_nan_inf_proportion: Proportion of rows removed by NaN/infinite filtering.
    :param features_after_zero_variance_removal: Number of features remaining after zero-variance removal.
    :param removed_zero_variance_features: Number of zero-variance numerical features removed.
    :param removed_zero_variance_features_proportion: Proportion of zero-variance numerical features removed.
    :param dropped_non_informative_features: Number of non-informative identifier/metadata features dropped.
    :param dropped_non_informative_features_proportion: Proportion of non-informative identifier/metadata features
        dropped.
    :param features_transformed_for_experiment: Number of features transformed for experiment encoding/casting.
    :param features_transformed_for_experiment_proportion: Proportion of features transformed for experiment
        encoding/casting.
    :param features_cast_to_float64_int64: Number of numeric features that require casting to float64/int64.
    :param features_encoded_categorical: Number of categorical features that require ordinal/one-hot encoding.
    :return: Dict with keys matching preprocessing_summary.csv columns.
    """

    try:  # Wrap logic to preserve existing error handling conventions
        filename = os.path.basename(filepath)  # Extract filename from filepath
        original_num_rows = (
            int(original_num_rows) if original_num_rows is not None else 0
        )  # Normalize original row count to integer
        rows_after_preprocessing = (
            int(rows_after_preprocessing) if rows_after_preprocessing is not None else 0
        )  # Normalize final row count to integer
        original_num_features = (
            int(original_num_features) if original_num_features is not None else 0
        )  # Normalize original feature count to integer
        features_after_preprocessing = (
            int(features_after_preprocessing) if features_after_preprocessing is not None else 0
        )  # Normalize final feature count to integer
        step_metrics = (
            preprocessing_step_metrics if isinstance(preprocessing_step_metrics, dict) else {}
        )  # Resolve optional structured per-step metrics container
        nan_inf_metrics = (
            step_metrics.get("nan_inf", {}) if isinstance(step_metrics.get("nan_inf", {}), dict) else {}
        )  # Resolve NaN+infinite step metrics from structured container
        zero_variance_metrics = (
            step_metrics.get("zero_variance", {}) if isinstance(step_metrics.get("zero_variance", {}), dict) else {}
        )  # Resolve zero-variance step metrics from structured container
        final_metrics = (
            step_metrics.get("final", {}) if isinstance(step_metrics.get("final", {}), dict) else {}
        )  # Resolve final aggregated metrics from structured container

        rows_after_nan_inf_value = nan_inf_metrics.get(
            "rows_after_step", rows_after_nan_inf_removal
        )  # Resolve rows after NaN+infinite filtering from step metrics with fallback
        rows_after_nan_inf_value = (
            int(rows_after_nan_inf_value) if rows_after_nan_inf_value is not None else 0
        )  # Normalize rows after NaN+infinite filtering to integer
        removed_rows_nan_inf_value = nan_inf_metrics.get(
            "removed_rows_step", removed_rows_nan_inf
        )  # Resolve removed rows for NaN+infinite filtering from step metrics with fallback
        removed_rows_nan_inf_value = (
            int(removed_rows_nan_inf_value) if removed_rows_nan_inf_value is not None else 0
        )  # Normalize removed rows for NaN+infinite filtering to integer
        removed_rows_nan_inf_value = (
            removed_rows_nan_inf_value if removed_rows_nan_inf_value >= 0 else 0
        )  # Clamp negative removed rows for NaN+infinite filtering to zero
        removed_rows_nan_inf_proportion_value = nan_inf_metrics.get(
            "removed_rows_step_proportion", removed_rows_nan_inf_proportion
        )  # Resolve NaN+infinite removed-row proportion from step metrics with fallback
        removed_rows_nan_inf_proportion_value = (
            round(float(removed_rows_nan_inf_proportion_value), 6)
            if removed_rows_nan_inf_proportion_value is not None
            else 0.0
        )  # Normalize NaN+infinite removed-row proportion

        features_after_zero_variance_value = zero_variance_metrics.get(
            "features_after_step", features_after_zero_variance_removal
        )  # Resolve features after zero-variance removal from step metrics with fallback
        features_after_zero_variance_value = (
            int(features_after_zero_variance_value) if features_after_zero_variance_value is not None else 0
        )  # Normalize features after zero-variance removal to integer
        removed_zero_variance_features_value = zero_variance_metrics.get(
            "removed_features_step", removed_zero_variance_features
        )  # Resolve removed zero-variance features from step metrics with fallback
        removed_zero_variance_features_value = (
            int(removed_zero_variance_features_value) if removed_zero_variance_features_value is not None else 0
        )  # Normalize removed zero-variance features to integer
        removed_zero_variance_features_value = (
            removed_zero_variance_features_value if removed_zero_variance_features_value >= 0 else 0
        )  # Clamp negative removed zero-variance features to zero
        removed_zero_variance_features_proportion_value = zero_variance_metrics.get(
            "removed_features_step_proportion", removed_zero_variance_features_proportion
        )  # Resolve zero-variance removed-feature proportion from step metrics with fallback
        removed_zero_variance_features_proportion_value = (
            round(float(removed_zero_variance_features_proportion_value), 6)
            if removed_zero_variance_features_proportion_value is not None
            else 0.0
        )  # Normalize zero-variance removed-feature proportion

        removed_rows = final_metrics.get(
            "removed_rows_step", original_num_rows - rows_after_preprocessing
        )  # Resolve total removed rows from final step metrics with fallback
        removed_rows = int(removed_rows) if removed_rows is not None else 0  # Normalize total removed rows to integer
        removed_rows = removed_rows if removed_rows >= 0 else 0  # Clamp negative total removed rows to zero for safety
        if original_num_rows > 0:  # Guard division by zero for total removed-row proportion
            removed_rows_proportion = round(
                float(removed_rows) / float(original_num_rows), 6
            )  # Compute total removed-row proportion from normalized values
        else:  # Handle zero-row datasets without division
            removed_rows_proportion = 0.0  # Set total removed-row proportion to zero when no rows are present

        removed_features = original_num_features - features_after_preprocessing  # Compute total removed features count
        removed_features = (
            int(removed_features) if removed_features is not None else 0
        )  # Normalize total removed features to integer
        removed_features = (
            removed_features if removed_features >= 0 else 0
        )  # Clamp negative total removed features to zero for safety
        if original_num_features > 0:  # Guard division by zero for total removed-feature proportion
            removed_features_proportion = round(
                float(removed_features) / float(original_num_features), 6
            )  # Compute total removed-feature proportion from normalized values
        else:  # Handle zero-feature datasets without division
            removed_features_proportion = (
                0.0  # Set total removed-feature proportion to zero when no features are present
            )

        return {  # Return metrics dict matching required output columns and order
            "filename": filename,  # Base filename
            "original_num_rows": int(original_num_rows),  # Cast to int for CSV
            "rows_after_nan_inf_removal": int(
                rows_after_nan_inf_value
            ),  # Persist rows after NaN+infinite filtering only
            "removed_rows_nan_inf": int(
                removed_rows_nan_inf_value
            ),  # Persist removed rows from NaN+infinite filtering only
            "removed_rows_nan_inf_proportion": float(
                removed_rows_nan_inf_proportion_value
            ),  # Persist removed-row proportion from NaN+infinite filtering only
            "rows_after_preprocessing": int(rows_after_preprocessing),  # Cast to int
            "removed_rows": int(removed_rows),  # Cast to int
            "removed_rows_proportion": float(removed_rows_proportion),  # Float rounded to 6 decimals
            "original_num_features": int(original_num_features),  # Cast to int
            "features_after_zero_variance_removal": int(
                features_after_zero_variance_value
            ),  # Persist features after zero-variance filtering only
            "removed_zero_variance_features": int(
                removed_zero_variance_features_value
            ),  # Persist removed zero-variance features only
            "removed_zero_variance_features_proportion": float(
                removed_zero_variance_features_proportion_value
            ),  # Persist removed-feature proportion from zero-variance filtering only
            "features_after_preprocessing": int(features_after_preprocessing),  # Cast to int
            "removed_features": int(removed_features),  # Cast to int
            "removed_features_proportion": float(removed_features_proportion),  # Float rounded to 6 decimals
            "dropped_non_informative_features": int(dropped_non_informative_features),  # Cast to int for CSV
            "dropped_non_informative_features_proportion": float(
                dropped_non_informative_features_proportion
            ),  # Float rounded to 6 decimals
            "features_transformed_for_experiment": int(features_transformed_for_experiment),  # Cast to int for CSV
            "features_transformed_for_experiment_proportion": float(
                features_transformed_for_experiment_proportion
            ),  # Float rounded to 6 decimals
            "features_cast_to_float64_int64": int(features_cast_to_float64_int64),  # Cast to int for CSV
            "features_encoded_categorical": int(features_encoded_categorical),  # Cast to int for CSV
        }  # End dict
    except Exception as e:  # Preserve exception handling style
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_preprocessing_summary_dataframe(metrics_list):
    """
    Build a DataFrame for preprocessing summary from a list of metrics dicts.

    :param metrics_list: List of dicts produced by `collect_preprocessing_metrics`
    :return: pandas.DataFrame with fixed column order
    """

    try:  # Wrap function body for consistency with module style
        cols = [
            "filename",
            "original_num_rows",
            "rows_after_nan_inf_removal",
            "removed_rows_nan_inf",
            "removed_rows_nan_inf_proportion",
            "rows_after_preprocessing",
            "removed_rows",
            "removed_rows_proportion",
            "original_num_features",
            "features_after_zero_variance_removal",
            "removed_zero_variance_features",
            "removed_zero_variance_features_proportion",
            "features_after_preprocessing",
            "removed_features",
            "removed_features_proportion",
            "dropped_non_informative_features",
            "dropped_non_informative_features_proportion",
            "features_transformed_for_experiment",
            "features_transformed_for_experiment_proportion",
            "features_cast_to_float64_int64",
            "features_encoded_categorical",
        ]  # Define exact column order required by spec

        df = pd.DataFrame(metrics_list)  # Create DataFrame from provided metrics list
        for c in cols:  # Ensure all expected columns exist in DataFrame
            if c not in df.columns:  # If missing column
                df[c] = None  # Add column filled with None to preserve schema
        df = df[cols]  # Reorder columns to the required fixed order

        if not df.empty:  # Verify that there is at least one dataset row before computing averages
            numeric_cols = [c for c in cols if c != "filename"]  # Build numeric columns list by excluding filename
            avg_row: dict[str, Any] = {
                "filename": "AVERAGE"
            }  # Initialize the average row with a fixed label and explicit flexible value types
            for c in numeric_cols:  # Iterate over all numeric columns that require an average value
                series_num = cast(
                    pd.Series, pd.to_numeric(df[c], errors="coerce")
                )  # Convert each column to numeric while coercing invalid values
                avg_row[c] = (
                    round(float(cast(Any, series_num.mean())), 6) if bool(cast(Any, series_num.notna().any())) else None
                )  # Compute rounded mean only when valid values exist
            df = pd.concat(
                [df, pd.DataFrame([avg_row])], ignore_index=True
            )  # Append the average row as the final record

        return df  # Return the prepared DataFrame
    except Exception as e:  # Preserve exception handling
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def save_preprocessing_summary_csv(
    df, base_dir, filename="preprocessing_summary.csv", config: dict | None = None, artifacts=None
):
    """
    Save the preprocessing summary DataFrame to the results directory for the given base_dir.

    :param df: DataFrame produced by `build_preprocessing_summary_dataframe`.
    :param base_dir: Base directory where dataset results are stored.
    :param filename: Output CSV filename (default: preprocessing_summary.csv).
    :param config: Optional configuration dictionary for resolving the output subdirectory.
    :return: Absolute path to the saved CSV file.
    """

    try:  # Wrap function body for robust error reporting per module conventions
        cfg = config or get_default_config()
        results_subdir = cfg.get("paths", {}).get("dataset_description_subdir", "Dataset_Description")
        results_dir = os.path.join(base_dir, results_subdir)
        if not verify_filepath_exists(results_dir):
            os.makedirs(results_dir, exist_ok=True)
        out_path = os.path.join(results_dir, filename)
        generate_csv_and_image(df, out_path, config=cfg, artifacts=artifacts)
        return out_path
    except Exception as e:  # Preserve exception handling style
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def print_preprocessing_summary_table(df):
    """
    Print a formatted table of the preprocessing summary DataFrame to the terminal.

    :param df: DataFrame in the exact schema produced by `build_preprocessing_summary_dataframe`
    :return: None
    """

    try:  # Wrap printing to preserve module error handling conventions
        if df is None or df.empty:  # If DataFrame is empty or None
            print(f"{BackgroundColors.YELLOW}No preprocessing summary to display.{Style.RESET_ALL}")  # Inform the user
            return  # Nothing to print

        cols = [
            "filename",
            "original_num_rows",
            "rows_after_nan_inf_removal",
            "removed_rows_nan_inf",
            "removed_rows_nan_inf_proportion",
            "rows_after_preprocessing",
            "removed_rows",
            "removed_rows_proportion",
            "original_num_features",
            "features_after_zero_variance_removal",
            "removed_zero_variance_features",
            "removed_zero_variance_features_proportion",
            "features_after_preprocessing",
            "removed_features",
            "removed_features_proportion",
            "dropped_non_informative_features",
            "dropped_non_informative_features_proportion",
            "features_transformed_for_experiment",
            "features_transformed_for_experiment_proportion",
            "features_cast_to_float64_int64",
            "features_encoded_categorical",
        ]  # Column order for printing

        col_widths = {}  # Prepare dict to hold widths
        for c in cols:  # For each column compute width
            header_w = len(c)  # Header width
            max_data_w = (
                max([len(str(x)) for x in df[c].fillna("")]) if c in df.columns and not df[c].isnull().all() else 0
            )  # Max width of data
            col_widths[c] = max(header_w, max_data_w)  # Choose the max

        header_parts = []  # Parts for header
        for c in cols:  # For each column append formatted header
            header_parts.append(c.ljust(col_widths[c]))  # Left-justify header text
        header_line = " | ".join(header_parts)  # Join header parts with separators
        sep_line = "-" * len(header_line)  # Separator line of matching length

        print(header_line)  # Print header
        print(sep_line)  # Print separator

        for _, row in df.iterrows():  # Iterate DataFrame rows
            parts = []  # Parts for this row
            for c in cols:  # For each column format the cell
                val = row.get(c, "")  # Get value with fallback
                parts.append(str(val).ljust(col_widths[c]))  # Left-justify cell text
            print(" | ".join(parts))  # Print joined row
    except Exception as e:  # Preserve exception handling
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def apply_zebra_style(df):
    """
    Apply zebra-striping pandas Styler to the provided DataFrame.

    :param df: pandas.DataFrame to style
    :return: pandas.Styler with zebra styling applied
    """

    try:  # Wrap function body for consistent error handling
        sanitized_df = df.copy()  # Make a shallow copy to avoid mutating caller DataFrame
        sanitized_df.columns = [
            sanitize_plot_text(str(c)) for c in sanitized_df.columns
        ]  # Sanitize all column names to safe UTF-8
        try:  # Attempt to sanitize index labels when present to avoid glyph issues in table exports
            sanitized_df.index = sanitized_df.index.map(
                lambda x: sanitize_plot_text(str(x)) if pd.notnull(x) else x
            )  # Sanitize index entries
        except Exception:  # Ignore index sanitization errors to preserve original behavior
            pass  # Continue even if index mapping fails
        for col in list(sanitized_df.columns):  # Iterate over a static list of columns to sanitize values
            try:  # Guard per-column sanitization to avoid failing entire styling pipeline
                if sanitized_df[col].dtype == object or getattr(pd.api.types, "is_string_dtype", lambda x: False)(
                    sanitized_df[col]
                ):  # Detect string-like columns
                    sanitized_df[col] = sanitized_df[col].apply(
                        lambda x: sanitize_plot_text(str(x)) if pd.notnull(x) else x
                    )  # Sanitize each cell in string columns
            except Exception:  # Ignore individual column sanitization errors to preserve original behavior
                pass  # Continue processing remaining columns even if one fails
        # Stripe displayed body rows independently of sanitized or repeated index labels.
        return sanitized_df.style.set_table_styles(
            [
                {"selector": "tbody tr:nth-child(odd) td", "props": [("background-color", "#ffffff")]},
                {"selector": "tbody tr:nth-child(even) td", "props": [("background-color", "#f2f2f2")]},
            ]
        )
    except Exception as e:  # Preserve exception handling style
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise exception to surface failure


def _table_image_size(width, height):
    """Aim for 4K in both dimensions, with an 8K pixel budget and Pillow's lower limit."""
    budget = 7680 * 4320
    if Image.MAX_IMAGE_PIXELS is not None:
        budget = min(budget, Image.MAX_IMAGE_PIXELS)
    if width * height >= budget or (width >= 3840 and height >= 2160):
        return width, height

    # Round the requested scale up to whole pixels. For extreme aspect ratios,
    # round the area-limited dimensions down so the product never exceeds the budget.
    target_width = max(3840, (width * 2160 + height - 1) // height)
    target_height = max(2160, (height * 3840 + width - 1) // width)
    if target_width * target_height <= budget:
        return target_width, target_height
    return math.isqrt(budget * width // height), math.isqrt(budget * height // width)


def upscale_image_if_needed(path, fallback=False):
    """
    Enlarge a table proportionally without exceeding the pixel budget.

    :param path: Absolute path to the image file to verify and potentially upscale
    :param fallback: Boolean indicating if this upscale is being attempted after a fallback export (for logging
        purposes)
    :return: None
    """

    try:  # Guard image operations to avoid raising from image processing
        with Image.open(path) as im:  # Open the output image for inspection and possible resizing
            w, h = im.size  # Capture current image width and height
            new_size = _table_image_size(w, h)
            if new_size != im.size:
                resample_filter = getattr(Image, "LANCZOS", None)  # Attempt to get LANCZOS attribute from PIL.Image
                if resample_filter is None:  # If LANCZOS attribute is not present on PIL.Image
                    resampling_enum = getattr(
                        Image, "Resampling", None
                    )  # Attempt to get Resampling enum from PIL.Image
                    resample_filter = (
                        getattr(resampling_enum, "LANCZOS", None) if resampling_enum is not None else None
                    )  # Use Resampling.LANCZOS if available else None
                if resample_filter is None:  # If no LANCZOS candidate was found
                    resample_filter = getattr(Image, "BICUBIC", None)  # Attempt to get BICUBIC attribute from PIL.Image
                    if resample_filter is None:  # If BICUBIC is not present on PIL.Image
                        resampling_enum = getattr(
                            Image, "Resampling", None
                        )  # Attempt to get Resampling enum from PIL.Image again
                        resample_filter = (
                            getattr(resampling_enum, "BICUBIC", None) if resampling_enum is not None else None
                        )  # Use Resampling.BICUBIC if available else None
                    if resample_filter is None:  # If still no BICUBIC candidate was found
                        resample_filter = getattr(
                            Image, "NEAREST", 0
                        )  # Fallback to Image.NEAREST constant via getattr with numeric default
                im_resized = im.resize(
                    new_size, resample=resample_filter
                )  # Resize using chosen resample filter with explicit resample argument
                orig_dpi = (
                    im.info.get("dpi") if hasattr(im, "info") else None
                )  # Retrieve original DPI metadata if available

                if orig_dpi:  # Verify if DPI metadata exists
                    im_resized.save(path, dpi=orig_dpi)  # Save resized image preserving original DPI
                else:
                    im_resized.save(path)  # Save resized image without explicit DPI metadata

                if fallback:  # Verify whether this upscale was triggered from fallback export
                    print(
                        f"{BackgroundColors.GREEN}[DEBUG] Upscaled image to {new_size[0]}x{new_size[1]} (fallback):"
                        f" {BackgroundColors.CYAN}{path}{Style.RESET_ALL}"
                    )  # Log fallback upscale event with colored output
                else:  # Verify whether this upscale was a normal upscale
                    print(
                        f"{BackgroundColors.GREEN}[DEBUG] Upscaled image to {new_size[0]}x{new_size[1]}:"
                        f" {BackgroundColors.CYAN}{path}{Style.RESET_ALL}"
                    )  # Log normal upscale event with colored output
    except Exception as error:  # Ignore ordinary image processing errors to preserve the optional image behavior
        if is_memory_exhaustion(error):
            raise


def _verify_image(path: Path) -> None:
    """Reject an incomplete image before it replaces an earlier good artifact."""
    with Image.open(path) as image:
        image.verify()


def export_dataframe_image(styled_df, output_path):
    """Export a styled table with shared automatic browser setup and fallback."""
    try:
        cfg = load_config_file()
        timeout_ms = int((cfg or {}).get("dataset_descriptor", {}).get("table_image_timeout_ms", 30000))

        def render(staged):
            backend = render_table_image(styled_df, staged, timeout_ms=timeout_ms)
            upscale_image_if_needed(staged, fallback=backend == "native")

        atomic_write(output_path, render, validator=_verify_image)
        print(f"[INFO] Table image successfully saved to: {os.path.abspath(output_path)}")
    except Exception as e:
        print(f"[WARNING] Failed to export image {output_path}: {e}")
        try:
            send_exception_via_telegram(type(e), e, e.__traceback__)
        except Exception:
            pass
        raise
    finally:
        try:
            finalize_multiprocessing_resources()
        except Exception:
            pass
        gc.collect()


def generate_table_image_from_dataframe(df, output_path, config: dict | None = None):
    """
    Generate a zebra-striped PNG table image from a DataFrame and save to output_path.

    :param df: pandas.DataFrame to render.
    :param output_path: Path for output PNG image.
    :param config: Optional configuration dictionary (reserved for future use).
    :return: None.
    """

    try:  # Wrap to preserve module's error handling conventions
        styled = apply_zebra_style(df)  # Create a styled DataFrame with zebra striping
        export_dataframe_image(styled, output_path)  # Export the styled DataFrame to PNG
    except Exception:  # Do not swallow exceptions here per spec
        raise  # Re-raise any exception to caller


def generate_csv_and_image(df, csv_path, config: dict | None = None, artifacts=None):
    """
    Save a DataFrame to CSV and generate a corresponding PNG table image next to it.

    :param df: pandas.DataFrame to save and render.
    :param csv_path: Full path for CSV output.
    :param config: Optional configuration dictionary for resolving image format.
    :return: Tuple (csv_path, image_path).
    """

    try:  # Wrap to preserve module's error handling conventions
        if not isinstance(csv_path, str) or not csv_path:  # Verify csv_path is a non-empty string
            raise ValueError("csv_path must be a non-empty string")  # Raise when csv_path is missing or invalid
        df = run_metadata.annotate_hardware(df)
        atomic_write(csv_path, lambda staged: df.to_csv(staged, index=False))  # Publish only a complete CSV
        if artifacts is not None:
            artifacts.append(Path(csv_path))
        img_ext = (
            (config or {}).get("dataset_descriptor", {}).get("table_image_format", "png")
        )  # Resolve table image format from config with png fallback
        image_path = os.path.splitext(csv_path)[0] + f".{img_ext}"  # Build image path using configured format
        if len(df) <= 100:  # Generate image only when DataFrame size is within the safe row limit
            try:  # Guard image rendering to preserve the already-written CSV on PNG export failure
                atomic_write(
                    image_path,
                    lambda staged: generate_table_image_from_dataframe(df, staged, config=config),
                    validator=_verify_image,
                )
                if artifacts is not None:
                    artifacts.append(Path(image_path))
            except Exception as e:  # Contain PNG export failure locally to avoid aborting the pipeline
                if is_memory_exhaustion(e):
                    raise
                if artifacts is not None:
                    artifacts.append(None)  # The report cannot be certified complete with a missing optional image.
                print(
                    f"{BackgroundColors.YELLOW}[WARNING] Failed to generate table image for"
                    f" {BackgroundColors.CYAN}{os.path.basename(csv_path)}{BackgroundColors.YELLOW}:"
                    f" {e}{Style.RESET_ALL}"
                )  # Warn and continue when PNG rendering fails
        return csv_path, image_path  # Return both paths for caller use
    except Exception:
        raise  # Re-raise to preserve original failure semantics


def finalize_and_write_report(report_rows, preprocessing_metrics, base_dir, output_filename, config, artifacts=None):
    """
    Number report rows, write the report CSV, generate the preprocessing summary, and return the success flag.

    :param report_rows: List of per-file info dicts accumulated during the processing loop.
    :param preprocessing_metrics: List of per-file preprocessing metric dicts for summary generation.
    :param base_dir: Absolute base directory used as the output root for report and summary files.
    :param output_filename: Resolved output filename string ending with ".csv".
    :param config: Optional configuration dictionary forwarded to write_report and save_preprocessing_summary_csv.
    :return: True when the report was written successfully, False when no report rows were available.
    """

    if not report_rows:  # Return False immediately when the processing loop produced no data rows
        return False  # Signal failure to the caller when no rows were collected
    for i, row in enumerate(report_rows, start=1):  # Assign sequential row numbers starting at 1
        row["#"] = i  # Embed the counter directly into each row dict before writing
    write_report(
        report_rows, base_dir, output_filename, config=config, artifacts=artifacts
    )  # Persist all numbered rows as the main report CSV
    try:  # Generate the preprocessing summary separately to avoid aborting the main report on failure
        if preprocessing_metrics:  # Only generate a summary when per-file metrics were successfully collected
            pre_df = build_preprocessing_summary_dataframe(
                preprocessing_metrics
            )  # Build a DataFrame from the accumulated metrics list
            out_path = save_preprocessing_summary_csv(
                pre_df, base_dir, config=config, artifacts=artifacts
            )  # Save the summary CSV to the results directory
            print(
                f"{BackgroundColors.GREEN}Saved preprocessing summary to"
                f" {BackgroundColors.CYAN}{out_path}{Style.RESET_ALL}"
            )  # Inform the user of the saved summary path
            if os.environ.get("DD_DESCRIPTOR_VERBOSE", "False").lower() in (
                "1",
                "true",
                "yes",
            ):  # Print table only in verbose mode
                print_preprocessing_summary_table(
                    pre_df
                )  # Print the summary table to the terminal when verbose output is enabled
            del pre_df  # Release preprocessing summary DataFrame after saving and printing to reduce retained memory
    except Exception as _ps:  # Warn and continue when summary generation fails to preserve the main report
        if is_memory_exhaustion(_ps):
            raise
        if artifacts is not None:
            artifacts.append(None)
        print(
            f"{BackgroundColors.YELLOW}Warning: failed to generate preprocessing summary: {_ps}{Style.RESET_ALL}"
        )  # Warn without aborting
    return True  # Return True to signal that the main report was written successfully


def resolve_output_filename(output_filename, cfg):
    """
    Resolve the output filename for the dataset report CSV, applying config defaults and ensuring a .csv extension.

    :param output_filename: Caller-provided filename string, or None to use a config-derived default.
    :param cfg: Configuration dictionary used to read the csv_output_suffix fallback value.
    :return: Resolved output filename string guaranteed to end with ".csv".
    """

    if output_filename is None:  # Use config-based suffix when no filename was provided by the caller
        output_filename = cfg.get("dataset_descriptor", {}).get(
            "csv_output_suffix", "description"
        )  # Read configured suffix with hardcoded fallback
    if not isinstance(output_filename, str):  # Convert non-string filename to string using config suffix as fallback
        output_filename = str(
            output_filename or cfg.get("dataset_descriptor", {}).get("csv_output_suffix", "_description")
        )  # Stringify with config fallback when value is falsy
    if not output_filename.lower().endswith(".csv"):  # Append .csv extension when absent
        output_filename = f"{output_filename}.csv"  # Ensure the filename always has the .csv extension
    return output_filename  # Return the fully resolved output filename


def collect_report_input_files(input_path, file_extension, config):
    """
    Determine the matching files and base directory from the provided input path.

    :param input_path: Directory or single file path to scan for matching dataset files.
    :param file_extension: File extension used to filter files when scanning a directory.
    :param config: Optional configuration dictionary passed through to collect_matching_files.
    :return: Tuple of (sorted_matching_files, base_dir) where sorted_matching_files is a list of absolute file paths and
        base_dir is the absolute base directory used for relative path computations.
    """

    if os.path.isdir(input_path):  # Scan the directory for all matching files
        print(
            f"{BackgroundColors.GREEN}Scanning directory {BackgroundColors.CYAN}{input_path}{BackgroundColors.GREEN}"
            f" for {BackgroundColors.CYAN}{file_extension}{BackgroundColors.GREEN} files...{Style.RESET_ALL}"
        )  # Announce directory scan start
        sorted_matching_files = collect_matching_files(
            input_path, file_extension, config=config
        )  # Collect all matching files from the directory tree
        base_dir = os.path.abspath(input_path)  # Use the directory itself as the base for relative paths
    elif os.path.isfile(input_path) and os.fspath(input_path).endswith(file_extension):  # Single file provided
        print(f"{BackgroundColors.GREEN}Processing single file...{Style.RESET_ALL}")  # Announce single file processing
        sorted_matching_files = list(
            iter_csv_files(input_path, input_rules(config or get_default_config()), file_extension)
        )
        base_dir = os.path.dirname(os.path.abspath(input_path))  # Use the file's parent directory as base
    else:  # Input is neither a directory nor a valid matching file
        print(
            f"{BackgroundColors.RED}Input path is neither a directory nor a valid {file_extension} file:"
            f" {input_path}{Style.RESET_ALL}"
        )  # Report the invalid input path
        sorted_matching_files = []  # No files to process when input is invalid
        base_dir = os.path.abspath(input_path)  # Preserve input path as base for any downstream error messages
    return sorted_matching_files, base_dir  # Return the collected files and resolved base directory


def enrich_file_info_with_metadata(
    info,
    filepath,
    base_dir,
    headers_map,
    common_features,
    headers_match_all,
    cfg,
    low_memory,
    df_current,
    stream=None,
    checkpoint=None,
):
    """
    Populate a file info dictionary with relative path, header uniformity, common/extra feature lists, and t-SNE plot
    path.

    :param info: Mutable dictionary of dataset metadata fields populated in place by this function.
    :param filepath: Absolute path of the dataset file being processed.
    :param base_dir: Absolute base directory used to compute the relative path for the Dataset Name field.
    :param headers_map: Dictionary mapping file paths to their header lists for common/extra feature computation.
    :param common_features: Set of feature names present in every discovered file used for common/extra classification.
    :param headers_match_all: Boolean flag indicating whether all files share identical header sets.
    :param cfg: Configuration dictionary used to look up the t-SNE output subdirectory key.
    :param low_memory: Boolean flag passed to the t-SNE generator to control memory usage during plot generation.
    :param df_current: Already-loaded pandas DataFrame for the current file passed to the t-SNE generator to avoid a
        second disk read.
    :return: None (modifies info in place with Dataset Name, Headers Match All Files, Common Features, Extra Features,
        and t-SNE Plot fields).
    """

    relative_path = os.path.relpath(filepath, base_dir)  # Get path relative to base_dir
    info["Dataset Name"] = relative_path.replace("\\", "/")  # Use relative path for Dataset Name and normalize slashes

    common_list, extras = get_file_common_and_extras(
        headers_map, filepath, common_features
    )  # Get common and extra features for this file

    info["Headers Match All Files"] = "Yes" if headers_match_all else "No"  # Indicate if headers match all files
    info["Common Features (in all files)"] = (
        ", ".join(common_list) if common_list else "None"
    )  # Join common features into a string
    info["Extra Features (not in all files)"] = (
        ", ".join(extras) if extras else "None"
    )  # Join extra features into a string

    tsne_out_subdir = cfg.get("paths", {}).get(
        "data_separability_subdir", "Data_Separability"
    )  # Read t-SNE output subdirectory name from configuration with default fallback
    tsne_file = generate_tsne_plot(
        filepath,
        df=df_current,
        low_memory=low_memory,
        sample_size=2000,
        report_info=info,
        stream=stream,
        checkpoint=checkpoint,
        output_dir=os.path.join(os.path.dirname(os.path.abspath(filepath)), tsne_out_subdir),
        config=cfg,
        raise_on_failure=os.environ.get(SUPERVISED_ENV) == "1",
    )
    info["t-SNE Plot"] = tsne_file if tsne_file else "None"  # Add t-SNE plot filename or "None"
    if os.environ.get(SUPERVISED_ENV) == "1" and tsne_file == (None, None):
        plot_dir = Path(os.path.abspath(filepath)).parent / tsne_out_subdir
        info["_oom_plot_incomplete"] = info.get("_oom_plot_incomplete", False) or _has_plot(
            plot_dir, Path(filepath).stem
        )


def append_preprocessing_metrics_safe(filepath, info, preprocessing_metrics, file_basename):
    """
    Collect preprocessing metrics for a processed file and append them to the metrics list, WARNING on failure.

    :param filepath: Absolute path of the dataset file used as identifier in the metrics row.
    :param info: Dataset metadata dictionary providing original and post-preprocessing row/feature counts.
    :param preprocessing_metrics: Mutable list to which the collected metrics row dictionary is appended.
    :param file_basename: Relative file path string used in the failure warning message for user context.
    :return: None (appends to preprocessing_metrics in place or prints a warning on failure).
    """

    try:  # Collect preprocessing metrics for this file when available
        metrics_row = collect_preprocessing_metrics(
            filepath,  # File path being processed
            info.get("original_num_rows", 0),  # Original rows captured earlier
            info.get("rows_after_preprocessing", 0),  # Rows after preprocessing captured earlier
            info.get("original_num_features", 0),  # Original features captured earlier
            info.get("features_after_preprocessing", 0),  # Features after preprocessing captured earlier
            info.get("rows_after_nan_inf_removal", 0),  # Rows after NaN/infinite removal step
            info.get("removed_rows_nan_inf", 0),  # Rows removed by NaN/infinite filtering step
            info.get(
                "removed_rows_nan_inf_proportion", 0.0
            ),  # Proportion of rows removed by NaN/infinite filtering step
            info.get(
                "features_after_zero_variance_removal", 0
            ),  # Features after zero-variance numerical feature removal step
            info.get("removed_zero_variance_features", 0),  # Zero-variance numerical features removed in preprocessing
            info.get(
                "removed_zero_variance_features_proportion", 0.0
            ),  # Proportion of zero-variance numerical features removed
            info.get(
                "dropped_non_informative_features", 0
            ),  # Non-informative identifier/metadata features removed in this module
            info.get(
                "dropped_non_informative_features_proportion", 0.0
            ),  # Proportion of non-informative identifier/metadata features removed
            info.get(
                "features_transformed_for_experiment", 0
            ),  # Features transformed for dtype enforcement and categorical encoding per experiment
            info.get(
                "features_transformed_for_experiment_proportion", 0.0
            ),  # Proportion of transformed features for dtype enforcement and categorical encoding per experiment
            info.get("features_cast_to_float64_int64", 0),  # Numeric features requiring cast to float64/int64
            info.get("features_encoded_categorical", 0),  # Categorical features requiring ordinal or one-hot encoding
            info.get(
                "preprocessing_metrics", None
            ),  # Structured per-step preprocessing metrics for isolated CSV mapping
        )  # Create metrics row dict
        preprocessing_metrics.append(metrics_row)  # Append metrics row to list for this directory
    except Exception as _pm:  # If metrics collection fails
        if is_memory_exhaustion(_pm):
            raise
        print(
            f"{BackgroundColors.YELLOW}Warning: failed to collect preprocessing metrics for {file_basename}:"
            f" {_pm}{Style.RESET_ALL}"
        )  # Warn without breaking the progress bar


def _descriptor_code_digest():
    digest = hashlib.sha256()
    digest.update(bytes.fromhex(scientific_source_sha256(Path(__file__).resolve())))
    for module in (FileCheckpoint, stream_statistics, sample_stream, run_group, build_graph, restore_file, input_rules):
        digest.update(bytes.fromhex(file_sha256(Path(cast(str, sys.modules[module.__module__].__file__)).resolve())))
    return digest.hexdigest()


def _has_plot(directory, stem):
    return any(os.path.lexists(directory / f"TSNE_{dimension}D_{stem}.png") for dimension in (2, 3))


def _skipped_plots_clean(files, cfg):
    # Positive bundle hashes cannot detect a new plot beside a previous skip.
    for file in map(Path, files):
        directory = file.parent / cfg.get("paths", {}).get("data_separability_subdir", "Data_Separability")
        if _has_plot(directory, file.stem):
            metadata = directory / f"TSNE_sampling_{file.stem}.json"
            if not metadata.is_file() or json.loads(metadata.read_bytes()).get("status") != "completed":
                return False
    return True


def _input_stamp(source):
    stat = source.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _descriptor_report_identity(config, input_files, output, low_memory, manifest=None, *, lookup=None):
    """Bind one report to its inputs, effective settings, output and source code."""
    from utils.oom_artifact import RecoveryDigest

    digest = RecoveryDigest(config, lookup)
    digest.update(str(output.resolve()).encode("utf-8"))
    digest.update(str(low_memory).encode("utf-8"))
    digest.update(bytes.fromhex(_descriptor_code_digest()))
    digest.update(json.dumps([np.__version__, pd.__version__, sklearn.__version__]).encode())
    for filename in input_files:
        source = Path(filename).resolve()
        stamp = _input_stamp(source)
        sha = file_sha256(source)
        augmented = get_augmented_sample_count(filename, config)
        digest.update(json.dumps([str(Path(filename).absolute()), str(source), sha, augmented]).encode())
        if manifest is not None:
            from utils.provenance import record_digest

            record_digest("input", sha, size=stamp[2])
            manifest[Path(filename)] = (stamp, sha, augmented)
    return digest.hexdigest()


def generate_dataset_report(
    input_path,
    file_extension=".csv",
    low_memory=None,
    output_filename: str | None = None,
    config: dict | None = None,
    *,
    decision=None,
):
    """Reuse only a complete report bundle with matching source bytes and settings."""
    if os.environ.get(SUPERVISED_ENV) != "1":
        return _generate_dataset_report_unlocked(
            input_path, file_extension, low_memory, output_filename, config, decision=decision
        )
    cfg = config or get_default_config()
    files, base_dir = collect_report_input_files(input_path, file_extension, cfg)
    if not files:
        return _generate_dataset_report_unlocked(
            input_path, file_extension, low_memory, output_filename, config, decision=decision
        )
    name = resolve_output_filename(output_filename, cfg)
    report = Path(base_dir) / cfg.get("paths", {}).get("dataset_description_subdir", "Dataset_Description") / name
    with output_lock(report):
        interval = _tsne_options(cfg)["tsne_heartbeat_seconds"]
        with _descriptor_stage(input_path, "verify-inputs", interval):
            manifest: dict[Path, tuple[tuple[int, ...], str, int]] = {}
            lookup: list[str] = []
            identity = _descriptor_report_identity(cfg, files, report, low_memory, manifest, lookup=lookup)
        retry = cfg.get("dataset_descriptor", {}).get("retry_skipped", False)
        if (
            not retry
            and any(bundle_completed_matches(report, key) for key in lookup)
            and _skipped_plots_clean(files, cfg)
        ):
            from utils.provenance import record_cache_hit

            record_cache_hit()
            if int(os.environ.get(AUTO_RESTART_ATTEMPT_ENV, "0")) > 0:
                record_validated_recovery(str(report), "Validated complete dataset report bundle")
                print(f"[OOM RECOVERY] Reusing completed dataset report: {report}")
            else:
                print(f"[DESCRIPTOR] Reusing completed dataset report: {report}")
            if decision is not None:
                directory = cfg.get("paths", {}).get("data_separability_subdir", "Data_Separability")
                for source in map(Path, files):
                    decision(
                        source, metadata=source.parent / directory / f"TSNE_sampling_{source.stem}.json", reused=True
                    )
            return True
        artifacts: list[Path | None] = []
        success = _generate_dataset_report_unlocked(
            input_path, file_extension, low_memory, output_filename, cfg, artifacts, manifest, decision
        )
        if success:
            with _descriptor_stage(input_path, "verify-outputs", interval):
                if collect_report_input_files(input_path, file_extension, cfg)[0] != files:
                    raise RuntimeError("Descriptor inputs changed during analysis")
                if _descriptor_report_identity(cfg, files, report, low_memory) != identity:
                    raise RuntimeError("dataset descriptor inputs changed during analysis")
            if all(artifact is not None for artifact in artifacts):
                publish_bundle_completion(
                    report, identity, [artifact for artifact in artifacts if artifact is not None]
                )
        return success


def _generate_dataset_report_unlocked(
    input_path,
    file_extension=".csv",
    low_memory=None,
    output_filename: str | None = None,
    config: dict | None = None,
    artifacts: list[Path | None] | None = None,
    manifest=None,
    decision=None,
):
    """
    Generate a CSV report for the specified input path.
    The Dataset Name column will include subdirectories if present.

    :param input_path: Directory or file path containing the dataset.
    :param file_extension: File extension to filter (default: .csv).
    :param low_memory: Whether to use low memory mode when loading CSVs (default: True).
    :param output_filename: Name of the CSV file to save the report.
    :param config: Optional configuration dictionary for resolving paths and settings.
    :return: True if the report was generated successfully, False otherwise.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        report_rows = []  # List to store report rows
        sorted_matching_files = []  # List to store matching files
        preprocessing_metrics: list[dict] = []  # Collect per-file preprocessing metric dictionaries.

        sorted_matching_files, base_dir = collect_report_input_files(
            input_path, file_extension, config
        )  # Collect matching files and resolve base directory from the provided input path

        cfg = config or get_default_config()
        if not sorted_matching_files:  # If no matching files were found
            print(f"{BackgroundColors.RED}No matching {file_extension} files found in: {input_path}{Style.RESET_ALL}")
            return False  # Exit the function

        output_filename = resolve_output_filename(
            output_filename, cfg
        )  # Resolve the output filename, applying config defaults and ensuring a .csv extension

        if manifest is not None and list(map(Path, sorted_matching_files)) != list(manifest):
            raise RuntimeError("Descriptor file list changed during verification")
        headers_map = build_headers_map(
            sorted_matching_files,
            low_memory=low_memory,
            # Build headers map using lightweight header-only reads to avoid loading all datasets into
            # memory simultaneously
        )
        common_features, headers_match_all = compute_common_features(
            headers_map
        )  # Compute shared features and header uniformity flag from the headers-only map

        report = (
            Path(base_dir)
            / cfg.get("paths", {}).get("dataset_description_subdir", "Dataset_Description")
            / output_filename
        )
        code_digest = _descriptor_code_digest()
        shared = [
            low_memory,
            list(headers_map.items()),
            code_digest,
            np.__version__,
            pd.__version__,
            sklearn.__version__,
        ]
        contexts = [
            (candidate, json.dumps([candidate, *shared], default=str, sort_keys=True))
            for candidate in recovery_configs(cfg)
        ]
        progress = tqdm(
            sorted_matching_files,  # Iterate over sorted matching files list
            # Description text remains green and reset styles
            desc=f"{BackgroundColors.GREEN}Processing files{Style.RESET_ALL}",
            unit="file",  # Use file as unit for progress
            ncols=100,  # Fixed progress bar width in characters
            colour="cyan",  # Set progress bar visualization color to cyan
        )  # Create a single in-place progress bar instance
        for idx, filepath in enumerate(progress, 1):  # Process each matching file
            file_basename = os.path.relpath(filepath, base_dir).replace(
                "\\", "/"
            )  # Get the file path relative to base_dir and normalize slashes
            py_dir = os.path.dirname(
                os.path.abspath(__file__)
            )  # Resolve the directory of the running Python file for relative display path computation
            display_path = os.path.relpath(filepath, py_dir).replace(
                "\\", "/"
            )  # Compute path relative to the Python file's directory for display in the progress bar
            colored_desc = (  # Compose colored description using BackgroundColors while keeping length bounded
                f"{BackgroundColors.GREEN}Processing {BackgroundColors.CYAN}{display_path}{Style.RESET_ALL}"
            )
            progress.set_description(
                colored_desc
            )  # Update progress bar description with colored, truncated filename for inline display

            interval = _tsne_options(cfg)["tsne_heartbeat_seconds"]
            source = Path(filepath)
            if decision is not None:
                decision(source)
            plot_dir = source.parent / cfg.get("paths", {}).get("data_separability_subdir", "Data_Separability")
            with _descriptor_stage(display_path, "verify-file", interval):
                if manifest is None:
                    stamp = _input_stamp(source)
                    sha = file_sha256(source.resolve())
                    augmented = get_augmented_sample_count(filepath, cfg)
                else:
                    stamp, sha, augmented = manifest[source]
                    if stamp != _input_stamp(source):
                        raise RuntimeError(f"Input changed before descriptor scan: {source}")
                restored = None
                for candidate, context in contexts:
                    key = hashlib.sha256(f"{context}|{sha}|{augmented}".encode()).hexdigest()
                    current = FileCheckpoint(source, report, key, plot_dir)
                    if candidate is cfg:
                        checkpoint = current  # Never publish new work under a compatibility identity.
                    if artifacts is None:
                        break
                    restored = restore_file(
                        current,
                        candidate,
                        low_memory,
                        headers_map,
                        code_digest,
                        sha,
                        augmented,
                        header=headers_map[filepath],
                    )
                    if restored is not None:
                        checkpoint = current
                        break
            if restored is not None:
                from utils.provenance import record_cache_hit

                record_cache_hit()
                if decision is not None:
                    decision(source, metadata=checkpoint.metadata, reused=True)
                info, metrics = restored
                print(f"[DESCRIPTOR] Reusing verified file {file_basename}", flush=True)
                report_rows.append(info)
                preprocessing_metrics.extend(metrics)
                continue

            with _descriptor_stage(display_path, "stream-statistics", interval):
                stream = _DescriptorCSV(filepath, cfg, sha)
                info = stream.statistics(low_memory, augmented)
            if not info:
                raise ValueError(f"Missing descriptor statistics for {filepath}")
            for name in ("_raw_labels_list", "_raw_class_counts", "_raw_missing_count_by_col"):
                info.pop(name, None)
            enrich_file_info_with_metadata(
                info,
                filepath,
                base_dir,
                headers_map,
                common_features,
                headers_match_all,
                cfg,
                low_memory,
                None,
                stream=stream,
                checkpoint=checkpoint if artifacts is not None else None,
            )
            reused = info.pop("_projection_reused", False)
            incomplete = info.pop("_oom_plot_incomplete", False)
            metrics = []
            append_preprocessing_metrics_safe(filepath, info, metrics, file_basename)
            if artifacts is not None:
                if incomplete:
                    artifacts.append(None)
                elif metrics:
                    with _descriptor_stage(display_path, "checkpoint", interval):
                        if _input_stamp(source) != stamp:
                            raise RuntimeError(f"Input changed during descriptor scan: {source}")
                        if checkpoint.save(info, metrics):
                            print(f"[DESCRIPTOR] Checkpoint saved {file_basename}", flush=True)
            if decision is not None:
                decision(source, metadata=plot_dir / info["t-SNE Metadata"], reused=reused)
            report_rows.append(info)
            preprocessing_metrics.extend(metrics)

        with _descriptor_stage(base_dir, "write-report", _tsne_options(cfg)["tsne_heartbeat_seconds"]):
            success = finalize_and_write_report(
                report_rows, preprocessing_metrics, base_dir, output_filename, config, artifacts
            )
        if success and artifacts is not None:
            plot_subdir = cfg.get("paths", {}).get("data_separability_subdir", "Data_Separability")
            for row in report_rows:
                plots = row.get("t-SNE Plot")
                if not isinstance(plots, tuple):
                    continue
                source = Path(base_dir) / str(row["Dataset Name"])
                if row.get("t-SNE Metadata"):
                    artifacts.append(source.parent / plot_subdir / row["t-SNE Metadata"])
                for plot in plots:
                    if plot:
                        artifacts.append(source.parent / plot_subdir / str(plot))
        return success
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def collect_group_files(paths, file_extension=".csv", config: dict | None = None):
    """
    Collect all matching files for a group of paths.

    :param paths: List of file or directory paths to search.
    :param file_extension: File extension to filter (default: ".csv").
    :param config: Optional configuration dictionary passed to collect_matching_files.
    :return: Sorted list of unique file paths.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Collecting {file_extension} files from specified paths...{Style.RESET_ALL}"
        )  # Output collection message

        rules = input_rules(config or get_default_config())
        files = [filename for root in paths for filename in iter_csv_files(root, rules, file_extension)]

        unique_files = list(set(files))  # Remove duplicates while preserving no particular order

        files_with_size = []  # Prepare list to hold (path, size) tuples for robust sorting
        for f in unique_files:  # Iterate files to resolve their sizes
            try:  # Attempt to get file size and handle any filesystem issues gracefully
                size = os.path.getsize(f)  # Get the file size in bytes for sorting by magnitude
            except Exception:  # If size retrieval fails for any file
                size = 0  # Fallback to zero size to avoid breaking the sort when file is inaccessible
            files_with_size.append((f, size))  # Store tuple of file path and its size for later sorting

        return [
            p for p, _ in sorted(files_with_size, key=lambda x: (-x[1], x[0]))
        ]  # Sort by size descending then by path for determinism
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_group_features(files, low_memory=None):
    """
    Compute common and union features for a list of dataset files.

    :param files: List of dataset file paths
    :param low_memory: Whether to optimize memory when reading CSV headers
    :return: Tuple (common_features_set, union_features_set)
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Computing common and union features for dataset group...{Style.RESET_ALL}"
        )  # Output computation message

        if not files:  # No files, return empty sets
            return set(), set()  # Return empty sets

        headers_map = build_headers_map(files, low_memory=low_memory)  # Build headers map
        common_features, _ = compute_common_features(headers_map)  # Compute common features

        union_features = set()  # Initialize union set
        for cols in headers_map.values():  # Iterate over each file's columns
            if cols:  # If columns exist
                union_features.update(
                    [c.strip().lower() for c in cols]
                )  # Normalize features: strip whitespace and lowercase
        common_features = set(
            [c.strip().lower() for c in common_features]
        )  # Normalize common features: strip whitespace and lowercase

        return set(common_features), union_features  # Return both sets
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def generate_pairwise_report(group_info):
    """
    Generate pairwise comparison rows from group info.

    :param group_info: Dict mapping group_name -> {"files": [...], "common": set(), "union": set()}
    :return: List of dictionaries representing pairwise comparison rows
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        rows = []  # Initialize report row list
        group_names = list(group_info.keys())  # List of group names

        for i in range(len(group_names)):  # Iterate over first group
            for j in range(i + 1, len(group_names)):  # Iterate over second group avoiding duplicates
                a_name, b_name = group_names[i], group_names[j]  # Group names
                a_info, b_info = group_info[a_name], group_info[b_name]  # Group info

                if not a_info["files"] and not b_info["files"]:  # Skip if both have no files
                    continue  # Proceed to next pair

                common_between = sorted(a_info["union"] & b_info["union"])  # Features common to both groups
                extras_a = sorted(a_info["union"] - b_info["union"])  # Features in A not in B
                extras_b = sorted(b_info["union"] - a_info["union"])  # Features in B not in A

                n_common = int(len(common_between))  # Integer count of common features
                n_extra_a = int(len(extras_a))  # Integer count of extra features in A
                n_extra_b = int(len(extras_b))  # Integer count of extra features in B

                row = {  # Construct row dictionary
                    "Dataset A": a_name,  # First dataset group name
                    "Dataset B": b_name,  # Second dataset group name
                    "Files in A": len(a_info["files"]),  # Number of files in A
                    "Files in B": len(b_info["files"]),  # Number of files in B
                    "N Common Features": n_common,  # Integer count of common features between A and B
                    "Common Features (A ∩ B)": ", ".join(common_between) or "None",  # Common features between A and B
                    "N Extra Features in A": n_extra_a,  # Integer count of extra features present in A but not in B
                    "Extra Features in A (A \\ B)": ", ".join(extras_a) or "None",  # Extra features in A
                    "N Extra Features in B": n_extra_b,  # Integer count of extra features present in B but not in A
                    "Extra Features in B (B \\ A)": ", ".join(extras_b) or "None",  # Extra features in B
                }

                rows.append(row)  # Append to report rows

        return rows  # Return the list of report rows
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def adjust_rows_for_group(report_rows, group_name):
    """
    Adjust pairwise rows so that the target group always appears as Dataset A.

    :param report_rows: List of dictionaries representing pairwise report rows
    :param group_name: Target group to appear as Dataset A
    :return: List of adjusted report rows
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        adjusted = []  # Initialize adjusted row list

        for row in report_rows:  # Iterate over existing report rows
            if row["Dataset A"] == group_name:  # Already Dataset A
                adjusted.append(dict(row))  # Keep as-is
            elif row["Dataset B"] == group_name:  # Swap A <-> B
                swapped = {  # Construct swapped row
                    "Dataset A": row["Dataset B"],  # Swap Dataset A
                    "Dataset B": row["Dataset A"],  # Swap Dataset B
                    "Files in A": row["Files in B"],  # Swap file counts
                    "Files in B": row["Files in A"],  # Swap file counts
                    "N Common Features": int(
                        row.get("N Common Features", 0)
                    ),  # Keep common feature count unchanged on swap
                    "Common Features (A ∩ B)": row["Common Features (A ∩ B)"],  # Keep common features unchanged on swap
                    "N Extra Features in A": int(
                        row.get("N Extra Features in B", 0)
                    ),  # Swap extra feature count so A count reflects former B count
                    "Extra Features in A (A \\ B)": row[
                        "Extra Features in B (B \\ A)"
                    ],  # Swap extra features so A receives former B extras
                    "N Extra Features in B": int(
                        row.get("N Extra Features in A", 0)
                    ),  # Swap extra feature count so B count reflects former A count
                    "Extra Features in B (B \\ A)": row[
                        "Extra Features in A (A \\ B)"
                    ],  # Swap extra features so B receives former A extras
                }
                adjusted.append(swapped)  # Append swapped row
            else:  # Unrelated row, keep as-is
                adjusted.append(dict(row))  # Keep as-is

        return adjusted  # Return adjusted rows
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def generate_cross_dataset_report(
    datasets_dict, file_extension=".csv", low_memory=None, output_filename=None, config: dict | None = None
):
    """
    Generate a cross-dataset feature-compatibility report comparing dataset
    groups defined in `datasets_dict`. Produces pairwise comparisons between
    dataset groups and writes a CSV report named `Cross_{RESULTS_FILENAME}` by
    default into the `RESULTS_DIR`.

    :param datasets_dict: Dict mapping dataset group name -> list of paths.
    :param file_extension: Extension to search for (default: .csv).
    :param low_memory: Passed to CSV loader when building headers.
    :param output_filename: Optional filename to write; defaults to Cross_{RESULTS_FILENAME}.
    :param config: Optional configuration dictionary for resolving output paths and settings.
    :return: True on success, False otherwise.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        cfg = config or get_default_config()
        if output_filename is None:  # If no output filename is provided
            suffix = cfg.get("dataset_descriptor", {}).get(
                "csv_output_suffix", "_description"
            )  # Get suffix from config or default
            output_filename = (
                f"Cross_{suffix.lstrip('_')}" if suffix else "Cross_dataset_descriptor.csv"
            )  # Build cross filename
        if not output_filename.lower().endswith(".csv"):  # Verify the output filename has a .csv extension
            output_filename = f"{output_filename}.csv"  # Append .csv extension when missing

        group_info = {}  # Map group_name -> {"files": [...], "common": set(), "union": set()}
        for group_name, paths in datasets_dict.items():  # Iterate over dataset groups
            all_files = collect_group_files(paths, file_extension, config=cfg)  # Collect files for this group
            common_features, union_features = compute_group_features(
                all_files, low_memory=low_memory
            )  # Compute features

            group_info[group_name] = {
                "files": all_files,
                "common": set(common_features),
                "union": union_features,
            }  # Store group info

        report_rows = generate_pairwise_report(group_info)  # Generate pairwise report rows
        if not report_rows:  # If no report rows were generated
            return False  # Return False indicating failure

        saved_any = False  # Flag to track if any report was saved
        for group_name, info in group_info.items():  # Iterate over each group
            base_dir = (
                os.path.dirname(os.path.abspath(info["files"][0])) if info["files"] else os.getcwd()
            )  # Base dir from first file or current dir
            adjusted_rows = adjust_rows_for_group(report_rows, group_name)  # Adjust rows for this group
            try:  # Try to write the report
                write_report(adjusted_rows, base_dir, output_filename, config=cfg)  # Write the report
                saved_any = True  # Mark that at least one report was saved
            except Exception as error:  # Preserve nonfatal write failures for other groups
                if is_memory_exhaustion(error):
                    raise

        return saved_any  # Return whether any report was saved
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


def play_sound(cfg=None):
    """
    Play a sound when the program finishes and skip if the operating system is Windows.

    :return: None.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        sound_cfg = cfg.get("sound", {}) if isinstance(cfg, dict) else {}
        sound_file = sound_cfg.get("file", SOUND_FILE)
        sound_cmds = sound_cfg.get("commands", SOUND_COMMANDS)

        current_os = platform.system()  # Get the current operating system
        if current_os == "Windows":  # If the current operating system is Windows
            return  # Do nothing on Windows by default

        if Path(sound_file).is_file():  # If the sound file exists
            if current_os in sound_cmds:  # Use commands from config or defaults
                subprocess.run([*shlex.split(sound_cmds[current_os]), str(sound_file)], timeout=10, check=False)
            else:  # Unknown OS mapping
                print(
                    f"{BackgroundColors.RED}The {BackgroundColors.CYAN}{current_os}{BackgroundColors.RED} is not"
                    f" configured in sound.commands. Please add it!{Style.RESET_ALL}"
                )
        else:  # If the sound file does not exist
            print(
                f"{BackgroundColors.RED}Sound file {BackgroundColors.CYAN}{sound_file}{BackgroundColors.RED} not found."
                f" Make sure the file exists or set 'sound.file' in config.yaml.{Style.RESET_ALL}"
            )
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as error:
        print(f"[WARNING] Could not play completion sound: {error}")


def _dataset_config(config, name):
    section = config["dataset_descriptor"]
    label = section.get("dataset_labels", {}).get(name, section.get("class_column_name", "Label"))
    return {**config, "dataset_descriptor": {**section, "class_column_name": label.strip()}}


def main():
    """
    Main function.

    :return: None.
    """
    if __name__ == "__main__":
        preflight_table_images()  # Verify image output before expensive computation.

    try:  # Wrap full function logic to ensure production-safe monitoring

        cli_args_dict = parse_cli_args()  # Parse CLI arguments and load configuration as dict
        config = get_config(
            file_path=cli_args_dict.get("config", "config.yaml"), cli_args=cli_args_dict
        )  # Load and merge config with CLI overrides
        set_runtime_process_name(
            None, script_path=__file__, config=config
        )  # Re-apply with merged config so config.yaml can override when CLI omitted the process name.

        cli_args_ns = argparse.Namespace(**cli_args_dict)  # Convert dict to Namespace for type safety

        runtime = init_runtime(config)  # Initialize runtime artifacts including the logger

        sys_stdout_old = sys.stdout  # Save original stdout for later restoration
        sys_stderr_old = sys.stderr  # Save original stderr for later restoration
        runtime_logging.redirect_streams(runtime["logger"], sys)

        os.environ["DD_DESCRIPTOR_VERBOSE"] = str(
            runtime.get("verbose", False)
        )  # Export verbosity flag via environment for use in other functions

        print(
            f"{BackgroundColors.CLEAR_TERMINAL}{BackgroundColors.BOLD}{BackgroundColors.GREEN}Welcome to the"
            f" {BackgroundColors.CYAN}Dataset Descriptor{BackgroundColors.GREEN}!{Style.RESET_ALL}"
        )  # Print welcome message
        start_time = datetime.datetime.now()  # Capture program start time

        log_config_sources(config, cli_args_dict)  # Log resolved configuration values with their source
        low_memory = resolve_low_memory(
            cli_args_ns, config
        )  # Determine low memory mode based on CLI and config settings

        setup_telegram_bot(config)  # Use the effective CLI/file configuration for notification policy.
        send_telegram_message(
            TELEGRAM_BOT, [f"Starting Dataset Descriptor at {start_time.strftime('%Y-%m-%d %H:%M:%S')}"]
        )  # Send start notification via Telegram

        datasets = (
            config.get("dataset_descriptor", {}).get("datasets", {}) or config.get("datasets") or {}
        )  # Resolve datasets mapping from config
        results_suffix = config.get("dataset_descriptor", {}).get(
            "csv_output_suffix", "_description"
        )  # Resolve output CSV suffix from config

        summary = SamplingSummary(Path(runtime["results_dir"]) / "TSNE_sampling_summary.csv")
        # Never present a previous run's successes after an interrupted restart.
        summary.publish()
        for dataset_name, paths in datasets.items():  # Iterate over configured dataset entries
            dataset_name = str(dataset_name).strip()  # Normalize dataset name by removing leading/trailing spaces
            verbose_output(
                f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}Processing dataset:"
                f" {BackgroundColors.CYAN}{dataset_name}{Style.RESET_ALL}"
            )  # Log dataset processing start
            safe_dataset_name = dataset_name.replace(" ", "_").replace(
                "/", "_"
            )  # Sanitize dataset name for safe filesystem use and remove leading/trailing spaces

            effective = _dataset_config(config, dataset_name)
            paths = configured_paths(paths, input_rules(effective))
            complete = True
            for dir_path in paths:  # Iterate over all configured paths for this dataset
                dir_path = str(dir_path).strip()  # Normalize directory path by removing leading/trailing spaces
                print(
                    f"{BackgroundColors.GREEN}Location: {BackgroundColors.CYAN}{dir_path}{Style.RESET_ALL}"
                )  # Print current directory path
                if not verify_filepath_exists(dir_path):  # Verify the configured path exists before processing
                    print(
                        f"{BackgroundColors.RED}The specified input path does not exist:"
                        f" {BackgroundColors.CYAN}{dir_path}{Style.RESET_ALL}"
                    )  # Report missing path to terminal
                    complete = False
                    summary.unavailable(dataset_name, dir_path, "Missing input path")
                    continue  # Skip non-existing paths without aborting the full run

                with summary.track_failure(dataset_name, dir_path) as decision:
                    success = generate_dataset_report(
                        dir_path,
                        file_extension=".csv",
                        low_memory=low_memory,
                        output_filename=None,
                        config=effective,
                        decision=decision,
                    )
                if not success:  # Verify whether report generation succeeded
                    complete = False
                    summary.unavailable(dataset_name, dir_path, "Report unavailable")
                    print(
                        f"{BackgroundColors.RED}Failed to generate dataset report for:"
                        f" {BackgroundColors.CYAN}{dir_path}{Style.RESET_ALL}"
                    )  # Report failure for this path
                else:  # Report generation succeeded
                    print(
                        f"{BackgroundColors.GREEN}Report saved for"
                        f" {BackgroundColors.CYAN}{safe_dataset_name}{BackgroundColors.GREEN} ->"
                        f" {BackgroundColors.CYAN}{results_suffix}{Style.RESET_ALL}"
                    )  # Confirm successful report save

            if paths and effective["dataset_descriptor"].get("dataset_tsne", True):
                with summary.track_failure(dataset_name, "pooled", mode="pooled") as decision:
                    records = run_group(
                        dataset_name,
                        [str(path).strip() for path in paths],
                        effective,
                        sys.modules[__name__],
                        complete=complete,
                        decision=decision,
                    )
                if not records:
                    for mode in ("binary", "multiclass"):
                        summary.unavailable(dataset_name, "pooled", "Incomplete dataset inputs", mode)
            summary.publish()

        if (
            config.get("execution", {}).get("cross_dataset_validate", True) and len(datasets) > 1
        ):  # Verify cross-dataset validation is enabled and multiple datasets are configured
            try:  # Attempt cross-dataset validation with graceful failure handling
                send_telegram_message(
                    TELEGRAM_BOT, "Starting cross-dataset validation..."
                )  # Notify cross-dataset validation start via Telegram
                success = generate_cross_dataset_report(
                    datasets, file_extension=".csv", low_memory=low_memory, config=config
                )  # Generate pairwise cross-dataset feature compatibility report
                if success:  # Verify whether cross-dataset report was saved
                    print(
                        f"{BackgroundColors.GREEN}Cross-dataset report saved ->"
                        f" {BackgroundColors.CYAN}Cross_{results_suffix.lstrip('_')}{Style.RESET_ALL}"
                    )  # Confirm successful cross-dataset report save
                else:  # Cross-dataset report generation produced no output
                    print(
                        f"{BackgroundColors.YELLOW}No cross-dataset comparisons generated (no files"
                        f" found).{Style.RESET_ALL}"
                    )  # Warn when no output was produced
            except Exception as e:  # Catch cross-dataset validation errors to avoid aborting the main run
                if is_memory_exhaustion(e):
                    raise
                print(
                    f"{BackgroundColors.RED}Cross-dataset validation failed: {e}{Style.RESET_ALL}"
                )  # Report cross-dataset validation failure without re-raising

        sys.stdout = sys_stdout_old  # Restore original stdout after logging session
        sys.stderr = sys_stderr_old  # Restore original stderr after logging session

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
            f"Dataset Descriptor finished. Execution time: {calculate_execution_time(start_time, finish_time)}",
        )  # Send Telegram message about program completion

        if config.get("execution", {}).get("play_sound", True):
            play_sound(config)

        # Finalize child processes and tracked shared resources before interpreter shutdown
        finalize_multiprocessing_resources()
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
        configure_multiprocessing_startup()  # Configure multiprocessing start method once before executing main flow
        main()  # Call the main function
    except Exception as e:  # Catch any unhandled exception from main
        print(str(e))  # Print the exception message to terminal for logs
        try:  # Attempt to send full exception via Telegram
            send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback and message
        except Exception:  # If sending the notification fails, print traceback to stderr
            traceback.print_exc()  # Print full traceback to stderr as final fallback
        exit_if_memory_exhaustion(e)
        raise  # Re-raise to avoid silent failure and preserve original crash behavior
