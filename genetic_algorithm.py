"""
================================================================================
Genetic Algorithm Feature Selection (genetic_algorithm.py)
================================================================================
Author      : Breno Farias da Silva
Created     : 2025-10-07

Purpose:
    Runs a DEAP-based genetic algorithm to perform feature selection for
    classification tasks. The pipeline includes dataset loading and cleaning,
    scaling, GA setup and execution, fitness evaluation (RandomForest by
    default), and result export/analysis (CSV summaries, feature boxplots,
    and optional Telegram notifications).

Highlights:
    - Binary-mask GA using DEAP with configurable population sweep support
    - Fitness returns multi-metrics: accuracy, precision, recall, F1, FPR, FNR
    - Exports consolidated results to Feature_Analysis/ and saves plots
    - Optional Telegram progress notifications and background resource monitor
    - Fully externally configurable via config files, CLI args, or programmatic calls

Configuration:
    ALL execution parameters are externally configurable through:
    1. Configuration file (config.yaml or .env) - PRIMARY method
    2. Command-line arguments - Override config file values
    3. Programmatic execution - Pass config dictionary to run_genetic_algorithm()

    Configuration priority: CLI args > config file > defaults
    See config.yaml.example and CONFIGURATION_GUIDE.md for details.

Usage:
    CLI with configuration file:
        python genetic_algorithm.py --config config.yaml --csv-path ./data.csv

    CLI with arguments only:
        python genetic_algorithm.py --runs 10 --n-generations 300 --verbose

    Programmatic execution:
        from genetic_algorithm import run_genetic_algorithm, get_default_config
        config = get_default_config()
        config["execution"]["runs"] = 10
        results = run_genetic_algorithm(config=config, csv_path="./data.csv")

Outputs:
    - Feature_Analysis/Genetic_Algorithm_Results.csv (consolidated results)
    - Per-dataset feature summaries and boxplots in Feature_Analysis/
    - Optional convergence plots and model artifacts

Dependencies:
    Python >= 3.9 and: pandas, numpy, scikit-learn, deap, tqdm, matplotlib,
    seaborn, colorama, pyyaml. Optional: psutil, python-telegram-bot, python-dotenv.
"""

if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle

        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass

if __name__ == "__main__":
    from utils.oom_supervisor import maybe_supervise

    def _ga_oom_recovery_allowed(config, arguments):
        import argparse

        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--no-resume", action="store_true")
        parsed, _ = parser.parse_known_args(arguments)
        execution = config.get("execution", {})
        return not parsed.no_resume and isinstance(execution, dict) and execution.get("resume_progress", True) is True

    maybe_supervise(
        __file__,
        "genetic_algorithm",
        recovery_allowed=_ga_oom_recovery_allowed,
        default_config_paths=("config.yaml", "config.yml", ".env"),
    )


from utils import notification_context
from utils.oom_artifact import record_validated_recovery
from utils import dataset_preprocessing
from utils import dataset_readers
from utils import file_discovery
from utils import feature_names
from utils import dataframe_reporting
from utils import runtime_logging
from utils import configuration
from utils.oom_policy import add_oom_recovery_arguments
from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV
from utils.oom_supervisor import exit_if_memory_exhaustion
import argparse  # For command-line argument parsing
import csv  # For writing metrics/features CSVs
from utils import runtime_timing
from utils import dataset_paths
from utils import numeric_formatting
from utils import run_metadata
from utils.table_images import (
    preflight_table_images,
    render_table_image,
)  # Shared venv-local browser setup and PNG export
import datetime  # For timestamping
import glob  # For file pattern matching
import hashlib  # noqa: F401 - retained for the module's historical import namespace
import json  # For structured JSON output and parsing
import matplotlib.pyplot as plt  # For plotting graphs
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version as package_version
import tempfile
from threadpoolctl import threadpool_limits
from utils.ga_dashboard import publish_generation
from utils.ga_performance import (
    ordered_tree_probabilities,
    reserved_results,
    write_shared_splits,
    load_shared_splits,
    cpu_quota_limit,
    fit_with_reserved_jobs,
)
from utils.ga_execution import (
    FitnessStore,
    array_digest,
    atomic_pickle,
    evaluate_batch,
    file_digest,
    identity,
    hybrid_jobs,
    migrate_v2_recovery,
    run_state_id,
    verified_v2_sources,
    verified_hybrid_sources,
    read_hybrid_manifest,
    verify_snapshot_file,
    semantic_sources,
    legacy_raw_v3_sources,
    RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS,
)
import multiprocessing  # For parallel fitness evaluation
import numpy as np  # For numerical operations
import os  # For running a command in the terminal
import pandas as pd  # For data manipulation
from pandas.io.formats.style import Styler  # Explicit import: pandas loads this namespace lazily
import pickle  # For caching preprocessed data
import platform  # For getting the operating system name
import random  # For random number generation
import re  # For sanitizing filenames
import seaborn as sns  # For enhanced plotting
import shutil  # For verifying disk usage
import subprocess  # For running small system commands (sysctl/wmic)
import sys  # For system-specific parameters and functions
import traceback  # For formatting and printing exception tracebacks
import telegram_bot as telegram_module  # For setting Telegram prefix and device info
import threading  # For optional background resource monitor
import time  # For measuring execution time
import yaml  # For system-specific parameters and functions
from colorama import Style  # For coloring the terminal
from deap import algorithms, base, creator, tools  # For the genetic algorithm
from dotenv import dotenv_values  # Import dotenv parser
from functools import lru_cache, partial  # For creating partial functions
from joblib import dump, load  # For exporting and importing models
from Logger import Logger, SAO_PAULO_TIMEZONE_NAME  # For logging output to both terminal and file
from pathlib import Path  # For handling file paths
from sklearn.ensemble import RandomForestClassifier  # For the machine learning model
from sklearn.metrics import (  # For model evaluation
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split  # For splitting the dataset and cross-validation
from sklearn.preprocessing import StandardScaler  # For feature scaling
from telegram_bot import (
    TelegramBot,
    accept_telegram_message,
    send_exception_via_telegram,
    send_telegram_message,
    setup_global_exception_hook,
)  # For Telegram notifications
from utils.runtime_progress import DurableTqdm as tqdm  # For progress bars
from typing import Any, Callable, Union, cast  # For type hints
from utils.process_name import (
    resolve_runtime_process_name,
    set_runtime_process_name,
)  # Apply optional htop-visible process identities.

psutil = (
    __import__("psutil") if __import__("importlib").util.find_spec("psutil") else None
)  # Import psutil if available, otherwise set to None


# Macros:
class BackgroundColors:  # Colors for the terminal
    CYAN = "\033[96m"  # Cyan
    GREEN = "\033[92m"  # Green
    YELLOW = "\033[93m"  # Yellow
    RED = "\033[91m"  # Red
    BOLD = "\033[1m"  # Bold
    UNDERLINE = "\033[4m"  # Underline
    CLEAR_TERMINAL = "\033[H\033[J"  # Clear the terminal


# Global Configuration (initialized from config file/CLI/defaults):
CONFIG: dict[str, Any] = {}  # Global configuration dictionary (initialized in main/run_genetic_algorithm)

# Runtime State Variables (DO NOT configure these):
CPU_PROCESSES = None  # Number of CPU processes for multiprocessing (dynamically updated by monitor)
CURRENT_RUNTIME_PROCESS_NAME = None  # Preserve one exact resolved runtime title for pool-worker reuse.
GA_GENERATIONS_COMPLETED = 0  # Updated by GA loop to inform monitor when some generations have run
RESOURCE_MONITOR_LAST_FILE = None  # Path of the file currently being processed (monitor uses this)
RESOURCE_MONITOR_UPDATED_FOR_CURRENT_FILE = False  # Whether monitor already applied an update for the current file

# Telegram Bot Setup:
TELEGRAM_BOT = None  # Global Telegram bot instance (initialized in setup_telegram_bot)

# Logger Setup:
logger = None  # Global logger instance (initialized in initialize_logger)

GA_FITNESS_ID = None
GA_RUN_ID = None
GA_STORE = None
GA_WORKER_DATA = None  # type: Any
GA_CV_SPLITS = None
GA_ACTIVE_WORKERS = None
GA_WORKER_LIMIT = None
GA_HYBRID_BUDGET = None
GA_HYBRID_TARGET = None
GA_RESERVED_JOBS = None
GA_RESERVED_SLOT = None
GA_QUOTAS = None
GA_COORDINATOR_BUDGET = None
GA_BATCH_ACTIVE = False

LAST_RESOLVED_N_JOBS = None  # Cache the last resolved n_jobs to avoid noisy repeated prints during GA loops


def init_pool_process_name(runtime_process_name=None):
    """
    Re-apply the parent-selected runtime process title inside multiprocessing pool children.

    :param runtime_process_name: Resolved parent runtime process title.
    :return: None.
    """

    if runtime_process_name is not None:  # Re-apply only when the parent resolved an exact runtime title.
        set_runtime_process_name(
            runtime_process_name
        )  # Prevent pool workers from showing generic import-time titles in htop.


# Fitness Cache:
fitness_cache = {}  # type: dict[tuple[int, ...], tuple[float, ...]]
fitness_cache_lock = threading.Lock()  # Thread lock for fitness cache

# Thread Locks for Global Variables:
global_state_lock = threading.Lock()  # Lock for CPU_PROCESSES, GA_GENERATIONS_COMPLETED, etc.
csv_write_lock = threading.Lock()  # Lock for CSV write operations to prevent race conditions

# Functions Definitions:


setup_global_exception_hook()  # Set up global exception hook to catch unhandled exceptions and send Telegram alerts


def parse_cli_args():
    """
    Parse command-line arguments for genetic algorithm configuration.

    :return: Namespace object containing parsed arguments
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        parser = argparse.ArgumentParser(
            description="Genetic Algorithm for Feature Selection",
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )  # Create argument parser

        parser.add_argument("--csv-path", type=str, help="Path to CSV dataset file or directory")  # CSV path argument
        parser.add_argument("--files-to-ignore", type=str, nargs="*", help="List of files to ignore")  # Files to ignore
        parser.add_argument("--test-size", type=float, help="Test set size (0.0-1.0)")  # Test size argument

        parser.add_argument("--verbose", action="store_true", help="Enable verbose output")  # Verbose flag
        parser.add_argument("--runs", type=int, help="Number of GA runs")  # Number of runs
        parser.add_argument(
            "--skip-train", action="store_true", help="Skip training if model exists"
        )  # Skip training flag
        parser.add_argument(
            "--no-resume", action="store_true", help="Disable progress resumption"
        )  # Disable resume flag
        add_oom_recovery_arguments(parser)
        parser.add_argument("--no-sound", action="store_true", help="Disable sound notification")  # Disable sound flag

        parser.add_argument("--n-generations", type=int, help="Number of GA generations")  # Generations argument
        parser.add_argument("--min-pop", type=int, help="Minimum population size")  # Minimum population
        parser.add_argument("--max-pop", type=int, help="Maximum population size")  # Maximum population
        parser.add_argument("--cxpb", type=float, help="Crossover probability")  # Crossover probability
        parser.add_argument("--mutpb", type=float, help="Mutation probability")  # Mutation probability

        parser.add_argument("--cv-folds", type=int, help="Number of cross-validation folds")  # CV folds argument

        parser.add_argument(
            "--early-stop-acc", type=float, help="Early stop accuracy threshold"
        )  # Early stop threshold
        parser.add_argument("--early-stop-folds", type=int, help="Early stop folds")  # Early stop folds
        parser.add_argument("--early-stop-gens", type=int, help="Early stop generations")  # Early stop generations

        parser.add_argument("--n-jobs", type=int, help="Number of parallel jobs (-1 for all)")  # N jobs argument
        parser.add_argument("--cpu-processes", type=int, help="Initial CPU processes")  # CPU processes argument
        parser.add_argument(
            "--hybrid-cpu-budget",
            type=int,
            help="Total RF job budget across concurrent GA masks; reallocate between folds",
        )
        parser.add_argument(
            "--ga-performance-candidate",
            action="store_true",
            help="Opt in to experimental GA performance execution; validate before production",
        )
        parser.add_argument(
            "--migrate-ga-hybrid-from", help="Stopped approved hybrid recovery snapshot (after validation)"
        )
        parser.add_argument(
            "--migrate-ga-v2-from", help="Stopped v2 recovery backup containing source snapshots and ga_progress"
        )

        parser.add_argument(
            "--telegram-progress-pct",
            type=int,
            help="Send Telegram progress updates every N percent of generations (default from config)",
        )  # Telegram progress percent

        parser.add_argument("--no-monitor", action="store_true", help="Disable resource monitoring")  # Disable monitor
        parser.add_argument("--monitor-interval", type=int, help="Monitor interval in seconds")  # Monitor interval

        parser.add_argument("--config", type=str, help="Path to configuration file (YAML or .env)")  # Config file path
        parser.add_argument(
            "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
        )  # Allow concurrent runs to have distinct operating-system identities.
        parser.add_argument(
            "--results_dir",
            type=str,
            help="Override results directory for GA exports (overrides genetic_algorithm.export.results_dir)",
        )
        parser.add_argument(
            "--results_filename",
            type=str,
            help="Override results filename for GA exports (overrides genetic_algorithm.export.results_filename)",
        )

        cli_args = parser.parse_args()  # Parse the genetic-algorithm arguments.
        set_runtime_process_name(
            cli_args.process_name, script_path=__file__
        )  # Apply the generated htop identity before configuration and logging initialization.
        return cli_args  # Return the parsed arguments after runtime naming.
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_genetic_algorithm_defaults():
    """
    Build and return the default "genetic_algorithm" configuration sub-tree.

    :return: Dict containing all default genetic algorithm parameters including
             population sizes, crossover/mutation operators, and export settings.
    """

    try:
        return {
            "n_generations": 200,  # Number of generations for GA
            "min_pop": 20,  # Minimum population size
            "max_pop": 20,  # Maximum population size
            "cxpb": 0.5,  # Crossover probability
            "mutpb": 0.01,  # Mutation probability
            "early_stop": {
                "acc_threshold": 0.75,  # Minimum acceptable accuracy for an individual
                "folds": 3,  # Number of folds to verify before early stopping
                "generations": 10,  # Number of generations without improvement before early stop
            },  # Early stopping criteria for the genetic algorithm
            "cross_validation": {
                "n_folds": 10,  # Number of cross-validation folds
            },  # Cross-validation settings for fitness evaluation
            "multiprocessing": {
                "n_jobs": -1,  # Number of parallel jobs for the estimator (-1 uses all processors)
                "cpu_processes": None,  # Initial number of GA worker processes; None uses all available CPUs
                "hybrid_cpu_budget": None,  # Opt-in bounded hybrid parallelism
                "performance_candidate": False,
                "migrate_hybrid_from": None,
                "migrate_v2_from": None,  # Explicit one-time compatible recovery migration
            },  # Parallelism settings for GA and estimator
            "resource_monitor": build_resource_monitor_defaults(),  # Default resource monitor configuration
            "model": {
                "estimator": "RandomForestClassifier",  # Default estimator for GA fitness evaluation
                "random_state": None,  # Random state for reproducibility (None for non-deterministic)
            },  # Estimator model settings
            "caching": {
                "enabled": True,  # Enable fitness caching
                "pickle_protocol": pickle.HIGHEST_PROTOCOL,  # Pickle protocol to use when saving state
            },  # Fitness result caching settings
            "progress": {
                "state_dir_name": "ga_progress",  # Subfolder under Feature_Analysis to store progress files
            },  # Progress persistence settings
            "export": {
                "results_dir": "Feature_Analysis/Genetic_Algorithm",
                "results_filename": "Genetic_Algorithm_Results.csv",
                "results_csv_columns": [
                    "timestamp",
                    "tool",
                    "run_index",
                    "model",
                    "dataset",
                    "hyperparameters",
                    "cv_method",
                    "train_test_split",
                    "scaling",
                    "cv_accuracy",
                    "cv_precision",
                    "cv_recall",
                    "cv_f1_score",
                    "num_features_selected",
                    "test_accuracy",
                    "test_precision",
                    "test_recall",
                    "test_f1_score",
                    "test_fpr",
                    "test_fnr",
                    "feature_extraction_time_s",
                    "training_time_s",
                    "testing_time_s",
                    "elapsed_run_time",
                    "hardware",
                    "best_features",
                    "union_features_across_runs",
                    "rfe_ranking",
                ],
            },  # Export and results CSV settings
        }  # Return default genetic algorithm configuration
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_resource_monitor_defaults():
    """
    Build and return the default "resource_monitor" configuration sub-tree.

    :return: Dict containing all default resource monitor parameters.
    """

    try:
        return {
            "enabled": True,  # Enable resource monitoring
            "interval_seconds": 30,  # Interval between monitoring cycles in seconds
            "reserve_cpu_frac": 0.15,  # Fraction of CPU reserved from worker allocation
            "reserve_mem_frac": 0.15,  # Fraction of memory reserved from worker allocation
            "min_procs": 1,  # Minimum number of processes allowed
            "max_procs": None,  # Maximum number of processes allowed
            "min_gens_before_update": 10,  # Minimum GA generations before updating workers
            "daemon": True,  # Whether the monitoring thread runs as daemon
        }  # Return default resource monitor configuration
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_n_jobs(log=False):
    """Choose RF training jobs without changing prediction accumulation order."""
    if (
        CONFIG.get("genetic_algorithm", {}).get("multiprocessing", {}).get("performance_candidate")
        and GA_RESERVED_JOBS is not None
    ):
        return GA_RESERVED_JOBS
    if (
        CONFIG.get("genetic_algorithm", {}).get("multiprocessing", {}).get("performance_candidate")
        and GA_RESERVED_SLOT is not None
    ):
        return int(GA_QUOTAS[GA_RESERVED_SLOT])
    if GA_HYBRID_TARGET is not None:
        # Target only decreases while a batch is running. Previously started
        # fits have <= the current allocation; no aggregate oversubscription.
        return hybrid_jobs(GA_HYBRID_BUDGET, max(1, GA_HYBRID_TARGET.value))
    configured = int(CONFIG.get("genetic_algorithm", {}).get("multiprocessing", {}).get("n_jobs", -1))
    if configured == 0 or configured < -1:
        raise ValueError("--n-jobs must be -1 or positive")
    workers = GA_ACTIVE_WORKERS if GA_ACTIVE_WORKERS is not None else CPU_PROCESSES
    return 1 if workers is not None and workers > 1 else configured


def get_default_config():
    """
    Returns the default configuration dictionary for the genetic algorithm.

    :return: Dictionary containing all default configuration parameters
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return {
            "execution": {
                "verbose": False,  # Set to True to output verbose messages
                "skip_train_if_model_exists": False,  # If True, try loading exported models instead of retraining
                "runs": 5,  # Number of runs for Genetic Algorithm analysis
                "resume_progress": True,  # When True, attempt to resume progress from saved state files
                "progress_save_interval": 10,  # Legacy setting: GA now checkpoints every generation
                "play_sound": True,  # Set to True to play a sound when the program finishes
            },
            "telegram": {
                "enabled": True,  # Enable Telegram progress notifications
                "progress_pct": 10,  # Send Telegram updates every N percent of total generations (default 10%)
            },
            "dataset": {
                "files_to_ignore": [],  # List of files to ignore during processing
                "test_size": 0.2,  # Test set size for train-test split
                "min_test_fraction": 0.05,  # Minimum acceptable test fraction
                "max_test_fraction": 0.50,  # Maximum acceptable test fraction
                "remove_zero_variance": True,  # Remove zero-variance features during preprocessing
            },
            # Includes early stop, CV, multiprocessing, monitoring, model, cache, progress, and export defaults.
            "genetic_algorithm": build_genetic_algorithm_defaults(),
            "sound": {
                "commands": {  # The commands to play a sound for each operating system
                    "Darwin": "afplay",
                    "Linux": "aplay",
                    "Windows": "start",
                },
                "file": "./.assets/Sounds/NotificationSound.wav",  # The path to the sound file
            },
            "paths": {
                "datasets_dir": None,  # Directory containing datasets (None for auto-detect)
                "output_dir": "Feature_Analysis",  # Output directory for results
                "logs_dir": "./Logs",  # Directory for log files
            },
        }  # Return the default configuration dictionary
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_config_file(config_path=None):
    """
    Load configuration from YAML or .env file.

    :param config_path: Path to configuration file (None for auto-detect)
    :return: Dictionary with loaded configuration or empty dict if not found
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if config_path is None:  # If no path provided, try default locations
            possible_paths = ["config.yaml", "config.yml", ".env"]  # List of possible config file paths
            for path in possible_paths:  # Iterate through possible paths
                if verify_filepath_exists(path):  # Verify if file exists
                    config_path = path  # Use this path
                    break  # Stop searching

        if config_path is None or not verify_filepath_exists(config_path):  # If no config file found
            return {}  # Return empty dictionary

        try:  # Attempt to load the configuration file
            with open(config_path, "r") as f:  # Open configuration file
                if config_path.endswith((".yaml", ".yml")):  # If YAML file
                    return configuration.parse_yaml(f, yaml.safe_load)  # Load and return YAML content
                elif config_path.endswith(".env"):  # If .env file
                    return dotenv_values(config_path)  # Load and return .env content
        except Exception as e:  # If loading fails
            print(
                f"{BackgroundColors.YELLOW}Warning: Failed to load config from {config_path}: {e}{Style.RESET_ALL}"
            )  # Output warning
            return {}  # Return empty dictionary

        return {}  # Return empty dictionary as fallback
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def deep_merge_dicts(base, override):
    """
    Recursively merge override dictionary into base dictionary.

    :param base: Base dictionary
    :param override: Override dictionary
    :return: Merged dictionary
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return configuration.merge_dicts(base, override, deep_merge_dicts, copy_method=True)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def apply_cli_execution_overrides(config, cli_args):
    """
    Apply CLI execution-related overrides to the merged configuration.

    Handles: verbose, runs, skip_train, no_resume, no_sound.

    :param config: Configuration dictionary to modify in-place.
    :param cli_args: Parsed CLI arguments namespace.
    :return: None
    """

    try:
        if cli_args.verbose:  # If verbose flag set
            config["execution"]["verbose"] = True  # Enable verbose mode

        if cli_args.runs is not None:  # If runs specified
            config["execution"]["runs"] = cli_args.runs  # Override runs

        if cli_args.skip_train:  # If skip train flag set
            config["execution"]["skip_train_if_model_exists"] = True  # Enable skip training

        if cli_args.no_resume:  # If no resume flag set
            config["execution"]["resume_progress"] = False  # Disable resume

        if cli_args.no_sound:  # If no sound flag set
            config["execution"]["play_sound"] = False  # Disable sound
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def apply_cli_ga_and_dataset_overrides(config, cli_args):
    """
    Apply CLI genetic algorithm and dataset overrides to the merged configuration.

    Handles: files_to_ignore, test_size, n_generations, min_pop, max_pop, cxpb, mutpb, cv_folds.

    :param config: Configuration dictionary to modify in-place.
    :param cli_args: Parsed CLI arguments namespace.
    :return: None
    """

    try:
        if cli_args.files_to_ignore is not None:  # If files to ignore specified
            config["dataset"]["files_to_ignore"] = cli_args.files_to_ignore  # Override files to ignore

        if cli_args.test_size is not None:  # If test size specified
            config["dataset"]["test_size"] = cli_args.test_size  # Override test size

        if cli_args.n_generations is not None:  # If generations specified
            config["genetic_algorithm"]["n_generations"] = cli_args.n_generations  # Override generations

        if cli_args.min_pop is not None:  # If min population specified
            config["genetic_algorithm"]["min_pop"] = cli_args.min_pop  # Override min population

        if cli_args.max_pop is not None:  # If max population specified
            config["genetic_algorithm"]["max_pop"] = cli_args.max_pop  # Override max population

        if cli_args.cxpb is not None:  # If crossover probability specified
            config["genetic_algorithm"]["cxpb"] = cli_args.cxpb  # Override crossover probability

        if cli_args.mutpb is not None:  # If mutation probability specified
            config["genetic_algorithm"]["mutpb"] = cli_args.mutpb  # Override mutation probability

        if cli_args.cv_folds is not None:  # If CV folds specified
            config["genetic_algorithm"]["cross_validation"]["n_folds"] = cli_args.cv_folds  # Override CV folds
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def apply_cli_infrastructure_overrides(config, cli_args):
    """
    Apply CLI infrastructure-related overrides to the merged configuration.

    Handles: early_stop_acc, early_stop_folds, early_stop_gens, n_jobs,
    cpu_processes, no_monitor, monitor_interval, telegram_progress_pct,
    results_dir, results_filename.

    :param config: Configuration dictionary to modify in-place.
    :param cli_args: Parsed CLI arguments namespace.
    :return: None
    """

    try:
        if cli_args.early_stop_acc is not None:  # If early stop accuracy specified
            config["genetic_algorithm"]["early_stop"][
                "acc_threshold"
            ] = cli_args.early_stop_acc  # Override early stop threshold

        if cli_args.early_stop_folds is not None:  # If early stop folds specified
            config["genetic_algorithm"]["early_stop"]["folds"] = cli_args.early_stop_folds  # Override early stop folds

        if cli_args.early_stop_gens is not None:  # If early stop generations specified
            config["genetic_algorithm"]["early_stop"][
                "generations"
            ] = cli_args.early_stop_gens  # Override early stop generations

        if cli_args.n_jobs is not None:  # If n jobs specified
            config["genetic_algorithm"]["multiprocessing"]["n_jobs"] = cli_args.n_jobs  # Override n jobs

        if cli_args.cpu_processes is not None:  # If CPU processes specified
            config["genetic_algorithm"]["multiprocessing"][
                "cpu_processes"
            ] = cli_args.cpu_processes  # Override CPU processes

        if getattr(cli_args, "hybrid_cpu_budget", None) is not None:
            config["genetic_algorithm"]["multiprocessing"]["hybrid_cpu_budget"] = cli_args.hybrid_cpu_budget
        if getattr(cli_args, "ga_performance_candidate", False):
            config["genetic_algorithm"]["multiprocessing"]["performance_candidate"] = True
        if getattr(cli_args, "migrate_ga_hybrid_from", None) is not None:
            config["genetic_algorithm"]["multiprocessing"]["migrate_hybrid_from"] = cli_args.migrate_ga_hybrid_from
        if getattr(cli_args, "migrate_ga_v2_from", None) is not None:
            config["genetic_algorithm"]["multiprocessing"]["migrate_v2_from"] = cli_args.migrate_ga_v2_from

        if cli_args.no_monitor:  # If no monitor flag set
            config["genetic_algorithm"]["resource_monitor"]["enabled"] = False  # Disable resource monitor

        if cli_args.monitor_interval is not None:  # If monitor interval specified
            config["genetic_algorithm"]["resource_monitor"][
                "interval_seconds"
            ] = cli_args.monitor_interval  # Override monitor interval

        if (
            hasattr(cli_args, "telegram_progress_pct") and cli_args.telegram_progress_pct is not None
        ):  # If Telegram progress percent override provided
            try:  # Try to parse Telegram progress percentage
                config["telegram"]["progress_pct"] = int(
                    cli_args.telegram_progress_pct
                )  # Override Telegram notification threshold
            except Exception:  # If parsing fails
                pass  # Keep existing value

        if (
            hasattr(cli_args, "results_dir") and cli_args.results_dir is not None
        ):  # If results directory override provided
            config.setdefault("genetic_algorithm", {}).setdefault("export", {})[
                "results_dir"
            ] = cli_args.results_dir  # Override GA export results directory
        if (
            hasattr(cli_args, "results_filename") and cli_args.results_filename is not None
        ):  # If results filename override provided
            config.setdefault("genetic_algorithm", {}).setdefault("export", {})[
                "results_filename"
            ] = cli_args.results_filename  # Override GA export results filename
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def merge_configs(defaults, file_config, cli_args):
    """
    Merge configuration from defaults, config file, and CLI arguments.
    Priority: CLI args > config file > defaults.

    :param defaults: Default configuration dictionary
    :param file_config: Configuration loaded from file
    :param cli_args: Parsed command-line arguments
    :return: Merged configuration dictionary
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        config = deep_merge_dicts(defaults, file_config)  # Start with defaults, merge file config

        apply_cli_execution_overrides(
            config, cli_args
        )  # Apply verbose, runs, skip_train, no_resume, no_sound overrides
        apply_cli_ga_and_dataset_overrides(
            config, cli_args
        )  # Apply files_to_ignore, test_size, GA params, cv_folds overrides
        apply_cli_infrastructure_overrides(
            config, cli_args
        )  # Apply early_stop, multiprocessing, monitor, telegram, results overrides

        return config  # Return merged configuration
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def initialize_config(config_path=None, cli_args=None):
    """
    Initialize global configuration from defaults, file, and CLI arguments.

    :param config_path: Path to configuration file (None for auto-detect)
    :param cli_args: Parsed CLI arguments (None to parse from sys.argv)
    :return: Merged configuration dictionary
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        defaults = get_default_config()  # Get default configuration
        file_config = load_config_file(config_path)  # Load configuration from file

        if cli_args is None:  # If no CLI args provided
            cli_args = parse_cli_args()  # Parse from command line

        config = merge_configs(defaults, file_config, cli_args)  # Merge all configuration sources

        return config  # Return final configuration
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def initialize_logger(config):
    """
    Initialize the logger based on configuration.

    :param config: Configuration dictionary
    :return: Logger instance
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        logs_dir = config["paths"]["logs_dir"]  # Get logs directory from config
        log_file = f"{logs_dir}/{Path(__file__).stem}.log"  # Construct log file path

        logger_instance = Logger(
            log_file,
            clean=os.environ.get(AUTO_RESTART_ATTEMPT_ENV, "0") == "0",
            timestamp_timezone=SAO_PAULO_TIMEZONE_NAME,
        )  # Create logger instance
        runtime_logging.redirect_streams(logger_instance, sys)

        return logger_instance  # Return logger instance
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def verbose_output(true_string="", false_string=""):
    """
    Output a message if the VERBOSE constant is set to True.

    :param true_string: The string to be outputted if the VERBOSE constant is set to True.
    :param false_string: The string to be outputted if the VERBOSE constant is set to False.
    :return: None.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        global CONFIG  # noqa: F824 - retain the established global declaration

        verbose = (
            CONFIG.get("execution", {}).get("verbose", False) if CONFIG else False
        )  # Get verbose setting from config

        runtime_logging.emit_verbose(verbose, true_string, false_string, print)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def verify_dot_env_file():
    """
    Verify if the .env file exists in the current directory.

    :return: True if the .env file exists, False otherwise.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return dataset_paths.verify_env_file(__file__, Path, print, BackgroundColors, Style)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def setup_telegram_bot(config=None):
    """
    Set up the Telegram bot for progress messages.

    :param config: Effective shared notification configuration, or the active script configuration.
    :return: None.
    """

    global TELEGRAM_BOT
    previous_bot = TELEGRAM_BOT
    TELEGRAM_BOT = None
    if getattr(telegram_module, "TELEGRAM_BOT", None) is previous_bot:
        telegram_module.TELEGRAM_BOT = None
    config = CONFIG if config is None else config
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
                f"{BackgroundColors.RED}Failed to initialize Telegram bot: {str(e)}{Style.RESET_ALL}"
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


def load_exported_artifacts(csv_path):
    """
    Attempt to locate and load latest exported model, scaler and features for csv_path.

    :param csv_path: original dataset path used to name exported artifacts
    :return: (model, scaler, features, params) or None if not found
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Attempting to load exported model artifacts for dataset:"
            f" {BackgroundColors.CYAN}{csv_path}{Style.RESET_ALL}"
        )  # Output the verbose message

        ga_export_cfg = CONFIG.get("genetic_algorithm", {}).get("export", {})
        ga_results_dir_raw = ga_export_cfg.get("results_dir") or os.path.join("Feature_Analysis", "Genetic_Algorithm")
        if os.path.isabs(ga_results_dir_raw):
            ga_results_dir_resolved = os.path.abspath(os.path.expanduser(ga_results_dir_raw))
        else:
            ga_results_dir_resolved = os.path.abspath(
                os.path.expanduser(os.path.join(os.path.dirname(csv_path) or ".", ga_results_dir_raw))
            )
        models_dir = os.path.join(ga_results_dir_resolved, "Models")  # Construct path to models directory
        if not os.path.isdir(models_dir):  # Verify if models directory exists
            return None  # Return None if directory doesn't exist
        base_name = re.sub(
            r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(csv_path))[0]
        )  # Sanitize dataset basename for filename
        pattern = os.path.join(models_dir, f"GA-{base_name}-*-model.joblib")  # Build glob pattern to find model files
        candidates = glob.glob(pattern)  # Search for matching model files
        if not candidates:  # Verify if any models were found
            return None  # Return None if no models found
        latest_model = max(candidates, key=os.path.getmtime)  # Select most recently modified model file
        scaler_path = latest_model.replace("-model.joblib", "-scaler.joblib")  # Derive scaler file path from model path
        features_path = latest_model.replace(
            "-model.joblib", "-features.json"
        )  # Derive features file path from model path
        params_path = latest_model.replace("-model.joblib", "-params.json")  # Derive params file path from model path
        if not (
            verify_filepath_exists(scaler_path) and verify_filepath_exists(features_path)
        ):  # Verify both scaler and features files exist
            return None  # Return None if required files are missing
        try:  # Attempt to load all model artifacts
            model = load(latest_model)  # Load trained model from joblib file
            scaler = load(scaler_path)  # Load fitted scaler from joblib file
            with open(features_path, "r", encoding="utf-8") as fh:  # Open features JSON file
                features = json.load(fh)  # Parse selected features list from JSON
            params = None  # Initialize params as None
            if verify_filepath_exists(params_path):  # Verify if params file exists
                try:  # Attempt to load params
                    with open(params_path, "r", encoding="utf-8") as ph:  # Open params JSON file
                        params = json.load(ph)  # Parse model parameters from JSON
                except Exception:  # Ignore params loading errors
                    params = None  # Keep params as None on error
            return model, scaler, features, params  # Return all loaded artifacts as tuple
        except Exception:  # Catch any loading errors
            return None  # Return None if artifact loading fails
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def get_files_to_process(directory_path, file_extension=".csv"):
    """
    Get all of the specified files in a directory (non-recursive).

    :param directory_path: Path to the directory to search
    :param file_extension: File extension to filter (default: .csv)
    :return: List of files with the specified extension
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Getting all {BackgroundColors.CYAN}{file_extension}{BackgroundColors.GREEN} files"
            f" in the directory: {BackgroundColors.CYAN}{directory_path}{Style.RESET_ALL}"
        )  # Output the verbose message

        verify_filepath_exists(directory_path)  # Verify if the directory exists

        if not os.path.isdir(directory_path):  # If the path is not a directory
            verbose_output(
                f"{BackgroundColors.RED}The specified path is not a directory:"
                f" {BackgroundColors.CYAN}{directory_path}{Style.RESET_ALL}"
            )  # Output the verbose message
            return []  # Return an empty list

        return file_discovery.discover_files(
            directory_path,
            file_extension,
            None,
            lambda filename, item_path: any(
                (
                    ignore and (ignore == filename or ignore == item_path)
                    for ignore in CONFIG['dataset']['files_to_ignore']
                )
            ),
            lambda filename: verbose_output(
                f'{BackgroundColors.YELLOW}Ignoring file {BackgroundColors.CYAN}{filename}{BackgroundColors.YELLOW}'
                f' listed in FILES_TO_IGNORE{Style.RESET_ALL}'
            ),
            lambda filename: None,
            filesystem=os,
        )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def get_dataset_name(input_path):
    """
    Extract the dataset name from CSVs path.

    :param input_path: Path to the CSVs files
    :return: Dataset name
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Extracting dataset name from CSV path:"
            f" {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}"
        )
        return run_metadata.get_dataset_name(input_path)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def get_logical_cpu_count():
    """
    Get logical CPU count, preferring psutil when available.

    :return: integer logical CPU count (>=1)
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        try:  # Try to obtain CPU count via psutil (preferred) or os.cpu_count (fallback)
            return (
                int(psutil.cpu_count(logical=True)) if psutil and psutil.cpu_count() else int(os.cpu_count() or 1)
            )  # Return logical CPU count
        except Exception:  # On any exception while querying CPU count
            return max(1, int(os.cpu_count() or 1))  # Fallback to at least 1 logical CPU
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_reserved_cpus(total_cpus, reserve_cpu_frac):
    """
    Compute how many CPUs to reserve for system and main process.

    :param total_cpus: total logical CPUs
    :param reserve_cpu_frac: fraction to reserve
    :return: reserved CPU count (>=1)
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        try:  # Try to compute reserved CPUs from fraction
            return max(1, int(total_cpus * float(reserve_cpu_frac)))  # Return reserved CPUs
        except Exception:  # If computation fails for any reason
            return 1  # Default to reserving 1 CPU
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_cpu_bound(total_cpus, reserved, min_procs):
    """
    Compute CPU-based upper bound for worker processes.

    :param total_cpus: total logical CPUs
    :param reserved: CPUs reserved for system/main
    :param min_procs: minimum allowed worker processes
    :return: cpu_bound (>= min_procs)
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        return max(min_procs, total_cpus - reserved)  # Compute CPU-based bound
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_memory_bound(reserve_mem_frac):
    """
    Compute memory-based upper bound for worker processes using psutil.

    :param reserve_mem_frac: fraction of memory to keep free
    :return: integer mem_bound or None if not computable
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        if not psutil:  # If psutil is not available
            return None  # Memory bound cannot be computed
        try:  # Try to compute memory-based bound
            vm = psutil.virtual_memory()  # Get virtual memory statistics
            avail = int(vm.available)  # Available memory in bytes
            my_rss = max(
                1, int(psutil.Process().memory_info().rss)
            )  # Current process RSS in bytes (per-worker estimate)
            usable = int(avail * (1.0 - float(reserve_mem_frac)))  # Memory usable after reserving fraction
            return max(1, usable // my_rss)  # Return memory-based maximum number of workers
        except Exception:  # On any error while obtaining memory info
            return None  # Indicate memory bound not available
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_optimal_processes(reserve_cpu_frac=0.15, reserve_mem_frac=0.15, min_procs=1, max_procs=None):
    """
    Compute a conservative number of worker processes based on current CPU and
    memory availability.

    Returns an integer number of workers >= min_procs. Uses "psutil" when
    available; falls back to CPU-count heuristics otherwise.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        verbose_output(
            f"{BackgroundColors.GREEN}Computing optimal number of worker processes...{Style.RESET_ALL}"
        )  # Output the verbose message

        total_cpus = get_logical_cpu_count()  # Get logical CPU count (psutil/os fallback)

        reserved = compute_reserved_cpus(total_cpus, reserve_cpu_frac)  # Compute reserved CPUs from fraction
        cpu_bound = compute_cpu_bound(total_cpus, reserved, min_procs)  # Compute CPU-based bound for workers

        mem_bound = compute_memory_bound(reserve_mem_frac)  # Compute memory-based bound (or None)
        if mem_bound is None:  # If memory-based bound not available
            mem_bound = cpu_bound  # Fallback to CPU-based bound

        candidate = min(cpu_bound, mem_bound)  # Start with the smaller of CPU and memory bounds
        if max_procs is not None:  # If an explicit maximum is provided
            try:  # Try to apply the explicit maximum
                candidate = min(candidate, int(max_procs))  # Respect user-provided max_procs
            except Exception:  # Ignore invalid max_procs values
                pass  # Do nothing

        candidate = max(min_procs, int(candidate))  # Ensure candidate is not below min_procs

        try:  # Try to cap candidate by os.cpu_count for safety
            candidate = min(candidate, int(os.cpu_count() or candidate))  # Cap to logical CPUs reported by OS
        except Exception:  # If os.cpu_count fails for any reason
            pass  # Keep current candidate value

        try:  # Try to output verbose message and a visible print for auditing
            print(
                f"{BackgroundColors.GREEN}Optimal worker suggestion: {candidate} (total_cpus={total_cpus},"
                f" reserved={reserved}, cpu_bound={cpu_bound}, mem_bound={mem_bound}){Style.RESET_ALL}"
            )  # Verbose output
            print(
                f"{BackgroundColors.GREEN}[Resource Monitor] Using"
                f" {BackgroundColors.CYAN}{candidate}{BackgroundColors.GREEN} worker(s),"
                f" cpu={BackgroundColors.CYAN}{total_cpus}{BackgroundColors.GREEN},"
                f" reserved={BackgroundColors.CYAN}{reserved}{BackgroundColors.GREEN},"
                f" cpu_bound={BackgroundColors.CYAN}{cpu_bound}{BackgroundColors.GREEN},"
                f" mem_bound={BackgroundColors.CYAN}{mem_bound}{Style.RESET_ALL}"
            )  # Visible runtime message
        except Exception:  # Do not fail on any print errors
            pass  # Silently ignore printing failures

        return candidate  # Return final computed candidate number of worker processes
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def monitor(
    interval_seconds,
    reserve_cpu_frac,
    reserve_mem_frac,
    min_procs,
    max_procs,
    min_gens_before_update,
):
    """
    Periodically monitor system resources and update CPU_PROCESSES when appropriate.

    :param interval_seconds: Interval between monitoring cycles in seconds.
    :param reserve_cpu_frac: Fraction of CPU reserved from worker allocation.
    :param reserve_mem_frac: Fraction of memory reserved from worker allocation.
    :param min_procs: Minimum number of processes allowed.
    :param max_procs: Maximum number of processes allowed.
    :param min_gens_before_update: Minimum GA generations before updating workers.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        global CPU_PROCESSES, RESOURCE_MONITOR_UPDATED_FOR_CURRENT_FILE, RESOURCE_MONITOR_LAST_FILE  # noqa: F824

        while True:  # Infinite monitoring loop
            try:  # Verify if update conditions are met
                with global_state_lock:  # Thread-safe access to global flags
                    already_updated = RESOURCE_MONITOR_UPDATED_FOR_CURRENT_FILE  # Whether update already occurred
                    gens_completed = GA_GENERATIONS_COMPLETED  # Number of completed GA generations

                if already_updated:  # Only one update per file
                    time.sleep(1)  # Sleep briefly until new file arrives
                    continue  # Skip computing suggestions until new file

                if gens_completed < int(min_gens_before_update):  # If not enough generations yet
                    time.sleep(1)  # Sleep briefly and re-verify later
                    continue  # Skip computing suggestions until threshold met

            except Exception:  # If flags or generation counters are unavailable
                pass  # Proceed with best-effort execution

            try:  # Attempt to compute suggested worker count
                suggested = compute_optimal_processes(
                    reserve_cpu_frac=reserve_cpu_frac,
                    reserve_mem_frac=reserve_mem_frac,
                    min_procs=min_procs,
                    max_procs=max_procs,
                )  # Compute optimal process count

                if suggested and suggested != CPU_PROCESSES:  # If suggestion differs from current
                    with global_state_lock:  # Thread-safe update
                        CPU_PROCESSES = suggested  # Update global worker count
                        RESOURCE_MONITOR_UPDATED_FOR_CURRENT_FILE = True  # Mark update applied

            except Exception:  # Ignore computation failures
                pass  # Retry on next monitoring cycle

            try:  # Sleep before next monitoring iteration
                time.sleep(max(1, int(interval_seconds)))  # Ensure minimum sleep of 1 second
            except Exception:  # Handle invalid or interrupted sleep
                time.sleep(5)  # Fallback sleep duration
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def start_resource_monitor(
    interval_seconds=30,
    reserve_cpu_frac=0.15,
    reserve_mem_frac=0.15,
    min_procs=1,
    max_procs=None,
    min_gens_before_update=10,
    daemon=True,
):
    """
    Start the resource monitoring thread with the specified configuration.

    :param interval_seconds: Interval between monitoring cycles in seconds.
    :param reserve_cpu_frac: Fraction of CPU reserved from worker allocation.
    :param reserve_mem_frac: Fraction of memory reserved from worker allocation.
    :param min_procs: Minimum number of processes allowed.
    :param max_procs: Maximum number of processes allowed.
    :param min_gens_before_update: Minimum GA generations before updating workers.
    :param daemon: Whether the monitoring thread runs as daemon.
    :return: Thread object
    """

    t = threading.Thread(
        target=monitor,
        args=(
            interval_seconds,
            reserve_cpu_frac,
            reserve_mem_frac,
            min_procs,
            max_procs,
            min_gens_before_update,
        ),  # Pass monitoring configuration parameters
        daemon=daemon,
        name="ga-resource-monitor",
    )  # Create the monitoring thread

    t.start()  # Start the monitoring thread

    return t  # Return the Thread object


def start_resource_monitor_safe(*args, **kwargs):
    """
    Safe wrapper to start the resource monitor: swallow any exceptions so
    callers (e.g., "main") don't need to handle psutil or threading issues.

    Usage: "start_resource_monitor_safe()" (calls "start_resource_monitor" with defaults).
    Returns the Thread object when started, or None on failure.
    """

    try:  # Wrap full function logic to ensure production-safe execution
        try:  # Try to start the resource monitor
            return start_resource_monitor(*args, **kwargs)  # Start the resource monitor
        except Exception:  # If any exception occurs
            return None  # Return None
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def signal_new_file(file_path):
    """
    Notify the resource monitor that processing of a new file has started.

    This resets the per-file monitor flag so the monitor will perform one
    sizing update (after "min_gens_before_update" generations) for the
    newly-started file. It also resets "GA_GENERATIONS_COMPLETED" to 0 so
    the monitor waits again for the configured number of generations.

    :param file_path: path of the file that will be processed
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe execution
        # Shared monitor state is updated together under the lock.
        global RESOURCE_MONITOR_LAST_FILE, RESOURCE_MONITOR_UPDATED_FOR_CURRENT_FILE, GA_GENERATIONS_COMPLETED
        try:  # Try to signal the new file
            with global_state_lock:  # Thread-safe global variable updates
                RESOURCE_MONITOR_LAST_FILE = file_path  # Update the last file being processed
                RESOURCE_MONITOR_UPDATED_FOR_CURRENT_FILE = False  # Reset the per-file update flag
                GA_GENERATIONS_COMPLETED = 0  # Reset generations completed for the new file
        except Exception:  # Ignore any errors during signaling
            pass  # Do nothing
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_progress_bar_description(
    dataset_name, csv_path, pop_size, max_pop, gen, n_generations, run, runs, progress_state
):
    """
    Build the formatted description string for a tqdm progress bar.

    Assembles dataset name, CSV filename, run/population/generation info,
    and optional iteration counts into a colour-coded description.

    :param dataset_name: Name of the dataset.
    :param csv_path: Path to the CSV file.
    :param pop_size: Current population size (or None).
    :param max_pop: Maximum population size (or None).
    :param gen: Current generation number (or None).
    :param n_generations: Total number of generations (or None).
    :param run: Current run index, 1-based (or None).
    :param runs: Total runs (or None).
    :param progress_state: Optional dict with keys "current_it" and "total_it".
    :return: Formatted description string.
    """

    try:
        run_str = (
            f"{BackgroundColors.GREEN}Run"
            f" {BackgroundColors.CYAN}{run}{BackgroundColors.GREEN}/"
            f"{BackgroundColors.CYAN}{runs}{BackgroundColors.GREEN}"
            if run is not None and runs is not None
            else None
        )  # Format run counter string if both run and runs are provided

        csv_basename = os.path.basename(csv_path)  # Get the CSV filename
        parent_dir = os.path.basename(os.path.dirname(csv_path))  # Get parent directory name
        if (
            parent_dir.lower() != (dataset_name or "").lower()
        ):  # If parent directory differs from dataset_name (case-insensitive)
            csv_filename = (  # Include parent directory
                f"{BackgroundColors.CYAN}{parent_dir}{BackgroundColors.GREEN}/{BackgroundColors.CYAN}{csv_basename}"
            )
        else:  # If parent directory is same as dataset_name
            csv_filename = csv_basename  # Use only basename

        if run_str:  # If run string is provided
            base = (  # Base description with run info
                f"{BackgroundColors.CYAN}{dataset_name}{BackgroundColors.GREEN} Dataset -"
                f" {BackgroundColors.CYAN}{csv_filename}{BackgroundColors.GREEN}: {run_str}{Style.RESET_ALL}"
            )
        else:  # If no run string
            base = (  # Base description without run info
                f"{BackgroundColors.CYAN}{dataset_name}{BackgroundColors.GREEN} Dataset -"
                f" {BackgroundColors.CYAN}{csv_filename}{Style.RESET_ALL}"
            )

        details = []  # List to hold detail strings (pop, gen)
        if pop_size is not None:  # If population size is provided
            if max_pop is not None:  # If maximum population size is also provided
                details.append(
                    f"{BackgroundColors.GREEN}Pop"
                    f" {BackgroundColors.CYAN}{pop_size}{BackgroundColors.GREEN}/{BackgroundColors.CYAN}{max_pop}"
                )  # Show current/max population
            else:  # If only current population size is provided
                details.append(
                    f"{BackgroundColors.GREEN}Pop {BackgroundColors.CYAN}{pop_size}"
                )  # Show current population only

        if gen is not None and n_generations is not None:  # If generation and total generations are provided
            details.append(
                f"{BackgroundColors.GREEN}Gen"
                f" {BackgroundColors.CYAN}{gen}{BackgroundColors.GREEN}/{BackgroundColors.CYAN}{n_generations}"
            )  # Show current/total generations
        elif gen is not None:  # If only generation is provided
            details.append(f"{BackgroundColors.GREEN}Gen {BackgroundColors.CYAN}{gen}")  # Show current generation only
        elif n_generations is not None:  # If only total generations is provided
            details.append(
                f"{BackgroundColors.GREEN}Gen {BackgroundColors.CYAN}{n_generations}"
            )  # Show total generations only
        if details:  # If there are any details to show
            detail_str = ", ".join(details)  # Join details with commas
            desc = f"{base}{BackgroundColors.GREEN} - {detail_str}{Style.RESET_ALL}"  # Append details to base
        else:  # If no details
            desc = base  # Just use the base description

        if progress_state and isinstance(progress_state, dict):  # If progress_state dict is provided
            try:  # Try to extract iteration info
                current_it = int(progress_state.get("current_it", 0))  # Current iteration
                total_it = int(progress_state.get("total_it", 0))  # Total iterations
                desc = (  # Append iteration info
                    f"{desc}"
                    f" [{BackgroundColors.CYAN}{current_it}{BackgroundColors.GREEN}/"
                    f"{BackgroundColors.CYAN}{total_it}{BackgroundColors.GREEN}"
                    f" iterations]{Style.RESET_ALL}"
                )
            except Exception:  # Silently ignore iteration info extraction failures
                pass  # Do nothing

        return desc  # Return assembled description string
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def update_progress_bar(
    progress_bar,
    dataset_name,
    csv_path,
    pop_size=None,
    max_pop=None,
    gen=None,
    n_generations=None,
    run=None,
    runs=None,
    progress_state=None,
):
    """
    Update a tqdm "progress_bar" description and postfix consistently.

    :param progress_bar: tqdm progress bar instance (or None)
    :param dataset_name: Name of the dataset
    :param csv_path: Path to the CSV file
    :param pop_size: Current population size (optional)
    :param max_pop: Maximum population size (optional)
    :param n_generations: Number of generations (optional)
    :param run: Current run index (1-based) (optional)
    :param runs: Total runs (optional)
    :param progress_state: Optional dict with keys "current_it" and "total_it" to show iterations
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe execution
        if progress_bar is None:  # If no progress bar is provided
            return  # Do nothing
        try:  # Try to update the progress bar
            desc = build_progress_bar_description(
                dataset_name, csv_path, pop_size, max_pop, gen, n_generations, run, runs, progress_state
            )  # Build the formatted progress bar description string

            progress_bar.set_description(desc)  # Update the progress bar description
            progress_bar.refresh()  # Refresh the progress bar display
        except Exception:  # Silently ignore progress bar update failures
            pass  # Do nothing
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def clear_fitness_cache():
    """
    Clear the fitness cache to prevent memory leaks and cross-dataset contamination.

    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe execution
        verbose_output(f"{BackgroundColors.GREEN}Clearing fitness cache...{Style.RESET_ALL}")

        global fitness_cache  # noqa: F824 - retain the established global declaration

        with fitness_cache_lock:  # Thread-safe cache clearing
            fitness_cache.clear()  # Clear the fitness cache
            verbose_output(
                f"{BackgroundColors.GREEN}Fitness cache cleared ({BackgroundColors.CYAN}memory leak"
                f" prevention{BackgroundColors.GREEN}).{Style.RESET_ALL}"
            )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def normalize_feature_name(name):
    """
    Normalize feature name by stripping whitespace, replacing double spaces with single spaces, and lowercasing.

    :param name: The feature name to normalize.
    :return: Normalized feature name
    """

    try:  # Wrap full function logic to ensure production-safe execution
        return name.strip().replace("  ", " ").lower()  # Strip whitespace, replace double spaces, and lowercase
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_dataset(csv_path):
    """
    Load CSV and return DataFrame.

    :param csv_path: Path to CSV dataset.
    :return: DataFrame
    """

    try:  # Wrap full function logic to ensure production-safe execution
        verbose_output(
            f"\n{BackgroundColors.GREEN}Loading dataset from: {BackgroundColors.CYAN}{csv_path}{Style.RESET_ALL}"
        )  # Output the loading dataset message

        if not verify_filepath_exists(csv_path):  # If the CSV file does not exist
            print(f"{BackgroundColors.RED}CSV file not found: {csv_path}{Style.RESET_ALL}")
            return None  # Return None

        df = pd.read_csv(csv_path, low_memory=False)  # Load the dataset

        df = dataset_readers.validate_tabular_columns(
            df,
            f"{BackgroundColors.RED}CSV must have at least 1 feature and 1 target.{Style.RESET_ALL}",
            normalize=normalize_feature_name,
        )
        if df is None:
            return None

        return df  # Return the loaded DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def print_loaded_artifacts_info(csv_path, features, params):
    """
    Display information about loaded model artifacts to the console.

    :param csv_path: Path to the CSV dataset file
    :param features: List of selected feature names
    :param params: Dictionary of model parameters (can be None)
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe execution
        dataset_stem = Path(csv_path).stem  # Extract dataset name from path
        print(
            f"{BackgroundColors.GREEN}Loaded exported model and scaler for"
            f" {BackgroundColors.CYAN}{dataset_stem}{Style.RESET_ALL}"
        )  # Notify successful load

        feature_count = len(features)  # Count number of features
        print(
            f"{BackgroundColors.GREEN}Selected features ({feature_count}):"
            f" {BackgroundColors.CYAN}{features}{Style.RESET_ALL}"
        )  # Display feature list

        if params is not None:  # Verify if parameters were loaded
            params_json = json.dumps(params, default=str)  # Serialize parameters to JSON string
            print(
                f"{BackgroundColors.GREEN}Model parameters: {BackgroundColors.CYAN}{params_json}{Style.RESET_ALL}"
            )  # Display model configuration
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def prepare_test_data_for_loaded_model(csv_path, features):
    """
    Execute the full dataset pipeline and select features for evaluation.

    :param csv_path: Path to the CSV dataset file
    :param features: List of feature names to select from the dataset
    :return: Tuple of (X_test_selected, y_test) or None on any failure
    """

    try:  # Wrap full function logic to ensure production-safe execution
        source_digest = file_digest(csv_path)
        df = load_dataset(csv_path)  # Load raw dataset from CSV
        if df is None:  # Verify if loading failed
            return None  # Exit early on load failure

        cleaned_df = preprocess_dataframe(
            df, remove_zero_variance=CONFIG["dataset"]["remove_zero_variance"]
        )  # Clean and preprocess the dataframe
        if cleaned_df is None or cleaned_df.empty:  # Verify if preprocessing failed or resulted in empty data
            return None  # Exit early on preprocessing failure

        split_data = split_dataset(
            cleaned_df, csv_path, test_size=CONFIG["dataset"]["test_size"], source_digest=source_digest
        )  # Split into train/test sets
        if split_data is None or split_data[0] is None:  # Verify if splitting failed
            return None  # Exit early on split failure

        if isinstance(split_data, (list, tuple)) and len(split_data) == 6:
            X_train, X_test, y_train, y_test, feature_names, _scaling_time = split_data
        else:
            print(
                f"{BackgroundColors.RED}Unexpected split_dataset output format. Expected 6 elements but got"
                f" {len(split_data) if isinstance(split_data, (list, tuple)) else 'non-list/tuple'}{Style.RESET_ALL}"
            )
            return None  # Exit early on unexpected split format

        sel_indices = [
            i for i, f in enumerate(feature_names) if f in features
        ]  # Map loaded feature names to column indices
        if not sel_indices:  # Verify if no matching features were found
            return None  # Exit early if feature mapping failed

        X_test_sel = X_test[:, sel_indices]  # Select only the relevant feature columns from test data

        return (X_test_sel, y_test)  # Return selected test data and labels
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def evaluate_and_display_loaded_model(model, X_test_sel, y_test):
    """
    Evaluate a loaded model on test data and display formatted metrics.

    :param model: The loaded machine learning model
    :param X_test_sel: Test features (with selected columns only)
    :param y_test: Test labels
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe execution
        try:  # Wrap evaluation in exception handler
            eval_m, testing_time = evaluate_final_on_test(model, X_test_sel, y_test)  # Compute test metrics

            if eval_m and eval_m[0] is not None:  # Verify if evaluation returned valid metrics
                print(
                    f"\n{BackgroundColors.GREEN}Test Metrics (loaded model):{Style.RESET_ALL}"
                )  # Print metrics header
                print(
                    f"   {BackgroundColors.GREEN}Accuracy:  {BackgroundColors.CYAN}{eval_m[0]}{Style.RESET_ALL}"
                )  # Display full-precision accuracy
                print(
                    f"   {BackgroundColors.GREEN}Precision: {BackgroundColors.CYAN}{eval_m[1]}{Style.RESET_ALL}"
                )  # Display full-precision precision
                print(
                    f"   {BackgroundColors.GREEN}Recall:    {BackgroundColors.CYAN}{eval_m[2]}{Style.RESET_ALL}"
                )  # Display full-precision recall
                print(
                    f"   {BackgroundColors.GREEN}F1-Score:  {BackgroundColors.CYAN}{eval_m[3]}{Style.RESET_ALL}"
                )  # Display full-precision F1 score
                print(
                    f"   {BackgroundColors.GREEN}FPR:       {BackgroundColors.CYAN}{eval_m[4]}{Style.RESET_ALL}"
                )  # Display full-precision false positive rate
                print(
                    f"   {BackgroundColors.GREEN}FNR:       {BackgroundColors.CYAN}{eval_m[5]}{Style.RESET_ALL}"
                )  # Display full-precision false negative rate

        except Exception as e:  # Catch any evaluation errors
            print(
                f"{BackgroundColors.YELLOW}Could not evaluate loaded model: {e}{Style.RESET_ALL}"
            )  # Display error message
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def handle_skip_train_if_model_exists(csv_path):
    """
    Search for existing exported model artifacts and handle loading and evaluation if they exist.

    :param csv_path: Path to the CSV dataset file
    :return: True if artifacts loaded and caller should return, False otherwise
    """

    try:  # Wrap full function logic to ensure production-safe execution
        loaded = load_exported_artifacts(csv_path)  # Attempt to load exported model artifacts
        if loaded is None:  # Verify if artifacts were not found or loading failed
            return False  # Signal that normal GA training should proceed

        model, scaler, features, params = loaded  # Unpack loaded artifacts

        print_loaded_artifacts_info(csv_path, features, params)  # Display loaded model information

        test_data = prepare_test_data_for_loaded_model(
            csv_path, features
        )  # Execute dataset pipeline and select features
        if test_data is not None:  # Verify if dataset preparation succeeded
            X_test_sel, y_test = test_data  # Unpack test data
            evaluate_and_display_loaded_model(model, X_test_sel, y_test)  # Evaluate and display metrics

        return True  # Signal that artifacts were loaded and caller should return early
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

    try:  # Wrap full function logic to ensure production-safe execution
        return feature_names.sanitize_feature_names(columns)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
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

    try:  # Wrap full function logic to ensure production-safe execution
        if remove_zero_variance:  # If remove_zero_variance is set to True
            verbose_output(
                f"{BackgroundColors.GREEN}Preprocessing DataFrame: {BackgroundColors.CYAN}normalizing and sanitizing"
                " column names, removing NaN/infinite rows, and dropping zero-variance numeric"
                f" features{BackgroundColors.GREEN}.{Style.RESET_ALL}"
            )
        else:  # If remove_zero_variance is set to False
            verbose_output(
                f"{BackgroundColors.GREEN}Preprocessing DataFrame: "
                f"{BackgroundColors.CYAN}normalizing and sanitizing column names and removing NaN/infinite rows"
                f"{BackgroundColors.GREEN}.{Style.RESET_ALL}"
            )

        if df is None:  # If the DataFrame is None
            return df  # Return None

        dataset_preprocessing.sanitize_columns(df, sanitize_feature_names)

        df_clean = df.replace([np.inf, -np.inf], np.nan).dropna()  # Remove rows with NaN or infinite values

        df_clean = dataset_preprocessing.drop_zero_variance_numeric(df_clean, remove_zero_variance)

        return df_clean  # Return the cleaned DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def cache_preprocessed_data(result, cache_file, csv_path):
    """
    Cache the preprocessed data to a pickle file, verifying disk space first.
    Also, compare and display size reduction compared to the original CSV.

    :param result: The tuple to cache (X_train_scaled, X_test_scaled, y_train_np, y_test_np, X.columns)
    :param cache_file: Path to the cache file.
    :param csv_path: Path to the original CSV file for size comparison.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe execution
        if not isinstance(result, (tuple, list)):  # Verify result is a tuple or list before unpacking
            raise ValueError(
                f"Expected tuple or list from preprocessing, got {type(result).__name__}"
            )  # Raise with clear message

        if len(result) < 5:  # Verify result contains at least the 5 required elements
            raise ValueError(
                f"Preprocessing result has {len(result)} element(s), expected at least 5"
            )  # Raise with clear message

        safe_result = result[:6]  # Include scaling duration when present
        X_train_scaled, X_test_scaled, y_train_np, y_test_np, X_columns = safe_result[:5]  # Unpack arrays and names

        if (
            X_train_scaled is None
            or X_test_scaled is None
            or y_train_np is None
            or y_test_np is None
            or X_columns is None
        ):  # Verify none of the 5 required elements are None
            raise ValueError(
                "One or more preprocessed elements are None; cache data cannot be safely written"
            )  # Fail before dereferencing missing arrays

        estimated_size = (
            X_train_scaled.nbytes
            + X_test_scaled.nbytes
            + y_train_np.nbytes
            + y_test_np.nbytes
            + len(pickle.dumps(X_columns))
        )  # Estimate the size of the data to cache
        cache_dir = os.path.dirname(cache_file)  # Get the directory of the cache file
        total, used, free = shutil.disk_usage(cache_dir)  # Get disk usage information
        if free < estimated_size * 1.1:  # 10% Margin
            print(
                f"{BackgroundColors.YELLOW}Warning: Insufficient disk space for caching"
                f" ({estimated_size / (1024**3):.2f} GB needed, {free / (1024**3):.2f} GB free). Skipping cache"
                f" save.{Style.RESET_ALL}"
            )  # Output warning message
            return  # Return without saving
        else:  # If there is enough space
            atomic_pickle(cache_file, safe_result)
            verbose_output(
                f"{BackgroundColors.GREEN}Saved preprocessed data to cache {cache_file}.{Style.RESET_ALL}"
            )  # Output the verbose message

            pickle_size = os.path.getsize(cache_file)  # Get the size of the pickle file
            csv_size = os.path.getsize(csv_path)  # Get the size of the original CSV file
            if csv_size > 0:  # If CSV size is available
                reduction = (csv_size - pickle_size) / csv_size * 100  # Calculate reduction percentage
                print(
                    f"{BackgroundColors.GREEN}Size comparison: CSV {csv_size / (1024**3):.2f} GB, Pickle"
                    f" {pickle_size / (1024**3):.2f} GB. Reduction: {reduction:.1f}%{Style.RESET_ALL}"
                )  # Output size comparison
            else:  # If CSV size is not available
                print(
                    f"{BackgroundColors.YELLOW}Could not compare sizes: CSV size unknown.{Style.RESET_ALL}"
                )  # Output warning message
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def split_dataset(df, csv_path, test_size=0.2, source_digest=None):
    """
    Split dataset into training and testing sets.

    :param df: DataFrame to split.
    :param csv_path: Path to the CSV file for caching.
    :param test_size: Proportion of the dataset to include in the test split.
    :return: X_train, X_test, y_train, y_test
    """

    try:  # Wrap full function logic to ensure production-safe execution
        min_test_frac = CONFIG["dataset"]["min_test_fraction"]  # Get min test fraction from config
        max_test_frac = CONFIG["dataset"]["max_test_fraction"]  # Get max test fraction from config

        if not (min_test_frac <= test_size <= max_test_frac):  # Validate test_size and clamp if out of bounds
            print(
                f"{BackgroundColors.YELLOW}Warning: test_size={test_size} outside valid range [{min_test_frac},"
                f" {max_test_frac}]. Clamping to valid range.{Style.RESET_ALL}"
            )
            test_size = max(min_test_frac, min(max_test_frac, test_size))  # Clamp test_size to valid range

        verbose_output(
            f"{BackgroundColors.GREEN}Splitting dataset into training and testing sets with test size ="
            f" {test_size}.{Style.RESET_ALL}"
        )  # Output the verbose message

        source_digest = source_digest or file_digest(csv_path)
        if file_digest(csv_path) != source_digest:
            raise RuntimeError("Source CSV changed during preprocessing")
        from utils.oom_artifact import observe_digest, recovery_configs
        from utils.provenance import record_cache_hit

        observe_digest(Path(csv_path), "input", source_digest)

        # Only the unused, unset stacking target has two historical spellings.
        # Keep the exact requested configuration first and publish only to that path.
        def split_paths(software):
            prefix = str(Path(csv_path).with_suffix("")) + f"_cache_test{test_size}_"
            return [
                prefix + identity(source_digest, candidate["dataset"], test_size, software) + ".pkl"
                for candidate in recovery_configs(CONFIG)
            ]

        candidates = split_paths(ga_software_identity())
        cache_file = candidates[0]
        for candidate in candidates:
            if os.path.isfile(candidate):
                verbose_output(
                    f"{BackgroundColors.GREEN}Loading cached preprocessed data from {candidate}.{Style.RESET_ALL}"
                )
                with open(candidate, "rb") as f:
                    result = pickle.load(f)
                record_cache_hit()
                return result

        migration, old_software, migration_kind = ga_recovery_source()
        if migration:
            old_paths = split_paths(old_software)
            if migration_kind == "hybrid":
                manifest = read_hybrid_manifest(migration)
                if manifest["source_sha256"] != source_digest or manifest["software"] != old_software:
                    raise RuntimeError("Hybrid preprocessing identity differs")
                names = ["preprocessed/" + Path(path).name for path in old_paths]
                relative = next((name for name in names if name in manifest["files"]), None)
                if relative is None:
                    raise RuntimeError("Hybrid snapshot lacks the requested preprocessing identity")
                old_cache = str(verify_snapshot_file(migration, relative, manifest))
            else:
                old_cache = next(
                    (
                        str(path)
                        for candidate in old_paths
                        for path in (Path(candidate), Path(migration) / "preprocessed" / Path(candidate).name)
                        if path.is_file()
                    ),
                    "",
                )
            if os.path.isfile(old_cache):
                with open(old_cache, "rb") as stream:
                    result = pickle.load(stream)
                if migration_kind == "hybrid":
                    old_fit, old_run_base = ga_sweep_identity(result[:5], csv_path, old_software)
                    if (old_fit, old_run_base) != (manifest["fitness_id"], manifest["run_base"]):
                        raise RuntimeError("Hybrid prepared arrays do not match snapshot identities")
                cache_preprocessed_data(result, cache_file, csv_path)
                record_cache_hit()
                print(f"[GA] Reused exact {migration_kind} preprocessing snapshot: {old_cache}", flush=True)
                return result

        X = df.iloc[:, :-1].select_dtypes(include=["number"])  # Select only numeric features
        y = df.iloc[:, -1]  # Target variable
        if y.dtype == object or y.dtype == "category":  # If the target variable is categorical
            y, _ = pd.factorize(y)  # Factorize the target variable

        X = X.replace([np.inf, -np.inf], np.nan).dropna()  # Remove rows with NaN or infinite values
        y = (
            y.loc[X.index] if isinstance(y, pd.Series) else pd.Series(y, index=df.index).loc[X.index]
        )  # Align y with cleaned X

        if X.empty:  # If no numeric features remain after cleaning
            print(f"{BackgroundColors.RED}No valid numeric features remain after cleaning.{Style.RESET_ALL}")
            return None, None, None, None, None  # Return None values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )  # Split the dataset (stratified to preserve class proportions)

        scaler = StandardScaler()  # Initialize the scaler
        start_scale = time.perf_counter()  # High-resolution start for scaling
        X_train_scaled = scaler.fit_transform(X_train)  # Fit scaler on training set and transform
        X_test_scaled = scaler.transform(X_test)  # Transform test set with the same scaler
        scaling_time = time.perf_counter() - start_scale  # Calculate scaling duration
        try:  # Try to attach scaling time to scaler instance using setattr to avoid static attribute access warnings
            setattr(scaler, "_scaling_time", round(float(scaling_time), 6))  # Set dynamic attribute safely
        except Exception:  # On any error, silently ignore to preserve original behavior
            pass  # No-op on failure

        y_train_np = np.array(y_train)  # Convert y_train and y_test to numpy arrays for fast indexing
        y_test_np = np.array(y_test)  # Convert y_train and y_test to numpy arrays for fast indexing

        result = (
            X_train_scaled,
            X_test_scaled,
            y_train_np,
            y_test_np,
            X.columns,
            round(float(scaling_time), 6),
        )  # Prepare result tuple (include scaling time)
        if file_digest(csv_path) != source_digest:
            raise RuntimeError("Source CSV changed during preprocessing")
        cache_preprocessed_data(result, cache_file, csv_path)  # Cache the preprocessed data with size comparison
        return result  # Return the splits and feature names
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def print_ga_parameters(min_pop, max_pop, n_generations, feature_count, runs):
    """
    Print the genetic algorithm parameters in verbose output.

    :param min_pop: Minimum population size.
    :param max_pop: Maximum population size.
    :param n_generations: Number of generations per run.
    :param feature_count: Number of features in the dataset.
    :param runs: Number of runs.
    :return: None
    """

    try:  # Wrap full function logic to ensure production-safe execution
        print(f"{BackgroundColors.GREEN}Genetic Algorithm Parameters:{Style.RESET_ALL}")
        print(
            f"  {BackgroundColors.GREEN}Population sizes: {BackgroundColors.CYAN}{min_pop} to"
            f" {max_pop}{Style.RESET_ALL}"
        )
        print(f"  {BackgroundColors.GREEN}Generations per run: {BackgroundColors.CYAN}{n_generations}{Style.RESET_ALL}")
        print(f"  {BackgroundColors.GREEN}Number of features: {BackgroundColors.CYAN}{feature_count}{Style.RESET_ALL}")
        print(f"  {BackgroundColors.GREEN}Number of runs: {BackgroundColors.CYAN}{runs}{Style.RESET_ALL}")
        print(
            f"  {BackgroundColors.GREEN}Crossover probability:"
            f" {BackgroundColors.CYAN}{CONFIG['genetic_algorithm']['cxpb']}{Style.RESET_ALL}"
        )
        print(
            f"  {BackgroundColors.GREEN}Mutation probability (individual):"
            f" {BackgroundColors.CYAN}{CONFIG['genetic_algorithm']['mutpb']}{Style.RESET_ALL}"
        )
        print(
            f"  {BackgroundColors.GREEN}Mutation per-bit probability: {BackgroundColors.CYAN}0.05; selection:"
            f" NSGA-II{Style.RESET_ALL}"
        )
        print(
            f"  {BackgroundColors.GREEN}Fitness evaluation:"
            f" {BackgroundColors.CYAN}{CONFIG['genetic_algorithm']['cross_validation']['n_folds']}-fold Stratified CV"
            f" on training set{Style.RESET_ALL}"
        )
        print(
            f"  {BackgroundColors.GREEN}Base estimator: {BackgroundColors.CYAN}RandomForestClassifier"
            f" (n_estimators=100, n_jobs={resolve_n_jobs(log=False)}){Style.RESET_ALL}"
        )
        print(
            f"  {BackgroundColors.GREEN}Optimization goal: {BackgroundColors.CYAN}Maximize F1-Score while minimizing"
            f" model complexity (number of features){Style.RESET_ALL}"
        )
        print("")  # Empty line for spacing
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def prepare_sweep_data(csv_path, dataset_name, min_pop, max_pop, n_generations, runs):
    """
    Load and preprocess dataset for GA sweep.

    :param csv_path: Path to the CSV dataset.
    :param dataset_name: Name of the dataset.
    :param min_pop: Minimum population size.
    :param max_pop: Maximum population size.
    :param n_generations: Number of generations.
    :param runs: Number of runs.
    :return: Tuple (X_train, X_test, y_train, y_test, feature_names) or None if failed.
    """

    try:  # Wrap full function logic to ensure production-safe execution
        verbose_output(
            f"{BackgroundColors.GREEN}Preparing dataset '{dataset_name}' for Genetic Algorithm sweep.{Style.RESET_ALL}"
        )  # Output the verbose message

        source_digest = file_digest(csv_path)
        df = load_dataset(csv_path)  # Load dataset
        if df is None:  # If loading failed
            return None  # Exit early

        cleaned_df = preprocess_dataframe(
            df, remove_zero_variance=CONFIG["dataset"]["remove_zero_variance"]
        )  # Preprocess dataset

        if cleaned_df is None or cleaned_df.empty:  # If preprocessing failed or dataset is empty
            print(f"{BackgroundColors.RED}Dataset empty after preprocessing. Exiting.{Style.RESET_ALL}")
            return None  # Exit early

        split_res = split_dataset(
            cleaned_df, csv_path, test_size=CONFIG["dataset"]["test_size"], source_digest=source_digest
        )  # Split dataset (may include scaling time)
        if split_res is None or split_res[0] is None:  # If splitting failed
            return None  # Exit early
        if isinstance(split_res, (list, tuple)) and len(split_res) == 6:
            X_train, X_test, y_train, y_test, feature_names, split_scaling_time = split_res  # noqa: F841
        else:
            X_train, X_test, y_train, y_test, feature_names = split_res
            split_scaling_time = None  # noqa: F841
        if X_train is None:  # If splitting failed
            return None  # Exit early

        (
            print_ga_parameters(
                min_pop, max_pop, n_generations, len(feature_names) if feature_names is not None else 0, runs
            )
            if CONFIG.get("execution", {}).get("verbose", False)
            else None
        )  # Print GA parameters if verbose

        train_count = len(y_train) if y_train is not None else 0  # Count training samples
        test_count = len(y_test) if y_test is not None else 0  # Count testing samples
        verbose_output(
            f"  {BackgroundColors.GREEN}Dataset: {BackgroundColors.CYAN}{dataset_name} - {train_count} training /"
            f" {test_count} testing  (80/20){Style.RESET_ALL}\n"
        )

        return X_train, X_test, y_train, y_test, feature_names  # Return prepared data
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_progress_state(min_pop, max_pop, n_generations, runs, progress_bar, folds=10):
    """
    Compute an estimated progress_state dictionary for the population sweep.

    The function returns a dict with keys:
      - current_it: starting at 0
      - total_it: estimated total number of classifier instantiations

    The estimation assumes each individual evaluation runs "folds" classifier
    instantiations (10-fold CV by default) and includes one re-evaluation of
    the best individual per run.

    :param min_pop: minimum population size
    :param max_pop: maximum population size
    :param n_generations: number of generations per run
    :param runs: number of runs per population size
    :param progress_bar: if falsy, function returns None
    :param folds: CV folds per evaluation (default 10)
    :return: dict or None
    """

    try:  # Wrap full function logic to ensure production-safe execution
        if not progress_bar:  # If no progress bar is provided
            return None  # Return None

        try:  # Try to compute the progress state
            n_pop_values = max_pop - min_pop + 1  # Number of population sizes to evaluate
            sum_pop_sizes = (min_pop + max_pop) * n_pop_values // 2  # Sum of population sizes (arithmetic series)
            total_individual_evals = runs * (
                n_generations * sum_pop_sizes + n_pop_values * 1
            )  # Total individual evaluations including best re-evaluations
            total_it = int(total_individual_evals * folds)  # Total classifier instantiations
            return {"current_it": 0, "total_it": total_it}  # Return the progress state dictionary
        except Exception:  # If any error occurs
            return {"current_it": 0, "total_it": 0}  # Return a default progress state
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def ga_identity_for_sources(sources):
    return identity(
        *sources,
        sys.version,
        platform.system(),
        platform.machine(),
        {
            name: package_version(name)
            for name in ("numpy", "pandas", "scikit-learn", "scipy", "deap", "joblib", "threadpoolctl")
        },
    )


@lru_cache(maxsize=1)
def ga_software_identity():
    return ga_identity_for_sources(
        semantic_sources(
            (
                Path(__file__).read_text(encoding="utf-8"),
                Path(__file__).with_name("utils").joinpath("ga_execution.py").read_text(encoding="utf-8"),
                Path(__file__).with_name("utils").joinpath("ga_performance.py").read_text(encoding="utf-8"),
            )
        )
    )


def ga_v2_software_identity(backup):
    return ga_identity_for_sources(verified_v2_sources(backup))


def ga_recovery_source():
    options = CONFIG["genetic_algorithm"]["multiprocessing"]
    v2, hybrid = options.get("migrate_v2_from"), options.get("migrate_hybrid_from")
    if v2 and hybrid:
        raise ValueError("Select exactly one GA migration source")
    if hybrid:
        return hybrid, ga_identity_for_sources(verified_hybrid_sources(hybrid)), "hybrid"
    if v2:
        return v2, ga_v2_software_identity(v2), "v2"
    current = tuple(
        Path(name).read_text(encoding="utf-8")
        for name in (
            __file__,
            Path(__file__).with_name("utils") / "ga_execution.py",
            Path(__file__).with_name("utils") / "ga_performance.py",
        )
    )
    if semantic_sources(current) == RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS:
        return Path("."), ga_identity_for_sources(legacy_raw_v3_sources()), "raw-v3"
    return None, None, None


def ga_worker_init(
    config,
    runtime_name,
    x_path,
    y_path,
    expected_software,
    hybrid_budget=None,
    hybrid_target=None,
    shared_splits=None,
    quotas=None,
):
    global CONFIG, GA_WORKER_DATA, GA_ACTIVE_WORKERS, GA_WORKER_LIMIT, GA_CV_SPLITS
    global GA_HYBRID_BUDGET, GA_HYBRID_TARGET, GA_QUOTAS
    GA_QUOTAS = quotas
    if ga_software_identity() != expected_software:
        raise RuntimeError("GA source or dependencies changed before worker startup; restart the sweep")
    CONFIG = config
    GA_ACTIVE_WORKERS = 2  # Fixed mode uses one RF job per worker.
    GA_HYBRID_BUDGET, GA_HYBRID_TARGET = hybrid_budget, hybrid_target
    GA_WORKER_LIMIT = threadpool_limits(limits=1)
    GA_WORKER_DATA = (np.load(x_path, mmap_mode="r"), np.load(y_path, mmap_mode="r"))
    GA_CV_SPLITS = (
        load_shared_splits(shared_splits, GA_WORKER_DATA[1], CONFIG["genetic_algorithm"]["cross_validation"]["n_folds"])
        if shared_splits
        else None
    )
    init_pool_process_name(runtime_name)


def ga_worker_evaluate(mask, reserved_jobs=None):
    global GA_RESERVED_JOBS, GA_RESERVED_SLOT
    if GA_QUOTAS is not None:
        GA_RESERVED_SLOT = reserved_jobs
    else:
        GA_RESERVED_JOBS = reserved_jobs
    try:
        if reserved_jobs is not None:
            from joblib import parallel_backend

            with cast(Any, parallel_backend)("threading"):
                return evaluate_feature_mask(mask, *GA_WORKER_DATA)
        return evaluate_feature_mask(mask, *GA_WORKER_DATA)
    finally:
        GA_RESERVED_JOBS = GA_RESERVED_SLOT = None
        fitness_cache.clear()


def ga_sweep_identity(data, csv_path, software=None):
    X_train, X_test, y_train, y_test, features = data
    ga = CONFIG["genetic_algorithm"]
    # Exclude scheduling/logging options: same fixed estimator seed and CV calculation.
    fitness_id = identity(
        software or ga_software_identity(),
        file_digest(csv_path),
        list(features),
        array_digest(X_train),
        array_digest(y_train),
        ga["cross_validation"],
        ga["early_stop"]["acc_threshold"],
        ga["early_stop"]["folds"],
    )
    if software is None and ga["multiprocessing"].get("performance_candidate"):
        fitness_id = identity(fitness_id, "performance-candidate-v1")
    run_id = identity(fitness_id, array_digest(X_test), array_digest(y_test), ga["early_stop"]["generations"])
    return fitness_id, run_id


def compute_state_id(csv_path, pop_size, n_generations, cxpb, mutpb, run, folds, test_frac=None):
    """
    Compute a deterministic short id for a particular run configuration.

    :param csv_path: path to dataset CSV
    :param pop_size: population size
    :param n_generations: number of generations
    :param cxpb: crossover probability
    :param mutpb: mutation probability
    :param run: run index
    :param folds: CV folds
    :param test_frac: train/test fraction
    :return: hex string id or None on error
    """

    try:  # Wrap full function logic to ensure production-safe execution
        try:  # Attempt to compute the state id
            if GA_RUN_ID is None:  # Standalone calls lack a verified dataset identity.
                return None
            return run_state_id(GA_RUN_ID, csv_path, pop_size, n_generations, cxpb, mutpb, run, folds)
        except Exception:  # If any error occurs during computation
            return None  # Return None to indicate failure
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def state_file_paths(output_dir, state_id):
    """
    Return (gen_state_path, run_state_path) for a given state id and ensure dir exists.

    :param output_dir: base output directory
    :param state_id: deterministic id for run
    :return: tuple(gen_path, run_path)
    """

    try:  # Wrap full function logic to ensure production-safe execution
        state_dir = os.path.join(
            output_dir, CONFIG["genetic_algorithm"]["progress"]["state_dir_name"]
        )  # Construct the state directory path
        try:  # Try to create the state directory if it doesn't exist
            os.makedirs(state_dir, exist_ok=True)  # Create the directory, ignoring if it already exists
        except Exception:  # If directory creation fails
            pass  # Do nothing
        return os.path.join(state_dir, f"{state_id}_gen.pkl"), os.path.join(
            state_dir, f"{state_id}_run.pkl"
        )  # Return paths for generation and run state files
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_run_result(output_dir, state_id):
    _, path = state_file_paths(output_dir, state_id)
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as stream:
        return pickle.load(stream)


def load_cached_run_if_any(
    output_dir, csv_path, pop_size, n_generations, cxpb, mutpb, run, folds, y_train=None, y_test=None
):
    state_id = compute_state_id(csv_path or "", pop_size, n_generations, cxpb, mutpb, run, folds)
    if CONFIG["execution"]["resume_progress"] and state_id:
        previous = load_run_result(output_dir, state_id)
        if previous is not None:
            random.setstate(previous["random_state"])
            np.random.set_state(previous["numpy_state"])
            record_validated_recovery(state_id, f"Completed GA run {run}; Python and NumPy RNG restored")
            print(f"[GA] Recovered completed run {run} ({state_id[:8]})", flush=True)
            return previous, state_id
    return None, state_id


def attr_bool() -> int:
    """
    Generate a random binary value (0 or 1) for use as a gene in the genetic algorithm.

    :return: 0 or 1.
    """

    return random.randint(0, 1)  # Return random 0 or 1 for binary gene


def setup_genetic_algorithm(n_features, population_size=None, pool=None):
    """
    Setup DEAP Genetic Algorithm: creator, toolbox, population, and Hall of Fame.
    DEAP is a library for evolutionary algorithms in Python.

    :param n_features: Number of features in dataset
    :param population_size: Size of the population (default: n_features // 4, minimum 10)
    :param pool: Optional existing multiprocessing.Pool to reuse (avoids creating a new one)
    :return: toolbox, population, hall_of_fame
    """

    try:
        if population_size is None:  # If population_size is not provided
            population_size = max(n_features // 4, 10)  # Default to 1/4 of n_features, but at least 10

        verbose_output(
            f"{BackgroundColors.GREEN}Setting up Genetic Algorithm with {n_features} features and population size"
            f" {population_size}.{Style.RESET_ALL}"
        )  # Output the verbose message

        if not hasattr(creator, "FitnessMulti"):  # If FitnessMulti class doesn't exist in creator
            creator.create(
                "FitnessMulti",
                base.Fitness,
                weights=(1.0, 1.0),
            )  # Create FitnessMulti with 2 objectives: maximize F1-score and minimize feature count
        FitnessMulti = getattr(creator, "FitnessMulti")  # Get FitnessMulti from creator namespace safely

        if not hasattr(creator, "Individual"):  # If Individual class doesn't exist in creator
            creator.create(
                "Individual", list, fitness=FitnessMulti
            )  # Create Individual as list with FitnessMulti attribute
        Individual = getattr(creator, "Individual")  # Get Individual from creator namespace safely

        toolbox: Any = base.Toolbox()  # Toolbox (typed Any to avoid analyzer confusion)

        toolbox.register("attr_bool", random.randint, 0, 1)  # Register binary attribute generator in toolbox

        individual_factory: Callable[[], Any] = partial(
            tools.initRepeat, Individual, attr_bool, n_features
        )  # Individual factory and registration
        toolbox.register("individual", individual_factory)  # Register individual factory in toolbox

        toolbox.register(
            "population", tools.initRepeat, list, individual_factory
        )  # Population factory and registration

        toolbox.register("mate", tools.cxTwoPoint)  # Crossover operator
        toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)  # Mutation operator
        toolbox.register(
            "select", tools.selNSGA2
        )  # Selection operator using NSGA-II for multi-objective Pareto-based optimization

        # The sweep owns the executor; no hidden pool in standalone setup.
        toolbox.ga_executor = pool

        population = toolbox.population(n=population_size)  # Create the initial population
        hof = tools.HallOfFame(1)  # Hall of Fame to store the best individual

        return toolbox, population, hof  # Return the toolbox, population, and Hall of Fame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def instantiate_estimator(estimator_cls=None):
    """
    Instantiate a classifier. If estimator_cls is None, use RandomForestClassifier.

    :param estimator_cls: Class of the estimator to instantiate (or None)
    :return: instantiated estimator
    """

    try:
        n_jobs_config = resolve_n_jobs()  # Get n_jobs from config with default -1

        if estimator_cls is None:  # If no estimator class provided by caller
            return RandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=n_jobs_config
            )  # Return default RandomForest

        try:  # Try instantiating the provided estimator class
            try:  # Try to construct with n_jobs parameter when supported
                return estimator_cls(n_jobs=n_jobs_config)  # Instantiate estimator with n_jobs
            except TypeError:  # If provided class doesn't accept n_jobs
                return estimator_cls()  # Instantiate using no-arg constructor
        except Exception:  # If instantiation fails for any other reason
            return RandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=n_jobs_config
            )  # Fallback to RandomForest
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_fpr_fnr_from_labels(y_true, y_pred):
    """
    Compute FPR/FNR from label vectors for binary and multiclass tasks.

    :param y_true: True labels (array-like).
    :param y_pred: Predicted labels (array-like).
    :return: Tuple (fpr, fnr) as floats.
    """

    try:
        y_true_arr = np.asarray(y_true)  # Convert true labels to numpy array for robust numeric operations
        y_pred_arr = np.asarray(y_pred)  # Convert predicted labels to numpy array for robust numeric operations
        labels_union = np.unique(
            np.concatenate((y_true_arr, y_pred_arr))
        )  # Build full class space from true and predicted labels

        if labels_union.size == 2:  # Use direct binary confusion-matrix computation when exactly two classes exist
            tn, fp, fn, tp = confusion_matrix(
                y_true_arr, y_pred_arr, labels=labels_union
            ).ravel()  # Compute binary confusion-matrix terms
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # Compute binary false positive rate with denominator guard
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # Compute binary false negative rate with denominator guard
            return float(fpr), float(fnr)  # Return binary FPR/FNR as floats

        cm = confusion_matrix(
            y_true_arr, y_pred_arr, labels=labels_union
        )  # Compute multiclass confusion matrix over full class space
        supports = cm.sum(axis=1).astype(float)  # Extract per-class support for weighted aggregation

        fpr_per_class = []  # Collect per-class one-vs-rest false positive rates
        fnr_per_class = []  # Collect per-class one-vs-rest false negative rates

        for i in range(cm.shape[0]):  # Iterate each class for one-vs-rest decomposition
            tp = cm[i, i]  # Compute true positives for class i
            fn = cm[i, :].sum() - tp  # Compute false negatives for class i
            fp = cm[:, i].sum() - tp  # Compute false positives for class i
            tn = cm.sum() - (tp + fn + fp)  # Compute true negatives for class i
            fpr_i = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # Compute per-class FPR with denominator guard
            fnr_i = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # Compute per-class FNR with denominator guard
            fpr_per_class.append(fpr_i)  # Save per-class FPR for weighted mean
            fnr_per_class.append(fnr_i)  # Save per-class FNR for weighted mean

        fpr = (
            float(np.average(fpr_per_class, weights=supports)) if len(fpr_per_class) > 0 else 0.0
        )  # Compute support-weighted multiclass FPR
        fnr = (
            float(np.average(fnr_per_class, weights=supports)) if len(fnr_per_class) > 0 else 0.0
        )  # Compute support-weighted multiclass FNR

        return fpr, fnr  # Return multiclass FPR/FNR as floats
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_fold_metrics(y_true, y_pred):
    """
    Compute standard binary/multiclass classification metrics for one fold.

    :param y_true: True labels (array-like).
    :param y_pred: Predicted labels (array-like).
    :return: Tuple (acc, prec, rec, f1, fpr, fnr) of float values.
    """

    try:
        acc = accuracy_score(y_true, y_pred)  # Calculate accuracy metric
        prec = precision_score(
            y_true, y_pred, average="weighted", zero_division=cast(Any, 0)
        )  # Calculate weighted precision
        rec = recall_score(y_true, y_pred, average="weighted", zero_division=cast(Any, 0))  # Calculate weighted recall
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=cast(Any, 0))  # Calculate weighted F1-score
        fpr, fnr = compute_fpr_fnr_from_labels(y_true, y_pred)  # Compute robust FPR/FNR for binary and multiclass folds
        return acc, prec, rec, f1, fpr, fnr  # Return all six metrics as a tuple
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def safe_cv_predict(model, X_val, y_train_np):
    """
    Predict class labels using explicit class-space alignment to prevent shape broadcast errors.

    Iterates each tree in the forest and accumulates probability predictions into a
    full-class-space matrix using searchsorted-based column mapping, preventing
    ValueError when bootstrap-sampled trees have fewer classes than the forest.

    :param model: Fitted RandomForestClassifier instance to use for prediction.
    :param X_val: Validation feature matrix of shape (n_samples, n_features).
    :param y_train_np: Full training label array used to derive the complete class space.
    :return: Predicted class label array of shape (n_samples,).
    """

    try:
        all_classes = np.unique(y_train_np)  # Derive full class space from complete training labels
        if CONFIG.get("genetic_algorithm", {}).get("multiprocessing", {}).get("performance_candidate"):
            proba_sum = ordered_tree_probabilities(model, X_val, all_classes, max(1, getattr(model, "n_jobs", 1) or 1))
            return all_classes[np.argmax(proba_sum, axis=1)]
        n_samples = X_val.shape[0]  # Number of validation samples for probability matrix allocation
        n_all_classes = len(all_classes)  # Total number of unique classes for probability matrix width
        proba_sum = np.zeros(
            (n_samples, n_all_classes), dtype=np.float64
        )  # Pre-allocate aligned probability accumulation matrix

        for tree in model.estimators_:  # Iterate each tree to accumulate class-aligned probabilities
            tree_proba = tree.predict_proba(
                X_val
            )  # Obtain per-tree probability array (may have fewer columns than full class space)
            tree_classes = tree.classes_  # Retrieve the class labels this specific tree was trained on
            col_idx = np.searchsorted(
                all_classes, tree_classes
            )  # Map each tree class to its index in the full class space
            proba_sum[:, col_idx] += tree_proba  # Accumulate aligned tree probabilities into the full-class matrix

        proba_sum /= len(model.estimators_)  # Normalize accumulated probabilities by total number of trees
        return all_classes[
            np.argmax(proba_sum, axis=1)
        ]  # Return predicted class labels via argmax over aligned probabilities
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def run_cv_fold_loop(X_train_sel, y_train_np, splits, estimator_cls, n_cv_folds):
    """
    Execute the cross-validation fold loop for individual fitness evaluation.

    Iterates over the provided StratifiedKFold splits, fitting an estimator on each
    training fold, predicting on the validation fold, and recording six classification
    metrics. Applies early stopping based on the configured accuracy threshold.

    :param X_train_sel: Feature-selected training array (rows x selected features).
    :param y_train_np: Training labels as a numpy array.
    :param splits: List of (train_idx, val_idx) tuples from StratifiedKFold.
    :param estimator_cls: Classifier class passed to "instantiate_estimator".
    :param n_cv_folds: Total number of CV folds (used to allocate the metrics array).
    :return: Tuple "(metrics, fold_count, early_stop_triggered)" where "metrics" is a
             pre-allocated (n_cv_folds x 6) float array, "fold_count" is the number of
             folds that completed, and "early_stop_triggered" is a bool.
    """

    try:
        metrics = np.empty(
            (n_cv_folds, 6), dtype=float
        )  # Pre-allocate metrics array for each fold: [acc, prec, rec, f1, fpr, fnr]
        fold_count = 0  # Track how many folds actually ran
        early_stop_triggered = False  # Flag for early stopping
        for fold_idx, (train_idx, val_idx) in enumerate(splits):  # For each fold
            model = instantiate_estimator(estimator_cls)  # Instantiate the model
            y_train_fold = y_train_np[train_idx]  # Get training fold labels
            y_val_fold = y_train_np[val_idx]  # Get validation fold labels
            model.fit(X_train_sel[train_idx], y_train_fold)  # Fit the model on the training fold
            y_pred = safe_cv_predict(
                model, X_train_sel[val_idx], y_train_np
            )  # Predict on the validation fold using class-aligned safe prediction
            acc, prec, rec, f1, fpr, fnr = compute_fold_metrics(
                y_val_fold, y_pred
            )  # Compute all six classification metrics for this CV fold
            metrics[fold_count] = [acc, prec, rec, f1, fpr, fnr]  # Write metrics directly to pre-allocated array
            fold_count += 1  # Increment fold counter
            if (
                fold_idx < CONFIG["genetic_algorithm"]["early_stop"]["folds"]
                and acc < CONFIG["genetic_algorithm"]["early_stop"]["acc_threshold"]
            ):  # Early stopping: If accuracy is below threshold in first few folds, break
                early_stop_triggered = True  # Set flag
                break  # Stop evaluating further folds for this individual
        return (
            metrics,
            fold_count,
            early_stop_triggered,
        )  # Return metrics array, completed fold count, and early-stop flag
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def evaluate_feature_mask_holdout(X_train_sel, y_train, estimator_cls, mask_tuple, num_features_selected):
    """
    Evaluate a feature mask (binary selection vector) using a simple holdout split when StratifiedKFold fails.

    Falls back to a single 80/20 train-validation split on the training data only,
    avoiding any data leakage from the held-out test set. The result is cached
    before returning.

    :param X_train_sel: Feature-selected training array (selected by the feature mask binary vector).
    :param y_train: Full training labels.
    :param estimator_cls: Classifier class passed to "instantiate_estimator".
    :param mask_tuple: Hashable tuple form of the feature mask (used as cache key).
    :param num_features_selected: Number of active features (included in result tuple).
    :return: Result tuple (cv_acc, cv_prec, cv_rec, cv_f1, cv_fpr, cv_fnr,
             test_acc, test_prec, test_rec, test_f1, test_fpr, test_fnr, num_features).
    """

    try:
        X_train_fold, X_val_fold, y_train_fold, y_val_fold = train_test_split(
            X_train_sel, y_train, test_size=0.2, random_state=42, stratify=y_train
        )  # Split training data into train/validation folds avoiding test-set leakage
        model = instantiate_estimator(estimator_cls)  # Instantiate the model for holdout evaluation
        model.fit(X_train_fold, y_train_fold)  # Fit on train fold
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1  # Keep probability accumulation in original serial order.
        y_pred = model.predict(X_val_fold)  # Predict on validation fold (NOT test set)
        acc, prec, rec, f1, fpr, fnr = compute_fold_metrics(
            y_val_fold, y_pred
        )  # Compute all six classification metrics for holdout validation
        result = (
            acc,
            prec,
            rec,
            f1,
            fpr,
            fnr,
            0,
            0,
            0,
            0,
            0,
            0,
            num_features_selected,
        )  # Validation metrics as CV, placeholder test values, with feature count
        if estimator_cls is None and (GA_FITNESS_ID is not None or GA_WORKER_DATA is not None):
            with fitness_cache_lock:
                fitness_cache[mask_tuple] = result
        return result  # Return the holdout evaluation result
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def evaluate_feature_mask(
    feature_mask,
    X_train,
    y_train,
    estimator_cls=None,
):
    """
    Evaluate a feature mask using N_CV_FOLDS-fold Stratified Cross-Validation
    (the binary vector indicates selected features).
    on the training set only (não combina train+test para evitar data leakage).

    :param feature_mask: A list representing the feature mask (binary selection vector for feature selection).
    :param X_train: Training feature set.
    :param y_train: Training target variable.
    :param estimator_cls: Classifier class to use (default: RandomForestClassifier).
    :return: Tuple containing CV and test accuracy, precision, recall, F1-score,
        FPR, and FNR values.
    """

    try:
        num_features_selected = sum(feature_mask)  # Count number of selected features for multi-objective optimization

        if num_features_selected == 0:  # If no features are selected
            return (
                0,
                0,
                0,
                0,
                1,
                1,
                0,
                0,
                0,
                0,
                1,
                1,
                num_features_selected,
            )  # Return worst possible scores for CV and test, with feature count

        mask_tuple = tuple(feature_mask)  # Convert feature mask to tuple for hashing

        with fitness_cache_lock:  # Thread-safe cache access
            if (
                estimator_cls is None
                and (GA_FITNESS_ID is not None or GA_WORKER_DATA is not None)
                and mask_tuple in fitness_cache
            ):  # Scoped standard RF cache only
                return fitness_cache[mask_tuple]  # Return cached result

        mask = np.array(feature_mask, dtype=bool)  # Create boolean mask from feature mask
        X_train_sel = X_train[:, mask]  # Select features based on the mask

        n_cv_folds = (
            CONFIG.get("genetic_algorithm", {}).get("cross_validation", {}).get("n_folds", 10)
        )  # Use configurable constant

        try:  # Try to create StratifiedKFold splits
            skf = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=42)  # n_cv_folds-fold Stratified CV
            global GA_CV_SPLITS
            if GA_FITNESS_ID is not None or GA_WORKER_DATA is not None:
                if GA_CV_SPLITS is None:
                    splits = list(skf.split(X_train_sel, y_train))
                    if sum(train.nbytes + val.nbytes for train, val in splits) <= 512 * 1024**2:
                        GA_CV_SPLITS = splits
                else:
                    splits = GA_CV_SPLITS
            else:
                splits = list(skf.split(X_train_sel, y_train))
        except Exception as e:  # If StratifiedKFold fails (e.g., too few samples per class)
            print(
                f"{BackgroundColors.YELLOW}Warning: StratifiedKFold failed ({type(e).__name__}: {str(e)}), using simple"
                f" holdout validation on training data only.{Style.RESET_ALL}"
            )  # Output warning message
            return evaluate_feature_mask_holdout(
                X_train_sel, y_train, estimator_cls, mask_tuple, num_features_selected
            )  # Delegate to holdout fallback evaluation

        y_train_np = np.array(y_train)  # Convert y_train to numpy array for fast indexing

        metrics, fold_count, early_stop_triggered = run_cv_fold_loop(
            X_train_sel, y_train_np, splits, estimator_cls, n_cv_folds
        )  # Execute CV fold loop with early stopping

        if early_stop_triggered:  # When early stopping triggers, return worst-case fitness
            result = (
                0,
                0,
                0,
                0,
                1,
                1,
                0,
                0,
                0,
                0,
                1,
                1,
                num_features_selected,
            )  # type: tuple[Any, ...]  # Worst possible scores with feature count
            if estimator_cls is None and (GA_FITNESS_ID is not None or GA_WORKER_DATA is not None):
                with fitness_cache_lock:
                    fitness_cache[mask_tuple] = result
            return result  # Return the worst-case result due to early stopping

        means = (
            np.mean(metrics[:fold_count], axis=0) if fold_count > 0 else np.zeros(6)
        )  # Calculate means for completed folds only
        acc, prec, rec, f1, fpr, fnr = means  # Unpack mean metrics

        test_acc, test_prec, test_rec, test_f1, test_fpr, test_fnr = 0, 0, 0, 0, 0, 0  # Placeholder test metrics

        result = (
            acc,
            prec,
            rec,
            f1,
            fpr,
            fnr,
            test_acc,
            test_prec,
            test_rec,
            test_f1,
            test_fpr,
            test_fnr,
            num_features_selected,
        )  # Prepare result tuple with feature count

        if estimator_cls is None and (GA_FITNESS_ID is not None or GA_WORKER_DATA is not None):
            with fitness_cache_lock:
                fitness_cache[mask_tuple] = result

        return result  # Return vectorized average metrics with feature count for multi-objective optimization
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def ga_fitness(feature_mask, fitness_func):
    """
    Global fitness function for GA multi-objective evaluation to avoid pickle issues with local functions.

    :param feature_mask: Feature mask (binary selection vector) to evaluate.
    :param fitness_func: Partial function for evaluation.
    :return: Tuple with (F1-score, -num_features) for multi-objective optimization (maximize F1, minimize features)
    """

    try:
        evaluation_result = fitness_func(feature_mask)  # Evaluate feature mask to get full metrics tuple
        f1_score = evaluation_result[3]  # Extract F1-score (index 3 in metrics tuple)
        num_features = evaluation_result[12]  # Extract number of selected features (index 12 in extended metrics tuple)
        return (
            f1_score,
            -num_features,
        )  # Return multi-objective fitness: maximize F1-score, minimize feature count (via negative)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def fit_final_rf(model, X, y):
    # The coordinator runs final stages synchronously after the mask batch has
    # returned every result, or after the pool has been joined at sweep end.
    if GA_COORDINATOR_BUDGET is None or GA_WORKER_DATA is not None:
        return model.fit(X, y)
    if GA_BATCH_ACTIVE:
        raise RuntimeError("Cannot reserve coordinator CPU jobs during a mask batch")
    if CONFIG.get("execution", {}).get("verbose"):
        print(f"[GA] Coordinator final fit reserved={GA_COORDINATOR_BUDGET}/{GA_COORDINATOR_BUDGET}", flush=True)
    return fit_with_reserved_jobs(model, X, y, GA_COORDINATOR_BUDGET)


def evaluate_feature_mask_with_test(feature_mask, X_train, y_train, X_test, y_test, estimator_cls=None):
    """
    Evaluate a feature mask (binary selection vector) with FULL test-set metrics. Use this only for the
    final best feature mask re-evaluation (not during GA evolution loop).

    This computes 10-fold CV metrics AND trains a model on full training
    data to produce test-set metrics — unlike evaluate_feature_mask() which
    defers test evaluation to avoid waste during the GA loop.

    :param feature_mask: Binary feature mask (list) for feature selection.
    :param X_train: Training feature set (numpy array).
    :param y_train: Training target variable (numpy array).
    :param X_test: Testing feature set (numpy array).
    :param y_test: Testing target variable (numpy array).
    :param estimator_cls: Classifier class to use (default: RandomForestClassifier).
    :return: 12-element tuple: (cv_acc, cv_prec, cv_rec, cv_f1, cv_fpr, cv_fnr,
             test_acc, test_prec, test_rec, test_f1, test_fpr, test_fnr)
    """

    try:
        if sum(feature_mask) == 0:  # If no features are selected
            return 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1  # Return worst possible scores

        mask_key = tuple(feature_mask)
        cv_result = GA_STORE.get(mask_key) if GA_STORE is not None and estimator_cls is None else None
        if cv_result is None:
            cv_result = evaluate_feature_mask(feature_mask, X_train, y_train, estimator_cls)
            if GA_STORE is not None and estimator_cls is None:
                GA_STORE.put(mask_key, cv_result)
        cv_acc, cv_prec, cv_rec, cv_f1, cv_fpr, cv_fnr = cv_result[:6]  # Extract CV metrics

        mask = np.array(feature_mask, dtype=bool)  # Create boolean mask from feature mask
        X_train_sel = X_train[:, mask]  # Select training features
        X_test_sel = X_test[:, mask]  # Select test features

        model = instantiate_estimator(estimator_cls)  # Instantiate model
        fit_final_rf(model, X_train_sel, y_train)  # Train on full training set
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
        y_pred_test = model.predict(X_test_sel)  # Predict on test set

        test_acc = accuracy_score(y_test, y_pred_test)  # Calculate test accuracy
        test_prec = precision_score(
            y_test, y_pred_test, average="weighted", zero_division=cast(Any, 0)
        )  # Calculate test precision
        test_rec = recall_score(
            y_test, y_pred_test, average="weighted", zero_division=cast(Any, 0)
        )  # Calculate test recall
        test_f1 = f1_score(
            y_test, y_pred_test, average="weighted", zero_division=cast(Any, 0)
        )  # Calculate test F1-score
        test_fpr, test_fnr = compute_fpr_fnr_from_labels(
            y_test, y_pred_test
        )  # Compute robust test FPR/FNR for binary and multiclass predictions

        return (
            cv_acc,
            cv_prec,
            cv_rec,
            cv_f1,
            cv_fpr,
            cv_fnr,
            test_acc,
            test_prec,
            test_rec,
            test_f1,
            test_fpr,
            test_fnr,
        )  # Return combined CV and test metrics
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_generation_state(output_dir, state_id):
    path, _ = state_file_paths(output_dir, state_id)
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as stream:
        return pickle.load(stream)


def recreate_population_from_lists(toolbox, pop_lists):
    """
    Create DEAP individual objects from plain lists using registered toolbox.individual.

    :param toolbox: DEAP toolbox with "individual" registered
    :param pop_lists: iterable of bit-lists
    :return: list of individuals or empty list on error
    """

    try:
        population = []  # Initialize an empty list for the population
        try:  # Attempt to recreate the population
            for bits in pop_lists:  # Iterate over each bit list in pop_lists
                ind = toolbox.individual()  # Create a new individual using the toolbox
                for i, b in enumerate(bits):  # Iterate over each bit in the list
                    try:  # Try to convert the bit to int
                        ind[i] = int(b)  # Set the individual's gene to the integer value
                    except Exception:  # If conversion fails
                        ind[i] = b  # Set the individual's gene to the original value
                ind.fitness.values = ()  # Initialize fitness values as empty tuple
                population.append(ind)  # Add the individual to the population
        except Exception:  # If any error occurs during recreation
            return []  # Return an empty list
        return population  # Return the recreated population
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_and_apply_generation_state(toolbox, population, output_dir, state_id, run=None, hof=None):
    if not CONFIG["execution"]["resume_progress"] or not state_id:
        return 1, {}
    payload = load_generation_state(output_dir, state_id)
    if payload is None:
        return 1, {}

    def restore(saved):
        bits, fitness = saved
        individual = creator.Individual(bits)
        if fitness:
            individual.fitness.values = fitness
        return individual

    population[:] = [restore(saved) for saved in payload["population"]]
    if hof is not None:
        hof.clear()
        if payload["hof"] is not None:
            hof.insert(restore(payload["hof"]))
    random.setstate(payload["random_state"])
    np.random.set_state(payload["numpy_state"])
    start = payload["gen"] + 1
    record_validated_recovery(state_id, f"GA generation {payload['gen']} for run {run}; RNG restored")
    print(f"[GA] Recovered generation {payload['gen']} for run {run}; next={start}", flush=True)
    return start, payload["history"]


def save_generation_state(output_dir, state_id, gen, population, hof_best, history_data):
    path, _ = state_file_paths(output_dir, state_id)

    def pack(ind):
        return list(ind), tuple(ind.fitness.values)

    payload = {
        "gen": int(gen),
        "population": [pack(ind) for ind in population],
        "hof": pack(hof_best) if hof_best is not None else None,
        "history": history_data,
        "random_state": random.getstate(),
        "numpy_state": np.random.get_state(),
    }
    atomic_pickle(path, payload, CONFIG["genetic_algorithm"]["caching"]["pickle_protocol"])


def compute_population_aggregate_metrics(population):
    """
    Compute all population-level aggregate metrics for one generation.

    Calculates average F1-score, average feature count, Pareto front size,
    hypervolume, and diversity from the current generation's population.
    Individual metric failures are silently absorbed, returning 0.0 defaults.

    :param population: Current generation population (list of individuals with fitness).
    :return: Tuple of (avg_f1, avg_features, pareto_size, hypervolume, diversity).
    """

    try:
        try:  # Track population average F1 score
            valid_f1_scores = [
                ind.fitness.values[0] for ind in population if ind.fitness.valid and len(ind.fitness.values) > 0
            ]  # Extract valid F1 scores from population
            avg_f1 = sum(valid_f1_scores) / len(valid_f1_scores) if valid_f1_scores else 0.0  # Calculate average F1
        except Exception:  # If calculation fails
            avg_f1 = 0.0  # Default to zero

        try:  # Track population average feature count
            valid_feature_counts = [
                -ind.fitness.values[1] for ind in population if ind.fitness.valid and len(ind.fitness.values) > 1
            ]  # Extract valid feature counts (negate second objective)
            avg_features = (
                sum(valid_feature_counts) / len(valid_feature_counts) if valid_feature_counts else 0.0
            )  # Calculate average feature count
        except Exception:  # If calculation fails
            avg_features = 0.0  # Default to zero

        try:  # Track Pareto front size
            pareto_front = extract_pareto_front(population)  # Extract Pareto front from population
            pareto_size = len(pareto_front)  # Count Pareto front individuals
        except Exception:  # If extraction fails
            pareto_size = 0  # Default to zero

        try:  # Track hypervolume metric
            pareto_front_hv = extract_pareto_front(population)  # Extract Pareto front for hypervolume computation
            hv = calculate_hypervolume(pareto_front_hv)  # Calculate hypervolume for Pareto front
            if hv is None:  # If hypervolume calculation returns None
                hypervolume = 0.0  # Default to zero
            else:  # If hypervolume is valid
                try:  # Try to convert hypervolume to float
                    hypervolume = float(hv)  # Convert to float
                except Exception:  # If conversion fails
                    hypervolume = 0.0  # Default to zero
        except Exception:  # If calculation fails
            hypervolume = 0.0  # Default to zero

        try:  # Track population diversity
            diversity = float(calculate_population_diversity(population))  # Calculate and convert diversity metric
        except Exception:  # If calculation fails
            diversity = 0.0  # Default to zero

        return avg_f1, avg_features, pareto_size, hypervolume, diversity  # Return all five aggregate metrics
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def update_generation_histories(
    population,
    current_best_fitness_f1,
    current_best_num_features,
    fitness_history,
    best_features_history,
    avg_f1_history,
    avg_features_history,
    pareto_size_history,
    hypervolume_history,
    diversity_history,
):
    """
    Append per-generation metrics to all seven GA history lists in-place.

    Individual metric failures are silently absorbed to avoid interrupting
    the generation loop.

    :param population: Current generation population (list of individuals).
    :param current_best_fitness_f1: Best F1-score for the current generation (float or None).
    :param current_best_num_features: Feature count of best individual (int or None).
    :param fitness_history: Collects best F1-score per generation.
    :param best_features_history: Collects best feature count per generation.
    :param avg_f1_history: Collects population average F1-score per generation.
    :param avg_features_history: Collects population average feature count per generation.
    :param pareto_size_history: Collects Pareto front size per generation.
    :param hypervolume_history: Collects hypervolume metric per generation.
    :param diversity_history: Collects population diversity per generation.
    :return: None (mutates all history lists in-place).
    """

    try:
        try:  # Try to append best fitness to history
            fitness_history.append(
                float(current_best_fitness_f1) if current_best_fitness_f1 is not None else np.nan
            )  # Record best F1-score for convergence tracking
        except Exception:  # If conversion fails
            fitness_history.append(np.nan)  # Record NaN

        try:  # Track number of features in best individual
            best_features_history.append(
                int(current_best_num_features) if current_best_num_features is not None else 0
            )  # Record best feature count
        except Exception:  # If tracking fails
            best_features_history.append(0)  # Record zero

        avg_f1, avg_features, pareto_size, hypervolume, diversity = compute_population_aggregate_metrics(
            population
        )  # Compute all population-level aggregate metrics for this generation
        avg_f1_history.append(avg_f1)  # Record population average F1-score
        avg_features_history.append(avg_features)  # Record population average feature count
        pareto_size_history.append(pareto_size)  # Record Pareto front size
        hypervolume_history.append(hypervolume)  # Record hypervolume metric
        diversity_history.append(diversity)  # Record population diversity metric
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_ga_output_dir(csv_path):
    """
    Resolve the canonical GA output directory from configuration.

    Consults CONFIG["genetic_algorithm"]["export"]["results_dir"]; if absent,
    defaults to "Feature_Analysis/Genetic_Algorithm" resolved relative to the
    directory that contains "csv_path".

    :param csv_path: Path to the source dataset CSV file.
    :return: Absolute path string for the GA output directory.
    """

    try:
        ga_export_cfg = CONFIG.get("genetic_algorithm", {}).get("export", {})  # Read GA export configuration section
        ga_results_dir_raw = ga_export_cfg.get("results_dir") or os.path.join(
            "Feature_Analysis", "Genetic_Algorithm"
        )  # Use configured dir or default subdirectory
        if os.path.isabs(ga_results_dir_raw):  # If results dir is an absolute path
            return os.path.abspath(os.path.expanduser(ga_results_dir_raw))  # Normalize and return the absolute path
        base_dir = (
            os.path.dirname(csv_path) if csv_path else "."
        )  # Use dataset directory as base for relative path resolution
        return os.path.abspath(
            os.path.expanduser(os.path.join(base_dir, ga_results_dir_raw))
        )  # Resolve relative path against dataset directory
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def initialize_ga_history_lists(loaded_history):
    """
    Initialize the seven per-generation history lists from a previously loaded state.

    When resuming a run each list is pre-populated from the loaded state dictionary;
    otherwise an empty list is returned for each metric.

    :param loaded_history: Dictionary returned by "load_and_apply_generation_state", or None.
    :return: Tuple of seven lists in order: (fitness_history, best_features_history,
             avg_f1_history, avg_features_history, pareto_size_history,
             hypervolume_history, diversity_history).
    """

    try:
        hist = loaded_history if isinstance(loaded_history, dict) else {}  # Normalize None or non-dict to empty dict
        fitness_history = hist.get("best_f1", [])  # Best F1 scores per generation
        best_features_history = hist.get("best_features", [])  # Best feature counts per generation
        avg_f1_history = hist.get("avg_f1", [])  # Population average F1 per generation
        avg_features_history = hist.get("avg_features", [])  # Population average feature count per generation
        pareto_size_history = hist.get("pareto_size", [])  # Pareto front size per generation
        hypervolume_history = hist.get("hypervolume", [])  # Hypervolume metric per generation
        diversity_history = hist.get("diversity", [])  # Population diversity per generation
        return (
            fitness_history,
            best_features_history,
            avg_f1_history,
            avg_features_history,
            pareto_size_history,
            hypervolume_history,
            diversity_history,
        )  # Return all seven history lists as a tuple
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_ga_history_data_dict(
    fitness_history,
    best_features_history,
    avg_f1_history,
    avg_features_history,
    pareto_size_history,
    hypervolume_history,
    diversity_history,
):
    """
    Build the consolidated per-generation history dictionary used for state persistence
    and downstream plot generation.

    :param fitness_history: List of best F1-score values, one per completed generation.
    :param best_features_history: List of best feature counts, one per completed generation.
    :param avg_f1_history: List of population-average F1 values, one per generation.
    :param avg_features_history: List of population-average feature counts, one per generation.
    :param pareto_size_history: List of Pareto front sizes, one per generation.
    :param hypervolume_history: List of hypervolume values, one per generation.
    :param diversity_history: List of population diversity values, one per generation.
    :return: Dictionary with keys "best_f1", "best_features", "avg_f1", "avg_features",
             "pareto_size", "hypervolume", "diversity".
    """

    try:
        return {  # Build consolidated history dictionary
            "best_f1": fitness_history,  # Best F1 score per generation (backward compatible key)
            "best_features": best_features_history,  # Best feature count per generation
            "avg_f1": avg_f1_history,  # Population average F1 per generation
            "avg_features": avg_features_history,  # Population average feature count per generation
            "pareto_size": pareto_size_history,  # Pareto front size per generation
            "hypervolume": hypervolume_history,  # Hypervolume metric per generation
            "diversity": diversity_history,  # Population diversity per generation
        }
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def evaluate_feature_masks_verbose(
    invalid_feature_masks, toolbox, run=None, runs=None, gen=None, n_generations=None, pop_size=None
):
    """Common evaluation path for both logging modes; completion order is not GA order."""
    global GA_BATCH_ACTIVE
    verbose = CONFIG.get("execution", {}).get("verbose", False)
    context = f"[GA][RUN {run}/{runs}][GEN {gen}/{n_generations}][POP {pop_size}]"
    total = len(invalid_feature_masks)
    completed_count = 0
    recovered_count = 0
    computed_unique = 0
    batch_start = time.perf_counter()
    with tqdm(total=total, desc=context + " Evaluating masks", unit="mask", disable=not verbose, leave=False) as bar:

        def cached(mask):
            if GA_FITNESS_ID is None:
                return None  # No cross-batch reuse without a verified sweep identity.
            result = fitness_cache.get(mask)
            if result is None and GA_STORE is not None:
                result = GA_STORE.get(mask)
                if result is not None:
                    fitness_cache[mask] = result
            return result

        def save(mask, result):
            if GA_STORE is not None:
                GA_STORE.put(mask, result)
            fitness_cache[mask] = result

        def completed(mask, fit, count, recovered):
            nonlocal completed_count, recovered_count, computed_unique
            computed_unique += int(not recovered)
            completed_count += count
            recovered_count += count if recovered else 0
            bar.update(count)
            if verbose:
                print(
                    f"{context}[MASKS {completed_count}/{total}] "
                    f"{'Recovered' if recovered else 'Computed'} mask={''.join(map(str, mask))} "
                    f"fitness={fit[0]} selected_features={-fit[1]} requests={count}",
                    flush=True,
                )

        executor = getattr(toolbox, "ga_executor", None)  # type: Any
        evaluator = ga_worker_evaluate if executor is not None else toolbox.ga_metrics
        target = getattr(executor, "ga_hybrid_target", None)  # type: Any
        budget = getattr(executor, "ga_hybrid_budget", None)

        def pending_changed(remaining):
            active = min(GA_ACTIVE_WORKERS, remaining)
            previous = target.value
            target.value = active
            if previous != active and active:
                print(
                    f"{context} Hybrid: {active} active-mask slots, up to {hybrid_jobs(budget, active)} RF jobs per"
                    f" next fit, {remaining} uncached remaining",
                    flush=True,
                )

        reservation = None
        if getattr(executor, "ga_reserved_budget", None) is not None:

            def reservation(masks):  # noqa: F811 - replaces the empty reservation sentinel
                def report(action, mask, jobs, total):
                    if verbose:
                        print(
                            f"{context} CPU {action}: mask={''.join(map(str, mask))} jobs={jobs}"
                            f" reserved={total}/{budget}",
                            flush=True,
                        )

                return reserved_results(
                    executor, masks, evaluator, budget, GA_ACTIVE_WORKERS, report, quotas=executor.ga_quotas
                )

        if GA_BATCH_ACTIVE:
            raise RuntimeError("Concurrent GA batches are unsupported")
        GA_BATCH_ACTIVE = True
        try:
            results = evaluate_batch(
                invalid_feature_masks,
                evaluator,
                cached,
                save,
                completed,
                executor,
                pending_changed if target is not None and reservation is None else None,
                reserved=reservation,
            )
        finally:
            GA_BATCH_ACTIVE = False
    print(
        f"{context} completed={total}, recovered={recovered_count},"
        f" unique={len(set(map(tuple, invalid_feature_masks)))}, new_unique={computed_unique},"
        f" batch_seconds={time.perf_counter() - batch_start:.3f}",
        flush=True,
    )
    toolbox.dashboard_batch = {
        "requested_masks": total,
        "completed_mask_requests": completed_count,
        "recovered_mask_requests": recovered_count,
        "computed_unique_masks": computed_unique,
        "unique_masks": len(set(map(tuple, invalid_feature_masks))),
        "batch_seconds": time.perf_counter() - batch_start,
    }
    return results


def create_and_evaluate_offspring(
    population, toolbox, cxpb, mutpb, run=None, runs=None, gen=None, n_generations=None, pop_size=None
):
    """
    Apply crossover and mutation to produce offspring, then evaluate feature
    masks (binary selection vectors) with invalid fitness.

    :param population: Current population used as the basis for offspring.
    :param toolbox: DEAP toolbox with registered operators.
    :param cxpb: Crossover probability.
    :param mutpb: Mutation probability.
    :param run: Current run index for structured evaluation logging.
    :param runs: Total number of runs for structured evaluation logging.
    :param gen: Current generation index for structured evaluation logging.
    :param n_generations: Total number of generations for structured evaluation logging.
    :param pop_size: Population size for structured evaluation logging.
    :return: Tuple of (offspring list, number of feature masks that were evaluated).
    """

    try:
        offspring = algorithms.varAnd(population, toolbox, cxpb=cxpb, mutpb=mutpb)  # Apply crossover and mutation

        invalid_feature_masks = [
            feature_mask for feature_mask in offspring if not feature_mask.fitness.valid
        ]  # Filter to only feature masks needing evaluation

        if invalid_feature_masks:  # If there are feature masks to evaluate
            run_label = f"{run}" if run is not None else "?"  # Format run index for structured evaluation log label
            runs_label = f"{runs}" if runs is not None else "?"  # Format total runs for structured evaluation log label
            gen_label = (
                f"{gen}" if gen is not None else "?"
            )  # Format generation index for structured evaluation log label
            gens_label = (
                f"{n_generations}" if n_generations is not None else "?"
            )  # Format total generations for structured evaluation log label
            pop_label = (
                f"{pop_size}" if pop_size is not None else "?"
            )  # Format population size for structured evaluation log label
            n_invalid = len(
                invalid_feature_masks
            )  # Number of feature masks requiring fitness evaluation this generation
            verbose_output(
                f"[GA][RUN {run_label}/{runs_label}][GEN {gen_label}/{gens_label}][POP {pop_label}][MASKS"
                f" {n_invalid}/{n_invalid}] Evaluating feature masks batch | config: generations={gens_label},"
                f" runs={runs_label}, pop_size={pop_label}",
                "",
            )  # Emit structured evaluation batch log with GA configuration snapshot when verbose is enabled

            invalid_fits = evaluate_feature_masks_verbose(
                invalid_feature_masks,
                toolbox,
                run=run,
                runs=runs,
                gen=gen,
                n_generations=n_generations,
                pop_size=pop_size,
            )

            for feature_mask, fit in zip(
                invalid_feature_masks, invalid_fits
            ):  # Assign fitness to evaluated feature masks
                feature_mask.fitness.values = fit  # Set the fitness value

        return offspring, len(invalid_feature_masks)  # Return offspring and count of evaluated feature masks
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def evaluate_early_stop(current_best_f1, best_fitness, gens_without_improvement, early_stop_gens, gen):
    """
    Evaluate whether the GA should stop early due to fitness stagnation.

    :param current_best_f1: Best F1-score observed in the current generation.
    :param best_fitness: Best F1-score observed across all previous generations.
    :param gens_without_improvement: Counter of consecutive generations with no improvement.
    :param early_stop_gens: Number of stagnant generations before triggering early stop.
    :param gen: Current generation number (for logging).
    :return: Tuple of (updated_best_fitness, updated_gens_without_improvement, should_stop).
    """

    try:
        if best_fitness is None or (
            current_best_f1 is not None and current_best_f1 > best_fitness
        ):  # If new best fitness found
            return current_best_f1, 0, False  # Update best, reset counter, continue

        gens_without_improvement += 1  # Increment stagnation counter

        if gens_without_improvement >= early_stop_gens:  # Verify early-stop condition
            print(
                f"{BackgroundColors.YELLOW}Early stopping: No improvement in best fitness for {early_stop_gens}"
                f" generations. Stopping at generation {gen}.{Style.RESET_ALL}"
            )  # Print early stopping message
            return best_fitness, gens_without_improvement, True  # Signal loop termination

        return best_fitness, gens_without_improvement, False  # No improvement but not yet at threshold
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def evaluate_telegram_progress_milestone(
    gen, n_generations, telegram_enabled, show_progress, telegram_progress_pct, last_telegram_block
):
    """
    Determine whether a Telegram progress notification should be sent for the current generation.

    :param gen: Current generation number.
    :param n_generations: Total number of generations configured.
    :param telegram_enabled: Whether Telegram notifications are globally enabled.
    :param show_progress: Whether progress display is active (independent of Telegram eligibility).
    :param telegram_progress_pct: Percentage interval between notifications.
    :param last_telegram_block: Last percentage block that was notified.
    :return: Tuple of (should_send, updated_last_telegram_block).
    """

    try:
        should_send = False  # Initialize flag for Telegram progress notification
        if telegram_enabled and telegram_progress_pct > 0:  # Remote milestones are independent from terminal display.
            try:  # Try to determine if a percent milestone was reached
                current_pct = (gen * 100) // max(
                    1, int(n_generations)
                )  # Compute current generation progress percentage (0-100)
                current_block = current_pct // telegram_progress_pct  # Map progress to discrete notification block
                if current_block > last_telegram_block:  # Verify if a new notification block was entered
                    should_send = True  # Trigger Telegram notification for this milestone
                    last_telegram_block = current_block  # Advance the last-notified block tracker
            except Exception:  # On any error
                should_send = False  # Suppress notification on error
        return should_send, last_telegram_block  # Return send decision and updated block tracker
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def setup_ga_loop_state(
    toolbox, population, X_train, y_train, csv_path, pop_size, n_generations, cxpb, mutpb, run, hof=None
):
    """
    Register the GA fitness evaluator, read early-stop and fold configuration, resolve the output
    directory, compute a deterministic state ID, optionally restore a generation checkpoint, and
    initialise the seven per-generation tracking history lists.

    :param toolbox: DEAP toolbox whose ``evaluate`` attribute will be registered in-place.
    :param population: Current population list; mutated in-place when a checkpoint is restored.
    :param X_train: Training feature matrix forwarded to the fitness evaluator partial.
    :param y_train: Training target labels forwarded to the fitness evaluator partial.
    :param csv_path: CSV dataset path used to resolve the output directory and state ID.
    :param pop_size: Population size incorporated into the deterministic state ID.
    :param n_generations: Total generation count incorporated into the state ID.
    :param cxpb: Crossover probability incorporated into the state ID.
    :param mutpb: Mutation probability incorporated into the state ID.
    :param run: Run index (1-based) incorporated into the state ID.
    :return: Tuple of (folds, early_stop_gens, output_dir, state_id, start_gen,
                       fitness_history, best_features_history, avg_f1_history,
                       avg_features_history, pareto_size_history, hypervolume_history,
                       diversity_history).
    """

    try:
        fitness_func = partial(
            evaluate_feature_mask, X_train=X_train, y_train=y_train
        )  # Partial function for feature mask evaluation
        toolbox.ga_metrics = fitness_func
        toolbox.register(
            "evaluate", partial(ga_fitness, fitness_func=fitness_func)
        )  # Register the global fitness function

        early_stop_gens = (
            CONFIG.get("genetic_algorithm", {}).get("early_stop", {}).get("generations", 10)
        )  # Read configured early-stop patience from config
        folds = (
            CONFIG.get("genetic_algorithm", {}).get("cross_validation", {}).get("n_folds", 10)
        )  # Read configured number of CV folds from config

        output_dir = resolve_ga_output_dir(csv_path)  # Resolve canonical GA output directory from configuration
        state_id = compute_state_id(
            csv_path or "", pop_size or 0, n_generations, cxpb, mutpb, run or 0, folds, test_frac=None
        )  # Deterministic state id for resume/caching
        start_gen = 1  # Starting generation index (overridden if checkpoint found)

        start_gen, loaded_history = load_and_apply_generation_state(
            toolbox, population, output_dir, state_id, run=run, hof=hof
        )  # Load and apply saved generation state if available, updating start generation and history

        (
            fitness_history,
            best_features_history,
            avg_f1_history,
            avg_features_history,
            pareto_size_history,
            hypervolume_history,
            diversity_history,
        ) = initialize_ga_history_lists(
            loaded_history
        )  # Initialize seven per-generation history lists from loaded state (or empty)

        return (
            folds,
            early_stop_gens,
            output_dir,
            state_id,
            start_gen,
            fitness_history,
            best_features_history,
            avg_f1_history,
            avg_features_history,
            pareto_size_history,
            hypervolume_history,
            diversity_history,
        )  # Return all initialised loop state values for use in the main GA loop
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_generation_iteration_params(start_gen, n_generations, show_progress):
    """
    Build the generation iteration range and resolve Telegram progress notification settings.

    Creates either a tqdm-wrapped or plain range for the generation loop, then reads the
    Telegram configuration to determine whether progress milestone messages are enabled and
    at what percentage intervals they should be sent.

    :param start_gen: First generation index (1 for a fresh run, higher when resuming).
    :param n_generations: Total number of generations to execute.
    :param show_progress: Whether to wrap the range in a tqdm progress bar.
    :return: Tuple of (gen_range, telegram_enabled, telegram_progress_pct, last_telegram_block).
    """

    try:
        gen_range = (
            tqdm(range(start_gen, n_generations + 1), desc=f"{BackgroundColors.GREEN}Generations{Style.RESET_ALL}")
            if show_progress
            else range(start_gen, n_generations + 1)
        )  # Create generation range with progress bar if show_progress is enabled, otherwise use plain range
        telegram_cfg = (
            CONFIG.get("telegram", {}) if isinstance(CONFIG, dict) else {}
        )  # Read Telegram progress notification settings from config
        telegram_enabled = bool(telegram_cfg.get("enabled", True))  # Read Telegram enabled flag from config
        try:  # Try to parse Telegram progress percentage threshold
            telegram_progress_pct = int(telegram_cfg.get("progress_pct", 10))  # Integer percent between notifications
        except Exception:  # If parsing fails
            telegram_progress_pct = 10  # Fallback to 10% intervals
        last_telegram_block = -1  # Track last percentage block notified so we don't repeat

        return (
            gen_range,
            telegram_enabled,
            telegram_progress_pct,
            last_telegram_block,
        )  # Return generation range and Telegram config values
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def apply_offspring_progress_update(
    progress_state,
    n_evaluated,
    folds,
    progress_bar,
    dataset_name,
    csv_path,
    pop_size,
    max_pop,
    gen,
    n_generations,
    run,
    runs,
):
    """
    Increment the iteration counter in progress_state and refresh the progress bar after offspring evaluation.

    Atomically advances ``progress_state["current_it"]`` by ``n_evaluated * folds`` to account
    for the fitness evaluations just completed, then triggers a progress bar refresh.  All errors
    are silently swallowed so that progress tracking never interrupts GA execution.

    :param progress_state: Mutable progress-tracking dict (mutated in-place); skipped when None.
    :param n_evaluated: Number of offspring whose fitness was evaluated in this generation step.
    :param folds: Number of CV folds per evaluation; multiplier for the iteration counter.
    :param progress_bar: Optional tqdm progress bar instance to refresh; skipped when None.
    :param dataset_name: Dataset name forwarded to the progress bar description.
    :param csv_path: CSV path forwarded to the progress bar description.
    :param pop_size: Current population size forwarded to the progress bar description.
    :param max_pop: Maximum population size forwarded to the progress bar description.
    :param gen: Current generation index forwarded to the progress bar description.
    :param n_generations: Total generation count forwarded to the progress bar description.
    :param run: Current run index forwarded to the progress bar description.
    :param runs: Total number of runs forwarded to the progress bar description.
    :return: None
    """

    if not (
        progress_state and isinstance(progress_state, dict)
    ):  # Only proceed when a valid progress state dict was provided
        return  # Skip update if no valid progress state

    try:  # Try to update progress state
        progress_state["current_it"] = (
            int(progress_state.get("current_it", 0)) + n_evaluated * folds
        )  # Increment iteration counter by evaluations performed
        (
            update_progress_bar(
                progress_bar,
                dataset_name or "",
                csv_path or "",
                pop_size=pop_size,
                max_pop=max_pop,
                gen=gen,
                n_generations=n_generations,
                run=run,
                runs=runs,
                progress_state=progress_state,
            )
            if progress_bar
            else None
        )  # Refresh progress bar with updated state if provided
    except Exception:  # Silently ignore progress update errors
        pass  # Do nothing


def enforce_hof_elitism(population, hof):
    """
    Ensure the best Hall-of-Fame individual survives into the current population.

    When NSGA-II selection discards the all-time best individual, this function reinserts it
    in place of the last (worst-ranked) individual, preventing elite solutions from being
    accidentally lost during multi-objective selection.

    :param population: Current generation population list (mutated in-place when needed).
    :param hof: DEAP HallOfFame or similar container; its first element is the all-time best.
    :return: None
    """

    try:
        if hof and len(hof) > 0:  # If hall of fame has a best individual
            if hof[0] not in population:  # If the best individual is not in the new population
                population[-1] = hof[0]  # Replace the worst individual with the hall-of-fame best
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def persist_generation_state_if_needed(
    output_dir,
    state_id,
    gen,
    n_generations,
    population,
    hof,
    fitness_history,
    best_features_history,
    avg_f1_history,
    avg_features_history,
    pareto_size_history,
    hypervolume_history,
    diversity_history,
):
    """
    Checkpoint the current generation state to disk when resume-progress is enabled.

    Writes a generation-level checkpoint file at the configured save interval or on the final
    generation so that interrupted runs can be resumed from the last saved state.  All failures
    are silently swallowed to prevent checkpoint I/O from interrupting the genetic algorithm.

    :param output_dir: Directory where checkpoint files are written.
    :param state_id: Deterministic run identifier used to name the checkpoint file.
    :param gen: Current generation index being checkpointed.
    :param n_generations: Total generation count; triggers an unconditional save on the final gen.
    :param population: Current population list included in the checkpoint.
    :param hof: Hall of Fame; its best individual is persisted alongside the population.
    :param fitness_history: Per-generation best F1-score history list.
    :param best_features_history: Per-generation best feature count history list.
    :param avg_f1_history: Per-generation population average F1-score history list.
    :param avg_features_history: Per-generation population average feature count history list.
    :param pareto_size_history: Per-generation Pareto front size history list.
    :param hypervolume_history: Per-generation hypervolume history list.
    :param diversity_history: Per-generation population diversity history list.
    :return: None
    """

    if CONFIG["execution"]["resume_progress"] and state_id:
        history = build_ga_history_data_dict(
            fitness_history,
            best_features_history,
            avg_f1_history,
            avg_features_history,
            pareto_size_history,
            hypervolume_history,
            diversity_history,
        )
        save_generation_state(output_dir, state_id, gen, population, hof[0] if hof else None, history)


def update_global_generation_count(gen):
    """
    Thread-safely record the current generation index in the global GA_GENERATIONS_COMPLETED counter.

    :param gen: Current generation index to record as the number of completed generations.
    :return: The same gen value, suitable for direct assignment to gens_ran.
    """

    global GA_GENERATIONS_COMPLETED  # Declare intent to modify the module-level global counter
    with global_state_lock:  # Acquire lock to prevent concurrent writes from parallel runs
        GA_GENERATIONS_COMPLETED = int(gen)  # Update the global counter with the current generation index
    return gen  # Return gen so callers can assign gens_ran in one expression


def compute_current_best_fitness_values(hof):
    """
    Extract the best F1-score and feature count from the leading Hall of Fame individual.

    :param hof: Hall of Fame instance whose first entry provides multi-objective fitness values.
    :return: Tuple of (best_f1_score, best_num_features) where either value may be None when the HOF is empty.
    """

    current_best_fitness_f1 = (
        hof[0].fitness.values[0] if hof and hof[0].fitness.values else None
    )  # Read the first objective (F1-score) from the top HOF individual
    current_best_num_features = (
        -hof[0].fitness.values[1] if hof and hof[0].fitness.values and len(hof[0].fitness.values) > 1 else None
    )  # Negate the second objective (stored as negative) to recover the true feature count
    return current_best_fitness_f1, current_best_num_features  # Return both best fitness values as a tuple


def update_population_selection_and_hof(population, offspring, toolbox, hof):
    """
    Select the next generation from offspring, update the Hall of Fame, and enforce HOF elitism.

    :param population: Current population list modified in-place to become the next generation.
    :param offspring: Evaluated offspring candidates produced in the current generation.
    :param toolbox: DEAP toolbox with the NSGA-II 'select' function registered.
    :param hof: Hall of Fame instance updated with the best individual from the new population.
    :return: None
    """

    population[:] = toolbox.select(
        offspring, k=len(population)
    )  # Replace population with NSGA-II-selected next generation in-place
    hof.update(population)  # Update the Hall of Fame with potentially new best individual from the current generation
    enforce_hof_elitism(population, hof)  # Guarantee the best Hall-of-Fame individual is present in the new population


def evolve_population_one_generation(
    population,
    toolbox,
    hof,
    cxpb,
    mutpb,
    progress_state,
    folds,
    progress_bar,
    dataset_name,
    csv_path,
    pop_size,
    max_pop,
    gen,
    n_generations,
    run,
    runs,
    fitness_history,
    best_features_history,
    avg_f1_history,
    avg_features_history,
    pareto_size_history,
    hypervolume_history,
    diversity_history,
):
    """
    Apply crossover, mutation, evaluation, selection, HOF update, and history recording for one generation.

    :param population: Current population list modified in-place to become the next generation.
    :param toolbox: DEAP toolbox with registered crossover, mutation, evaluation, and selection operators.
    :param hof: Hall of Fame instance updated with the best individual from the evolved population.
    :param cxpb: Crossover probability applied during offspring generation.
    :param mutpb: Mutation probability applied during offspring generation.
    :param progress_state: Optional dict tracking iteration progress for external progress bar management.
    :param folds: Number of CV folds used in fitness evaluation, needed to estimate evaluation steps.
    :param progress_bar: Optional tqdm progress bar instance refreshed after offspring evaluation.
    :param dataset_name: Dataset name string displayed in the progress bar description.
    :param csv_path: CSV file path displayed in the progress bar description.
    :param pop_size: Current population size displayed in the progress bar description.
    :param max_pop: Maximum population size displayed in the progress bar description.
    :param gen: Current generation index used for progress bar display.
    :param n_generations: Total number of planned generations used for progress bar display.
    :param run: Current run index used for progress bar display.
    :param runs: Total number of runs used for progress bar display.
    :param fitness_history: List accumulating best F1-score per generation.
    :param best_features_history: List accumulating best feature count per generation.
    :param avg_f1_history: List accumulating average population F1-score per generation.
    :param avg_features_history: List accumulating average feature count per generation.
    :param pareto_size_history: List accumulating Pareto front size per generation.
    :param hypervolume_history: List accumulating hypervolume indicator per generation.
    :param diversity_history: List accumulating population diversity per generation.
    :return: Tuple of (current_best_fitness_f1, current_best_num_features) extracted from the updated HOF.
    """

    offspring, n_evaluated = create_and_evaluate_offspring(
        population, toolbox, cxpb, mutpb, run=run, runs=runs, gen=gen, n_generations=n_generations, pop_size=pop_size
    )  # Apply crossover, mutation, and evaluate offspring fitness with structured GA context

    apply_offspring_progress_update(
        progress_state,
        n_evaluated,
        folds,
        progress_bar,
        dataset_name,
        csv_path,
        pop_size,
        max_pop,
        gen,
        n_generations,
        run,
        runs,
    )  # Increment progress_state iteration counter and refresh progress bar after evaluation

    update_population_selection_and_hof(
        population, offspring, toolbox, hof
    )  # Select next generation, update HOF, and enforce elitism in one step

    current_best_fitness_f1, current_best_num_features = compute_current_best_fitness_values(
        hof
    )  # Extract F1-score and feature count from the leading HOF individual

    update_generation_histories(
        population,
        current_best_fitness_f1,
        current_best_num_features,
        fitness_history,
        best_features_history,
        avg_f1_history,
        avg_features_history,
        pareto_size_history,
        hypervolume_history,
        diversity_history,
    )  # Append all per-generation metrics to their respective history lists

    return (
        current_best_fitness_f1,
        current_best_num_features,
    )  # Return best F1-score and feature count from the updated HOF


def finalize_generation_and_notify(
    gen,
    n_generations,
    gens_ran,
    last_telegram_block,
    best_fitness,
    current_best_fitness_f1,
    current_best_num_features,
    telegram_enabled,
    show_progress,
    telegram_progress_pct,
    pop_size,
    output_dir,
    state_id,
    population,
    hof,
    fitness_history,
    best_features_history,
    avg_f1_history,
    avg_features_history,
    pareto_size_history,
    hypervolume_history,
    diversity_history,
):
    """
    Send Telegram milestone notification, update the completed generation counter, and persist GA state to disk.

    :param gen: Current generation index used for notification content and persistence decisions.
    :param n_generations: Total planned generation count used for milestone percentage calculations.
    :param gens_ran: Accumulated count of completed generations updated by this function.
    :param last_telegram_block: Last Telegram notification block index used to avoid duplicate messages.
    :param best_fitness: Best F1-score observed so far included in the Telegram notification text.
    :param current_best_fitness_f1: Best F1-score from the current generation included in the notification text.
    :param current_best_num_features: Best feature count from the current generation included in the notification text.
    :param telegram_enabled: Boolean flag controlling whether Telegram notifications are sent.
    :param show_progress: Boolean flag indicating whether a tqdm progress bar is active.
    :param telegram_progress_pct: Percentage interval used to determine Telegram notification milestones.
    :param pop_size: Population size included in the Telegram notification message text.
    :param output_dir: Directory path where generation checkpoint files are written.
    :param state_id: Unique state identifier used to name generation checkpoint files.
    :param population: Current population list passed to the persistence function.
    :param hof: Hall of Fame instance passed to the persistence function.
    :param fitness_history: Fitness history list passed to the persistence function.
    :param best_features_history: Best features history list passed to the persistence function.
    :param avg_f1_history: Average F1 history list passed to the persistence function.
    :param avg_features_history: Average features history list passed to the persistence function.
    :param pareto_size_history: Pareto size history list passed to the persistence function.
    :param hypervolume_history: Hypervolume history list passed to the persistence function.
    :param diversity_history: Diversity history list passed to the persistence function.
    :return: Tuple of (gens_ran, last_telegram_block) with updated generation counter and notification block.
    """

    should_send, candidate_telegram_block = evaluate_telegram_progress_milestone(
        gen, n_generations, telegram_enabled, show_progress, telegram_progress_pct, last_telegram_block
    )  # Determine whether a Telegram progress milestone notification should be sent

    accepted = accept_telegram_message(
        TELEGRAM_BOT,
        [
            f"Pop Size {pop_size}: Generation {gen}/{n_generations}, Best F1-Score: {best_fitness}, Features:"
            f" {int(current_best_num_features) if current_best_num_features is not None else 'N/A'}"
        ],
        should_send,
        event_id=(
            f"ga-milestone:{state_id}:{telegram_progress_pct}:{candidate_telegram_block}"
            if state_id and CONFIG.get("execution", {}).get("resume_progress", False)
            else None
        ),
        stream_id=f"ga-generation:{state_id}" if state_id else None,
    )  # Send periodic updates to Telegram with multi-objective fitness values at configured percent milestones
    if should_send and accepted is True:
        last_telegram_block = candidate_telegram_block  # Advance only after durable local acceptance.

    gens_ran = update_global_generation_count(
        gen
    )  # Record completed generation count in gens_ran and the global counter
    gens_ran = gen if gens_ran == 0 else gens_ran  # Preserve gens_ran when the loop did not execute any generation

    return gens_ran, last_telegram_block  # Return updated generation counter and last Telegram notification block


def run_genetic_algorithm_loop(
    toolbox,
    population,
    hof,
    X_train,
    y_train,
    n_generations=100,
    show_progress=False,
    progress_bar=None,
    dataset_name=None,
    csv_path=None,
    pop_size=None,
    max_pop=None,
    cxpb=0.5,
    mutpb=0.2,
    run=None,
    runs=None,
    progress_state=None,
):
    """
    Run Genetic Algorithm generations with a tqdm progress bar.

    :param toolbox: DEAP toolbox with registered functions.
    :param population: Initial population.
    :param hof: Hall of Fame to store the best individual.
    :param X_train: Training feature set.
    :param y_train: Training target variable.
    :param n_generations: Number of generations to run.
    :param show_progress: Whether to show the tqdm progress bar.
    :param progress_bar: Optional tqdm progress bar instance to update.
    :param dataset_name: Optional dataset name for progress bar display.
    :param csv_path: Optional CSV path for progress bar display.
    :param pop_size: Optional population size for progress bar display.
    :param max_pop: Optional max population size for progress bar display.
    :param cxpb: Crossover probability.
    :param mutpb: Mutation probability.
    :param run: Optional run index for progress bar display.
    :param runs: Optional total runs for progress bar display.
    :param progress_state: Optional dict to track progress state across calls.
    :return: best individual
    """

    try:
        run_label = f"{run}" if run is not None else "?"  # Format run index for global GA context log label
        runs_label = f"{runs}" if runs is not None else "?"  # Format total runs for global GA context log label
        pop_label = (
            f"{pop_size}" if pop_size is not None else "?"
        )  # Format population size for global GA context log label
        feature_count_label = (
            f"{X_train.shape[1]}" if X_train is not None and hasattr(X_train, "shape") else "?"
        )  # Extract feature count from training data shape when available
        verbose_output(
            f"{BackgroundColors.GREEN}Running Genetic Algorithm for {n_generations} generations.{Style.RESET_ALL}"
        )  # Output the verbose run start message
        verbose_output(
            f"[GA][RUN {run_label}/{runs_label}] GA context | dataset={dataset_name or 'N/A'},"
            f" features={feature_count_label}, pop_size={pop_label}, generations={n_generations}, runs={runs_label},"
            f" masks_per_gen~={pop_label}"
        )  # Emit structured global GA context header once per run with all available configuration parameters

        (
            folds,
            early_stop_gens,
            output_dir,
            state_id,
            start_gen,
            fitness_history,
            best_features_history,
            avg_f1_history,
            avg_features_history,
            pareto_size_history,
            hypervolume_history,
            diversity_history,
        ) = setup_ga_loop_state(
            toolbox, population, X_train, y_train, csv_path, pop_size, n_generations, cxpb, mutpb, run, hof=hof
        )  # Register fitness function, read config, resolve output dir, load checkpoint, init history lists

        gen_range, telegram_enabled, telegram_progress_pct, last_telegram_block = build_generation_iteration_params(
            start_gen, n_generations, show_progress
        )  # Build generation range (tqdm or plain) and read Telegram notification settings

        global GA_GENERATIONS_COMPLETED  # To track completed generations
        best_fitness = None  # Track the best fitness value
        gens_without_improvement = 0  # Counter for generations with no improvement
        gens_ran = start_gen - 1
        if CONFIG["execution"]["resume_progress"] and state_id and start_gen == 1:
            save_generation_state(output_dir, state_id, 0, population, None, {})
        for previous_f1 in fitness_history:
            if best_fitness is None or previous_f1 > best_fitness:
                best_fitness, gens_without_improvement = previous_f1, 0
            else:
                gens_without_improvement += 1
        if gens_without_improvement > 0 and gens_without_improvement >= early_stop_gens:
            gen_range = ()  # Previously completed early-stop generation.

        for gen in gen_range:  # Loop for the specified number of generations
            toolbox.dashboard_batch = None  # Distinguish no recorded evaluation batch from a recovered batch.
            (
                update_progress_bar(
                    progress_bar,
                    dataset_name or "",
                    csv_path or "",
                    pop_size=pop_size,
                    max_pop=max_pop,
                    gen=gen,
                    n_generations=n_generations,
                    run=run,
                    runs=runs,
                    progress_state=progress_state,
                )
                if progress_bar
                else None
            )  # Update progress bar if provided

            current_best_fitness_f1, current_best_num_features = evolve_population_one_generation(
                population,
                toolbox,
                hof,
                cxpb,
                mutpb,
                progress_state,
                folds,
                progress_bar,
                dataset_name,
                csv_path,
                pop_size,
                max_pop,
                gen,
                n_generations,
                run,
                runs,
                fitness_history,
                best_features_history,
                avg_f1_history,
                avg_features_history,
                pareto_size_history,
                hypervolume_history,
                diversity_history,
            )  # Apply crossover, mutation, evaluation, selection, HOF update, and history recording for one generation

            best_fitness, gens_without_improvement, should_stop = evaluate_early_stop(
                current_best_fitness_f1, best_fitness, gens_without_improvement, early_stop_gens, gen
            )  # Evaluate early-stop condition and update best fitness tracking

            persist_generation_state_if_needed(
                output_dir,
                state_id,
                gen,
                n_generations,
                population,
                hof,
                fitness_history,
                best_features_history,
                avg_f1_history,
                avg_features_history,
                pareto_size_history,
                hypervolume_history,
                diversity_history,
            )
            publish_generation(output_dir, state_id, gen, n_generations, run, population, toolbox.dashboard_batch)
            if should_stop:  # If early stopping was triggered
                gens_ran = gen  # Record how many generations were executed before early stopping
                with global_state_lock:  # Thread-safe update
                    GA_GENERATIONS_COMPLETED = int(gen)  # Update global variable
                break  # Stop the loop early

            gens_ran, last_telegram_block = finalize_generation_and_notify(
                gen,
                n_generations,
                gens_ran,
                last_telegram_block,
                best_fitness,
                current_best_fitness_f1,
                current_best_num_features,
                telegram_enabled,
                show_progress,
                telegram_progress_pct,
                pop_size,
                output_dir,
                state_id,
                population,
                hof,
                fitness_history,
                best_features_history,
                avg_f1_history,
                avg_features_history,
                pareto_size_history,
                hypervolume_history,
                diversity_history,
            )  # Send Telegram notification, update completed generation counter, and persist GA state to disk

        history_data = build_ga_history_data_dict(
            fitness_history,
            best_features_history,
            avg_f1_history,
            avg_features_history,
            pareto_size_history,
            hypervolume_history,
            diversity_history,
        )  # Build consolidated history dictionary for plotting

        return hof[0], gens_ran, history_data  # Return the best individual, gens ran and comprehensive history data
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def adjust_progress_for_early_stop(progress_state, n_generations, pop_size, gens_ran, folds):
    """
    Adjust "progress_state" when a GA run finishes early.

    This subtracts planned-but-not-executed classifier instantiations from
    "progress_state["total_it"]" and increments "current_it" for the final
    re-evaluation (which is always performed once per run).

    :param progress_state: dict with keys "current_it" and "total_it".
    :param n_generations: configured total generations for the run.
    :param pop_size: population size used for the run.
    :param gens_ran: number of generations actually executed.
    :param folds: number of CV folds (classifier instantiations per evaluation).
    :return: None (mutates "progress_state" in-place)
    """

    try:
        if not (progress_state and isinstance(progress_state, dict)):  # Validate progress_state
            return  # Nothing to do if invalid

        try:  # Each generation evaluates pop_size individuals
            planned_evals = int(n_generations) * int(pop_size)  # Planned evaluations: generations * pop_size
            actual_evals = int(gens_ran) * int(pop_size)  # Actual evaluations: generations run * pop_size
            saved_evals = max(
                0, planned_evals - actual_evals
            )  # Number of individual evaluations saved by early stopping
            progress_state["total_it"] = max(
                0, int(progress_state.get("total_it", 0)) - saved_evals * folds
            )  # Reduce total iterations by saved evaluations * folds
        except Exception:  # Silently ignore failures during adjustment
            pass  # Do nothing on error

        try:  # Update current_it by the single re-evaluation performed after GA (folds classifiers)
            progress_state["current_it"] = (
                int(progress_state.get("current_it", 0)) + folds
            )  # Increment current_it for final re-eval
        except Exception:  # Silently ignore failures when updating current_it
            pass  # Do nothing on error
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def safe_filename(name):
    """
    Sanitize a string to be safe for use as a filename.

    :param name: The string to be sanitized.
    :return: A sanitized string safe for use as a filename.
    """

    try:
        if not name:  # Handle empty/None input
            return "unnamed"  # Return a default name for empty input

        sanitized = re.sub(r'[\\/*?:"<>|]', "_", str(name))  # Replace invalid filename characters with underscores

        max_len = 200  # Conservative limit leaving room for extensions
        if len(sanitized) > max_len:  # Truncate if too long to avoid filesystem issues
            sanitized = sanitized[:max_len]  # Truncate to max_len characters

        sanitized = sanitized.strip(
            ". "
        )  # Remove leading/trailing dots and spaces which can cause issues on some filesystems

        return sanitized if sanitized else "unnamed"  # Ensure we don't return an empty string
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def extract_pareto_front(population):
    """
    Extract the Pareto front (non-dominated individuals) from a population.

    :param population: List of DEAP individuals with multi-objective fitness values
    :param: List of non-dominated individuals forming the Pareto front
    """

    try:
        if not population:  # If population is empty
            return []  # Return empty list

        pareto_front = []  # Initialize Pareto front as empty list
        try:  # Attempt to extract Pareto front
            for candidate in population:  # Iterate over each individual in population
                if not candidate.fitness.valid:  # Skip individuals without valid fitness
                    continue  # Move to next individual
                is_dominated = False  # Flag to verify if candidate is dominated
                for other in population:  # Compare candidate with all other individuals
                    if not other.fitness.valid or candidate is other:  # Skip invalid or same individual
                        continue  # Move to next individual
                    if tools.emo.isDominated(
                        candidate.fitness.values, other.fitness.values
                    ):  # Verify if candidate is dominated by other
                        is_dominated = True  # Set dominated flag
                        break  # Stop checking
                if not is_dominated:  # If candidate is not dominated
                    pareto_front.append(candidate)  # Add to Pareto front
        except Exception:  # If any error occurs
            return []  # Return empty list

        return pareto_front  # Return the Pareto front
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def calculate_hypervolume(pareto_front, reference_point=(0.0, -100.0)):
    """
    Calculate hypervolume metric for a Pareto front (simplified 2D implementation).

    :param pareto_front: List of individuals in Pareto front with 2-objective fitness
    :param reference_point: Reference point (f1_min, -num_features_max) for hypervolume calculation
    :return: Hypervolume value as float, or 0.0 if calculation fails
    """

    try:
        if not pareto_front:  # If Pareto front is empty
            return 0.0  # Return zero hypervolume

        try:  # Attempt hypervolume calculation
            points = []  # List to store valid fitness points
            for ind in pareto_front:  # Iterate over Pareto front individuals
                if ind.fitness.valid and len(ind.fitness.values) >= 2:  # Verify valid 2-objective fitness
                    points.append((ind.fitness.values[0], ind.fitness.values[1]))  # Extract (f1, -features) tuple

            if len(points) < 1:  # If no valid points
                return 0.0  # Return zero hypervolume

            points = sorted(
                points, key=lambda p: p[0], reverse=True
            )  # Sort points by F1 score descending for sweep algorithm
            hypervolume = 0.0  # Initialize hypervolume accumulator
            prev_f1 = reference_point[0]  # Initialize previous F1 from reference point

            for f1, neg_features in points:  # Sweep through sorted points
                width = f1 - prev_f1  # Width of hypervolume slice
                height = neg_features - reference_point[1]  # Height of hypervolume slice
                if width > 0 and height > 0:  # Only add positive contributions
                    hypervolume += width * height  # Add slice area to total hypervolume
                prev_f1 = f1  # Update previous F1 for next slice

            return hypervolume  # Return calculated hypervolume
        except Exception:  # If any error occurs
            return 0.0  # Return zero hypervolume
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def calculate_population_diversity(population):
    """
    Calculate population diversity using average pairwise Hamming distance.

    :param population: List of DEAP individuals (binary feature masks)
    :return: Average Hamming distance as float, or 0.0 if calculation fails
    """

    try:
        if not population or len(population) < 2:  # If population too small
            return 0.0  # Return zero diversity

        try:  # Attempt diversity calculation
            total_distance = 0.0  # Initialize total distance accumulator
            comparisons = 0  # Initialize comparison counter

            for i in range(len(population)):  # Iterate over first individual
                for j in range(i + 1, len(population)):  # Iterate over second individual (avoid duplicates)
                    ind1, ind2 = population[i], population[j]  # Get pair of individuals
                    if len(ind1) != len(ind2):  # Skip if different lengths
                        continue  # Move to next pair
                    hamming_dist = sum(g1 != g2 for g1, g2 in zip(ind1, ind2))  # Calculate Hamming distance
                    total_distance += hamming_dist  # Add to total
                    comparisons += 1  # Increment comparison counter

            if comparisons > 0:  # If valid comparisons made
                return total_distance / comparisons  # Return average Hamming distance
            else:  # If no valid comparisons
                return 0.0  # Return zero diversity
        except Exception:  # If any error occurs
            return 0.0  # Return zero diversity
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def ensure_figure_min_4k_and_save(fig=None, path=None, dpi=None, **kwargs):
    """
    Ensure the provided Matplotlib figure meets 4k minimum pixels and save it.

    :param fig: Matplotlib Figure object or None to use current figure.
    :param path: Path to save the figure image.
    :param dpi: DPI to pass to savefig (preserve existing DPI if None).
    :return: None
    """

    fig = fig or plt.gcf()  # Use current figure when none provided

    effective_dpi = dpi if dpi is not None else fig.get_dpi()  # Determine DPI to compute pixel dimensions

    width_inch, height_inch = fig.get_size_inches()  # Get current figure size in inches

    if (
        width_inch * effective_dpi < 3840 or height_inch * effective_dpi < 2160
    ):  # Verify if either dimension is below 4k
        new_w = max(width_inch, 3840.0 / effective_dpi)  # Compute required width in inches to reach 4k at effective DPI
        new_h = max(
            height_inch, 2160.0 / effective_dpi
        )  # Compute required height in inches to reach 4k at effective DPI
        fig.set_size_inches(new_w, new_h)  # Resize figure in inches while preserving DPI

    save_kwargs = dict(kwargs)  # Prepare keyword args for saving

    if dpi is not None:  # Verify whether caller explicitly provided DPI
        save_kwargs["dpi"] = dpi  # Preserve caller DPI in save call

    resolved_fig = fig  # Ensure we close the exact figure used (don't rely on plt.gcf())
    if path is None:  # Verify that a valid path argument was provided
        raise ValueError(
            "path must be provided to save the figure"
        )  # Raise explicit error when path is missing to avoid passing None to savefig
    try:  # Attempt to save the figure with the provided path and kwargs
        resolved_fig.savefig(path, **save_kwargs)  # Save the figure to disk using provided kwargs
    finally:  # Ensure we close the figure to free memory resources
        plt.close(resolved_fig)  # Close the specific figure we saved to avoid affecting other figures in memory


def plot_ga_convergence(
    csv_path, pop_size, run, fitness_history, dataset_name=None, n_generations=None, cxpb=0.5, mutpb=0.2
):
    """
    Plot and save the GA convergence curve (best fitness per generation) for a
    specific run and population size.

    :param csv_path: Path to the dataset CSV (used to determine output directory)
    :param pop_size: Population size used in this run
    :param run: Run index (1-based)
    :param fitness_history: List of best fitness values per generation
    :param dataset_name: Optional dataset name for title/filename
    :return: Path to saved image
    """

    try:
        ga_export_cfg = CONFIG.get("genetic_algorithm", {}).get("export", {})
        ga_results_dir_raw = ga_export_cfg.get("results_dir") or os.path.join("Feature_Analysis", "Genetic_Algorithm")
        if os.path.isabs(ga_results_dir_raw):
            output_dir = os.path.abspath(os.path.expanduser(ga_results_dir_raw))
        else:
            output_dir = os.path.abspath(
                os.path.expanduser(os.path.join(os.path.dirname(csv_path) or ".", ga_results_dir_raw))
            )
        os.makedirs(output_dir, exist_ok=True)  # Ensure base output directory exists
        convergence_dir = os.path.join(
            output_dir, "Convergence"
        )  # Subdirectory dedicated to convergence plot PNG files
        os.makedirs(convergence_dir, exist_ok=True)  # Ensure convergence subdirectory exists before writing any file

        base_dataset_name = (
            safe_filename(os.path.splitext(os.path.basename(csv_path))[0])
            if not dataset_name
            else safe_filename(dataset_name)
        )  # Base name of the dataset
        gens_part = (
            f"gens{int(n_generations)}" if n_generations is not None else "gensNA"
        )  # Format generations part for filename
        cx_part = f"cx{int(cxpb*100)}"  # Format crossover probability as percentage for filename
        mut_part = f"mut{int(mutpb*100)}"  # Format mutation probability as percentage for filename
        fig_path = os.path.join(
            convergence_dir,
            f"{base_dataset_name}_run{run}_pop{pop_size}_{gens_part}_{cx_part}_{mut_part}_convergence.png",
        )  # Path to save the convergence figure inside the Convergence subdirectory

        try:  # Try to plot and save the figure
            plt.figure(figsize=(8, 4))  # Create a matplotlib figure with 8x4 dimensions
            gens = list(range(1, len(fitness_history) + 1))  # Generate list of generation numbers starting from 1
            plt.plot(
                gens, fitness_history, marker="o", linestyle="-", color="#1f77b4"
            )  # Plot fitness history with blue line and circle markers
            plt.xlabel("Generation")  # Set X-axis label
            plt.ylabel("Best F1-Score")  # Set Y-axis label
            plt.title(
                f"GA Convergence - {base_dataset_name} (run={run}, pop={pop_size}, cx={cxpb}, mut={mutpb})"
            )  # Set plot title with run parameters
            plt.grid(True, linestyle="--", alpha=0.5)  # Add dashed grid with 50% transparency
            plt.tight_layout()  # Adjust subplot parameters for tight layout
            ensure_figure_min_4k_and_save(
                fig=plt.gcf(), path=fig_path, dpi=300
            )  # Save figure to file with 150 DPI resolution
            plt.close()  # Close plot to free memory resources
            verbose_output(
                f"{BackgroundColors.GREEN}Saved GA convergence plot to"
                f" {BackgroundColors.CYAN}{fig_path}{Style.RESET_ALL}"
            )  # Notify user
            return fig_path  # Return the path to the saved figure
        except Exception as e:  # noqa: F841 - preserve the exception binding
            try:  # Try to close the plot if open
                plt.close()  # Close the plot to free memory
            except Exception:  # Ignore errors during plot closing
                pass  # Do nothing
            raise  # Reraise the original exception
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def save_single_convergence_plot(
    generations, history, ylabel, title_text, filename, plot_output_dir, marker, color, markersize
):
    """
    Generate and save a single-axis convergence plot for one GA metric history.

    :param generations: List of generation numbers for the X-axis.
    :param history: List of metric values aligned with "generations".
    :param ylabel: Y-axis label text.
    :param title_text: Full title string for the plot.
    :param filename: Filename (basename only) for the output PNG.
    :param plot_output_dir: Directory where the PNG will be saved.
    :param marker: Matplotlib marker style string (e.g. "o", "s").
    :param color: Matplotlib color string (e.g. "#1f77b4").
    :param markersize: Marker size as an integer.
    :return: Absolute path to the saved PNG file.
    """

    try:
        plt.figure(figsize=(10, 6))  # Create figure with 10x6 dimensions
        plt.plot(
            generations, history, marker=marker, linestyle="-", color=color, linewidth=2, markersize=markersize
        )  # Plot metric history with specified style
        plt.xlabel("Generation", fontsize=12)  # Set X-axis label
        plt.ylabel(ylabel, fontsize=12)  # Set Y-axis label
        plt.title(title_text, fontsize=14)  # Set plot title
        plt.grid(True, linestyle="--", alpha=0.5)  # Add grid with 50% transparency
        plt.tight_layout()  # Adjust layout to prevent clipping
        plot_path = os.path.join(plot_output_dir, filename)  # Construct full output path
        ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure at 300 DPI
        plt.close()  # Close plot to free memory
        return plot_path  # Return saved plot path
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def generate_multi_objective_convergence_plot(
    generations, best_f1_history, best_features_history, base_dataset_name, run, pop_size, plot_output_dir
):
    """
    Generate a dual-axis convergence plot combining best F1-score and feature-count evolution.

    Uses a twin-Y axis layout: the primary axis shows best F1-score per generation
    (blue circles), and the secondary axis shows the number of selected features per
    generation (orange squares). The figure is saved at minimum 4K resolution to
    "08_multi_objective_convergence.png" inside "plot_output_dir".

    :param generations: List of generation indices (x-axis values).
    :param best_f1_history: List of best F1 values, one per generation.
    :param best_features_history: List of best feature counts, one per generation.
    :param base_dataset_name: Sanitised dataset name used in the plot title.
    :param run: Run index (1-based) used in the plot title.
    :param pop_size: Population size used in the plot title.
    :param plot_output_dir: Directory where the PNG file will be written.
    :return: Path to the saved plot file, or None if an error occurred.
    """

    try:
        try:  # Try to create dual-axis multi-objective plot
            fig, ax1 = plt.subplots(figsize=(10, 6))  # Create figure with primary axis
            ax2 = ax1.twinx()  # Create secondary Y-axis
            line1 = ax1.plot(
                generations[: len(best_f1_history)],
                best_f1_history,
                marker="o",
                linestyle="-",
                color="#1f77b4",
                linewidth=2,
                markersize=4,
                label="Best F1-Score",
            )  # Plot F1 on primary axis
            line2 = ax2.plot(
                generations[: len(best_features_history)],
                best_features_history,
                marker="s",
                linestyle="--",
                color="#ff7f0e",
                linewidth=2,
                markersize=4,
                label="Feature Count",
            )  # Plot features on secondary axis
            ax1.set_xlabel("Generation", fontsize=12)  # Set X-axis label
            ax1.set_ylabel("Best F1-Score", fontsize=12, color="#1f77b4")  # Set primary Y-axis label
            ax2.set_ylabel("Number of Selected Features", fontsize=12, color="#ff7f0e")  # Set secondary Y-axis label
            ax1.tick_params(axis="y", labelcolor="#1f77b4")  # Color primary Y-axis ticks
            ax2.tick_params(axis="y", labelcolor="#ff7f0e")  # Color secondary Y-axis ticks
            lines = line1 + line2  # Combine lines for legend
            labels = [str(l.get_label()) for l in lines]  # noqa: E741 - label objects
            ax1.legend(lines, labels, loc="best")  # Add combined legend
            plt.title(
                f"Multi-Objective Convergence\n{base_dataset_name} (run={run}, pop={pop_size})", fontsize=14
            )  # Set plot title
            ax1.grid(True, linestyle="--", alpha=0.5)  # Add grid
            plt.tight_layout()  # Adjust layout
            plot_path = os.path.join(plot_output_dir, "08_multi_objective_convergence.png")  # Define plot path
            ensure_figure_min_4k_and_save(
                fig=plt.gcf(), path=plot_path, dpi=300
            )  # Save figure at minimum 4K resolution
            plt.close()  # Close plot to free memory
            return plot_path  # Return saved plot path on success
        except Exception:  # If plotting fails
            plt.close()  # Close plot to free memory
            return None  # Return None to indicate plotting failure
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def generate_metric_convergence_plot_safe(
    generations,
    history_list,
    ylabel,
    title,
    filename,
    plot_output_dir,
    marker,
    color,
    markersize,
    saved_plots,
):
    """
    Generate a single convergence plot and append its path to saved_plots if successful.

    Guards the save_single_convergence_plot call with a try/except so that a single plot
    failure never aborts the remaining convergence plots.  When the history list is empty
    or None the function returns immediately without attempting any I/O.

    :param generations: Full list of generation indices for the x-axis.
    :param history_list: Per-generation metric values; plotted up to len(history_list) points.
    :param ylabel: Y-axis label string for the convergence plot.
    :param title: Full plot title string (may span multiple lines with newlines).
    :param filename: Output PNG filename placed inside plot_output_dir.
    :param plot_output_dir: Directory where the PNG file will be written.
    :param marker: Matplotlib marker style string (e.g. "o", "s", "^").
    :param color: Matplotlib colour string or hex code for the plot line.
    :param markersize: Size of the plot markers in points.
    :param saved_plots: Mutable list; the saved file path is appended to it on success.
    :return: None
    """

    if not history_list:  # Skip if history list is empty or None
        return  # Nothing to plot; return immediately

    try:  # Try to create convergence plot
        saved_plots.append(
            save_single_convergence_plot(
                generations[: len(history_list)],
                history_list,
                ylabel,
                title,
                filename,
                plot_output_dir,
                marker,
                color,
                markersize,
            )
        )  # Generate, save, and record the convergence plot path
    except Exception:  # If plotting fails
        plt.close()  # Close plot to free memory


def generate_individual_convergence_plots(history_data, generations, base_dataset_name, run, pop_size, plot_output_dir):
    """
    Generate all individual convergence plots from per-generation history data.

    Produces up to 7 single-metric convergence plots and one dual-axis multi-objective plot.

    :param history_data: Dict containing all tracking histories.
    :param generations: List of generation numbers (1..n_gens).
    :param base_dataset_name: Sanitized dataset name for plot titles and filenames.
    :param run: Run index (1-based).
    :param pop_size: Population size used in this run.
    :param plot_output_dir: Directory to save plot files into.
    :return: List of paths to all saved plots.
    """

    try:
        saved_plots = []  # type: list[str]  # List to track all saved plot paths

        best_f1_history = history_data.get("best_f1", [])  # Best F1 score per generation
        best_features_history = history_data.get("best_features", [])  # Best feature count per generation
        avg_f1_history = history_data.get("avg_f1", [])  # Average F1 score per generation
        avg_features_history = history_data.get("avg_features", [])  # Average feature count per generation
        pareto_size_history = history_data.get("pareto_size", [])  # Pareto front size per generation
        hypervolume_history = history_data.get("hypervolume", [])  # Hypervolume per generation
        diversity_history = history_data.get("diversity", [])  # Diversity per generation

        generate_metric_convergence_plot_safe(
            generations,
            best_f1_history,
            "Best F1-Score",
            f"Best F1-Score Convergence\n{base_dataset_name} (run={run}, pop={pop_size})",
            "01_best_f1_convergence.png",
            plot_output_dir,
            "o",
            "#1f77b4",
            4,
            saved_plots,
        )  # Generate best F1-score convergence plot if history available

        generate_metric_convergence_plot_safe(
            generations,
            best_features_history,
            "Number of Selected Features",
            f"Feature Count Evolution\n{base_dataset_name} (run={run}, pop={pop_size})",
            "02_feature_count_evolution.png",
            plot_output_dir,
            "s",
            "#ff7f0e",
            4,
            saved_plots,
        )  # Generate feature count evolution plot if history available

        generate_metric_convergence_plot_safe(
            generations,
            pareto_size_history,
            "Pareto Front Size",
            f"Pareto Front Size Evolution\n{base_dataset_name} (run={run}, pop={pop_size})",
            "03_pareto_front_size.png",
            plot_output_dir,
            "^",
            "#2ca02c",
            4,
            saved_plots,
        )  # Generate Pareto front size evolution plot if history available

        generate_metric_convergence_plot_safe(
            generations,
            avg_f1_history,
            "Population Average F1-Score",
            f"Population Average F1-Score\n{base_dataset_name} (run={run}, pop={pop_size})",
            "04_avg_f1_evolution.png",
            plot_output_dir,
            "d",
            "#d62728",
            4,
            saved_plots,
        )  # Generate population average F1-score plot if history available

        generate_metric_convergence_plot_safe(
            generations,
            avg_features_history,
            "Population Average Feature Count",
            f"Population Average Feature Count\n{base_dataset_name} (run={run}, pop={pop_size})",
            "05_avg_feature_count_evolution.png",
            plot_output_dir,
            "v",
            "#9467bd",
            4,
            saved_plots,
        )  # Generate population average feature count plot if history available

        generate_metric_convergence_plot_safe(
            generations,
            hypervolume_history,
            "Hypervolume",
            f"Hypervolume Evolution (Pareto Quality)\n{base_dataset_name} (run={run}, pop={pop_size})",
            "06_hypervolume_evolution.png",
            plot_output_dir,
            "*",
            "#8c564b",
            6,
            saved_plots,
        )  # Generate hypervolume evolution plot if history available

        generate_metric_convergence_plot_safe(
            generations,
            diversity_history,
            "Population Diversity (Avg Hamming Distance)",
            f"Population Diversity Evolution\n{base_dataset_name} (run={run}, pop={pop_size})",
            "07_diversity_evolution.png",
            plot_output_dir,
            "p",
            "#e377c2",
            4,
            saved_plots,
        )  # Generate population diversity evolution plot if history available

        if best_f1_history and best_features_history:  # If both histories exist
            plot_path = generate_multi_objective_convergence_plot(
                generations, best_f1_history, best_features_history, base_dataset_name, run, pop_size, plot_output_dir
            )  # Generate dual-axis multi-objective convergence plot
            if plot_path:  # If plot was saved successfully
                saved_plots.append(plot_path)  # Add saved plot path to list

        return saved_plots  # Return list of all saved convergence plot paths
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def generate_convergence_plots(
    history_data,
    csv_path,
    pop_size,
    run,
    dataset_name=None,
    n_generations=None,
    cxpb=0.5,
    mutpb=0.2,
):
    """
    Generate comprehensive convergence and progress visualization plots for a single GA run.

    :param history_data: Dict containing all seven tracking histories:
        best_f1, best_features, avg_f1, avg_features, pareto_size, hypervolume,
        and diversity.
    :param csv_path: Path to the dataset CSV (used to determine output directory)
    :param pop_size: Population size used in this run
    :param run: Run index (1-based)
    :param dataset_name: Optional dataset name for title/filename
    :param n_generations: Number of generations configured
    :param cxpb: Crossover probability
    :param mutpb: Mutation probability
    :return: List of paths to all saved plots
    """

    try:
        output_dir = resolve_ga_output_dir(csv_path)  # Resolve canonical GA output directory from configuration
        os.makedirs(output_dir, exist_ok=True)  # Ensure base directory exists

        base_dataset_name = (
            safe_filename(os.path.splitext(os.path.basename(csv_path))[0])
            if not dataset_name
            else safe_filename(dataset_name)
        )  # Sanitized base name of the dataset

        gens_part = (
            f"gens{int(n_generations)}" if n_generations is not None else "gensNA"
        )  # Format generations for filename
        cx_part = f"cx{int(cxpb*100)}"  # Format crossover probability as percentage
        mut_part = f"mut{int(mutpb*100)}"  # Format mutation probability as percentage
        run_id = f"{base_dataset_name}_run{run}_pop{pop_size}_{gens_part}_{cx_part}_{mut_part}"  # Unique run identifier

        plot_output_dir = os.path.join(output_dir, "ga_progress_plots", run_id)  # Subdirectory for this run's plots
        os.makedirs(plot_output_dir, exist_ok=True)  # Ensure plot output directory exists

        saved_plots = []  # type: list[str]  # List to track all saved plot paths

        try:  # Attempt to generate all convergence plots
            n_gens = max(
                len(history_data.get("best_f1", [])),
                len(history_data.get("best_features", [])),
                len(history_data.get("avg_f1", [])),
                len(history_data.get("avg_features", [])),
                len(history_data.get("pareto_size", [])),
                len(history_data.get("hypervolume", [])),
                len(history_data.get("diversity", [])),
            )  # Determine actual number of generations from available data

            if n_gens == 0:  # If no history data available
                verbose_output(
                    f"{BackgroundColors.YELLOW}No history data available for convergence plots{Style.RESET_ALL}"
                )  # Log warning
                return []  # Return empty list

            generations = list(range(1, n_gens + 1))  # Generate list of generation numbers starting from 1

            try:
                from utils.dashboard_metadata import publish_metadata

                history_payload = {
                    key: [float(value) for value in history_data.get(key, [])]
                    for key in (
                        "best_f1",
                        "best_features",
                        "avg_f1",
                        "avg_features",
                        "pareto_size",
                        "hypervolume",
                        "diversity",
                    )
                }
                if not publish_metadata(
                    os.path.join(plot_output_dir, "generation_history.json"),
                    {
                        "schema_version": 1,
                        "run": run,
                        "population_size": pop_size,
                        "dataset": base_dataset_name,
                        "history_data": history_payload,
                    },
                ):
                    print("[DASHBOARD] GA generation metadata could not be written.")
            except (TypeError, ValueError, OverflowError, OSError):
                print("[DASHBOARD] GA generation metadata could not be serialized.")

            saved_plots = generate_individual_convergence_plots(
                history_data, generations, base_dataset_name, run, pop_size, plot_output_dir
            )  # Generate all individual convergence plots and collect saved paths

            if saved_plots:  # If any plots were saved
                verbose_output(
                    f"{BackgroundColors.GREEN}Generated {len(saved_plots)} convergence plots in"
                    f" {BackgroundColors.CYAN}{plot_output_dir}{Style.RESET_ALL}"
                )  # Notify user

            return saved_plots  # Return list of saved plot paths

        except Exception as e:  # If any error occurs during plotting
            try:  # Try to close any open plots
                plt.close("all")  # Close all plots
            except Exception:  # Ignore errors during cleanup
                pass  # Do nothing
            verbose_output(
                f"{BackgroundColors.YELLOW}Failed to generate convergence plots: {e}{Style.RESET_ALL}"
            )  # Log warning
            return []  # Return empty list
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def save_run_result(output_dir, state_id, result):
    _, path = state_file_paths(output_dir, state_id)
    payload = dict(
        result, best_ind=list(result["best_ind"]), random_state=random.getstate(), numpy_state=np.random.get_state()
    )
    atomic_pickle(path, payload, CONFIG["genetic_algorithm"]["caching"]["pickle_protocol"])


def cleanup_state_for_id(output_dir, state_id):
    # Keep the completed run; remove only its intermediate generation file.
    gen_path, _ = state_file_paths(output_dir, state_id)
    Path(gen_path).unlink(missing_ok=True)


def dispatch_convergence_plots(history_data, csv_path, pop_size, run, dataset_name, n_generations, cxpb, mutpb):
    """
    Dispatch comprehensive and simple convergence plot generation for a single GA run.

    Calls "generate_convergence_plots" for all tracked metrics and
    "plot_ga_convergence" for the simple best-F1 curve. Both calls
    are wrapped in a try/except so plotting failures never abort the run.

    :param history_data: History dictionary with keys "best_f1", "best_features", etc.
    :param csv_path: Dataset CSV path used to resolve the output directory.
    :param pop_size: Population size for the current run.
    :param run: Run index (1-based).
    :param dataset_name: Name of the dataset for titles and filenames.
    :param n_generations: Configured number of generations.
    :param cxpb: Crossover probability.
    :param mutpb: Mutation probability.
    :return: None
    """

    try:
        try:  # Try to generate comprehensive convergence plots (if function is available)
            if 'generate_convergence_plots' in globals():  # Verify plotting function is available in module scope
                generate_convergence_plots(
                    history_data,
                    csv_path,
                    pop_size,
                    run,
                    dataset_name,
                    n_generations=n_generations,
                    cxpb=cxpb,
                    mutpb=mutpb,
                )  # Generate all convergence and progress plots for this run
            best_f1_history = (
                history_data.get("best_f1", []) if isinstance(history_data, dict) else []
            )  # Extract best F1 per generation for simple convergence curve
            if best_f1_history:  # Verify fitness history is non-empty before plotting
                plot_ga_convergence(
                    csv_path,
                    pop_size,
                    run,
                    best_f1_history,
                    dataset_name=dataset_name,
                    n_generations=n_generations,
                    cxpb=cxpb,
                    mutpb=mutpb,
                )  # Generate and save the simple best-F1 convergence plot for this run
        except Exception as e:  # On any plotting error
            verbose_output(
                f"{BackgroundColors.YELLOW}Failed to generate convergence plots: {e}{Style.RESET_ALL}"
            )  # Log warning without aborting the run
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_ga_run_result_dict(best_ind, metrics_with_iteration_time, best_features, history_data, gens_ran):
    """
    Build the result dictionary for a completed single GA iteration.

    :param best_ind: Best individual returned by the GA loop.
    :param metrics_with_iteration_time: Metrics tuple extended with total iteration time as the last element.
    :param best_features: List of selected feature names corresponding to active bits in "best_ind".
    :param history_data: Per-generation history dictionary produced by "run_genetic_algorithm_loop".
    :param gens_ran: Number of generations actually executed (may be less than n_generations on early stop).
    :return: Dictionary with keys "best_ind", "metrics", "best_features", "history_data", "gens_ran".
    """

    try:
        return {  # Build result dict with extended tracking data
            "best_ind": best_ind,  # Best individual from the GA run
            "metrics": metrics_with_iteration_time,  # Metrics tuple including total iteration time
            "best_features": best_features,  # List of selected feature names
            "history_data": history_data,  # Comprehensive history data for multi-run aggregation
            "gens_ran": gens_ran,  # Generations actually executed (for early stopping tracking)
        }
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def execute_ga_setup_and_loop(
    feature_count,
    pop_size,
    shared_pool,
    X_train,
    y_train,
    n_generations,
    cxpb,
    mutpb,
    progress_bar,
    dataset_name,
    csv_path,
    max_pop,
    run,
    runs,
    progress_state,
):
    """
    Set up the DEAP genetic algorithm components and run the full generation loop.

    Calls setup_genetic_algorithm to create the toolbox, population, and Hall of Fame,
    then delegates to run_genetic_algorithm_loop to execute all configured generations.

    :param feature_count: Number of features in the dataset (individual genome length).
    :param pop_size: Population size for this GA run.
    :param shared_pool: Active multiprocessing pool for parallel fitness evaluation.
    :param X_train: Training feature matrix.
    :param y_train: Training target labels.
    :param n_generations: Number of generations to evolve.
    :param cxpb: Crossover probability.
    :param mutpb: Mutation probability.
    :param progress_bar: Optional tqdm progress bar instance.
    :param dataset_name: Dataset name forwarded to the progress bar and GA loop.
    :param csv_path: CSV path forwarded to the GA loop for output directory resolution.
    :param max_pop: Maximum population size forwarded to the progress bar.
    :param run: Current run index (1-based) forwarded to the loop.
    :param runs: Total number of runs forwarded to the loop.
    :param progress_state: Progress-tracking dict forwarded to the loop.
    :return: Tuple of (best_ind, gens_ran, history_data).
    """

    try:
        toolbox, population, hof = setup_genetic_algorithm(
            feature_count, pop_size, pool=shared_pool
        )  # Setup GA components, reusing shared pool
        best_ind, gens_ran, history_data = run_genetic_algorithm_loop(
            toolbox=toolbox,
            population=population,
            hof=hof,
            X_train=X_train,
            y_train=y_train,
            n_generations=n_generations,
            show_progress=False,
            progress_bar=progress_bar,
            dataset_name=dataset_name,
            csv_path=csv_path,
            pop_size=pop_size,
            max_pop=max_pop,
            cxpb=cxpb,
            mutpb=mutpb,
            run=run,
            runs=runs,
            progress_state=progress_state,
        )  # Run GA loop and get generations actually run and comprehensive history data

        return best_ind, gens_ran, history_data  # Return best individual, generation count, and history
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def finalize_iteration_progress(
    progress_state,
    n_generations,
    pop_size,
    gens_ran,
    folds,
    progress_bar,
    dataset_name,
    csv_path,
    max_pop,
    run,
    runs,
):
    """
    Adjust the progress state for early stopping and trigger a final progress bar refresh.

    Subtracts skipped fitness evaluations from the progress total via adjust_progress_for_early_stop,
    then calls update_progress_bar to display the updated iteration count.

    :param progress_state: Mutable progress-tracking dict (mutated in-place).
    :param n_generations: Configured total generations for the run.
    :param pop_size: Population size used for this run.
    :param gens_ran: Number of generations actually executed.
    :param folds: Number of CV folds per evaluation.
    :param progress_bar: Optional tqdm progress bar instance to refresh; skipped when None.
    :param dataset_name: Dataset name forwarded to the progress bar description.
    :param csv_path: CSV path forwarded to the progress bar description.
    :param max_pop: Maximum population size forwarded to the progress bar description.
    :param run: Current run index forwarded to the progress bar description.
    :param runs: Total number of runs forwarded to the progress bar description.
    :return: None
    """

    try:
        adjust_progress_for_early_stop(
            progress_state, n_generations, pop_size, gens_ran, folds
        )  # Subtract skipped evaluations from progress total when the GA stopped early
        (
            update_progress_bar(
                progress_bar,
                dataset_name,
                csv_path,
                pop_size=pop_size,
                max_pop=max_pop,
                n_generations=n_generations,
                run=run,
                runs=runs,
                progress_state=progress_state,
            )
            if progress_bar
            else None
        )  # Refresh progress bar after early-stop adjustment
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def extract_selected_features(best_ind, feature_names):
    """
    Extract the feature names that were selected by the best GA individual.

    Iterates over the binary genome of best_ind in parallel with feature_names,
    returning only the features whose corresponding bit is 1.

    :param best_ind: Binary-coded GA individual where 1 indicates feature selected.
    :param feature_names: List of feature names aligned with the individual's genome.
    :return: List of feature names whose corresponding gene bit is 1.
    """

    try:
        return [
            f for f, bit in zip(feature_names if feature_names is not None else [], best_ind) if bit == 1
        ]  # Collect feature names corresponding to active (1) genes in the individual
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def cache_iteration_result_if_resumable(output_dir, state_id, result):
    if CONFIG["execution"]["resume_progress"] and state_id:
        save_run_result(output_dir, state_id, result)
        cleanup_state_for_id(output_dir, state_id)


def finalize_and_cache_iteration_result(
    best_ind,
    feature_names,
    metrics,
    iteration_start_time,
    history_data,
    gens_ran,
    csv_path,
    pop_size,
    run,
    dataset_name,
    n_generations,
    cxpb,
    mutpb,
    output_dir,
    state_id,
):
    """
    Build the final result dictionary from the iteration's best individual, dispatch plots, persist it, and return it.

    :param best_ind: Best DEAP individual from the completed GA loop.
    :param feature_names: List of feature names corresponding to individual gene indices.
    :param metrics: Tuple of evaluation metrics produced by evaluate_feature_mask_with_test.
    :param iteration_start_time: perf_counter timestamp recorded at the start of the iteration.
    :param history_data: Consolidated generation history dictionary produced by build_ga_history_data_dict.
    :param gens_ran: Number of generations actually executed before stopping.
    :param csv_path: Path to the dataset CSV used for convergence plot naming.
    :param pop_size: Population size used in this run for convergence plot labeling.
    :param run: Current run index (1-based) used in convergence plot labeling.
    :param dataset_name: Dataset name used in convergence plot labeling.
    :param n_generations: Total number of generations configured for this run.
    :param cxpb: Crossover probability used in this run.
    :param mutpb: Mutation probability used in this run.
    :param output_dir: Directory where the result and checkpoint files are stored.
    :param state_id: Deterministic run state identifier used for cache file naming.
    :return: Standardized result dictionary for this GA iteration.
    """

    best_features = extract_selected_features(
        best_ind, feature_names
    )  # Extract the names of features selected by the best individual
    iteration_elapsed_time = time.perf_counter() - iteration_start_time  # Compute total elapsed time for the iteration
    metrics_with_iteration_time = metrics + (
        iteration_elapsed_time,
    )  # Append total iteration time as the 7th metric element
    dispatch_convergence_plots(
        history_data, csv_path, pop_size, run, dataset_name, n_generations, cxpb, mutpb
    )  # Generate and save convergence plots for this run
    result = build_ga_run_result_dict(
        best_ind, metrics_with_iteration_time, best_features, history_data, gens_ran
    )  # Build the standardized result dictionary for this GA iteration
    cache_iteration_result_if_resumable(
        output_dir, state_id, result
    )  # Persist result and remove checkpoint files when resume-progress is enabled
    return result  # Return the completed result dictionary to the caller


def run_single_ga_iteration(
    X_train,
    y_train,
    X_test,
    y_test,
    feature_names,
    pop_size,
    n_generations,
    cxpb,
    mutpb,
    run,
    runs,
    dataset_name,
    csv_path,
    max_pop,
    progress_bar,
    progress_state,
    folds,
    shared_pool=None,
):
    """
    Execute one GA run for a specific population size.

    :param X_train: Training features.
    :param y_train: Training labels.
    :param X_test: Test features.
    :param y_test: Test labels.
    :param feature_names: List of feature names.
    :param pop_size: Population size for this iteration.
    :param n_generations: Number of generations.
    :param cxpb: Crossover probability.
    :param mutpb: Mutation probability.
    :param run: Current run number (1-based).
    :param runs: Total number of runs.
    :param dataset_name: Dataset name.
    :param csv_path: Path to CSV.
    :param max_pop: Maximum population size.
    :param progress_bar: Progress bar instance.
    :param progress_state: Progress state dict.
    :param folds: Number of CV folds.
    :return: Dict with best_ind, metrics, best_features or None if failed.
    """

    try:
        iteration_start_time = time.perf_counter()  # Start tracking total iteration time

        feature_count = len(feature_names) if feature_names is not None else 0  # Count of features

        (
            update_progress_bar(
                progress_bar,
                dataset_name,
                csv_path,
                pop_size=pop_size,
                max_pop=max_pop,
                n_generations=n_generations,
                run=run,
                runs=runs,
                progress_state=progress_state,
            )
            if progress_bar
            else None
        )  # Update progress bar if provided

        output_dir = resolve_ga_output_dir(csv_path)  # Resolve canonical GA output directory from configuration
        cached, state_id = load_cached_run_if_any(
            output_dir, csv_path, pop_size, n_generations, cxpb, mutpb, run, folds, y_train, y_test
        )  # Try to load cached run result and state id
        if cached:  # If cached result found
            return cached  # Return cached result immediately

        best_ind, gens_ran, history_data = execute_ga_setup_and_loop(
            feature_count,
            pop_size,
            shared_pool,
            X_train,
            y_train,
            n_generations,
            cxpb,
            mutpb,
            progress_bar,
            dataset_name,
            csv_path,
            max_pop,
            run,
            runs,
            progress_state,
        )  # Set up GA components and run the full generation loop

        if best_ind is None:  # If GA failed
            return None  # Exit early

        metrics = evaluate_feature_mask_with_test(
            best_ind, X_train, y_train, X_test, y_test
        )  # Evaluate best feature mask with full test metrics

        finalize_iteration_progress(
            progress_state,
            n_generations,
            pop_size,
            gens_ran,
            folds,
            progress_bar,
            dataset_name,
            csv_path,
            max_pop,
            run,
            runs,
        )  # Adjust progress for early stopping and refresh progress bar

        result = finalize_and_cache_iteration_result(
            best_ind,
            feature_names,
            metrics,
            iteration_start_time,
            history_data,
            gens_ran,
            csv_path,
            pop_size,
            run,
            dataset_name,
            n_generations,
            cxpb,
            mutpb,
            output_dir,
            state_id,
        )  # Build, cache, and return the final iteration result

        return result  # Return results
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def aggregate_sweep_results(results, min_pop, max_pop, dataset_name):
    """
    Aggregate results per population size and find best.

    :param results: Dict mapping pop_size to runs list.
    :param min_pop: Minimum population size.
    :param max_pop: Maximum population size.
    :param dataset_name: Dataset name.
    :return: Tuple (best_score, best_result, best_metrics, results_dict).
    """

    try:
        best_score = -1  # Initialize best score
        best_result = None  # Initialize best result
        best_metrics = None  # Initialize best metrics

        for pop_size in range(min_pop, max_pop + 1):  # For each population size
            runs_list = results[pop_size]["runs"]  # Get runs list
            if not runs_list:  # If no runs
                results.pop(pop_size, None)  # Remove entry
                continue  # Skip to next population size

            all_metrics = [r["metrics"] for r in runs_list]  # Collect all metrics
            avg_metrics = tuple(np.mean(all_metrics, axis=0))  # Compute average metrics

            feature_sets = [set(r["best_features"]) for r in runs_list]  # Collect feature sets
            common_features = set.intersection(*feature_sets) if feature_sets else set()  # Find common features

            results[pop_size]["avg_metrics"] = avg_metrics  # Store average metrics
            results[pop_size]["common_features"] = common_features  # Store common features

            f1_avg = avg_metrics[3]  # Average F1-Score
            if f1_avg > best_score:  # If this is the best score so far
                best_score = f1_avg  # Update best score
                best_metrics = avg_metrics  # Update best metrics
                best_result = (pop_size, runs_list, common_features)  # Update best result

            print(
                f"{BackgroundColors.GREEN}Pop {BackgroundColors.CYAN}{pop_size}{BackgroundColors.GREEN}: AVG F1"
                f" {BackgroundColors.GREEN}{f1_avg}{BackgroundColors.GREEN}, Common Features"
                f" {BackgroundColors.CYAN}{len(common_features)}{Style.RESET_ALL}"
            )  # Print summary
            for i, run_data in enumerate(runs_list):  # For each run
                unique = set(run_data["best_features"]) - common_features  # Unique features
                print(
                    f"  {BackgroundColors.GREEN}Run {BackgroundColors.CYAN}{i+1}{BackgroundColors.GREEN}:"
                    f" {BackgroundColors.GREEN}unique features {BackgroundColors.CYAN}{len(unique)}{Style.RESET_ALL}"
                )  # Print unique features count

            send_telegram_message(
                TELEGRAM_BOT,
                [
                    f"Completed {len(runs_list)} runs for population size {pop_size} on {dataset_name} -> AVG F1-Score:"
                    f" {f1_avg}"
                ],
            )  # Send progress message

        return best_score, best_result, best_metrics, results  # Return aggregated results
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_convergence_generation(history_f1, threshold_pct=0.95):
    """
    Compute the generation at which the algorithm reached a specified percentage of its best F1 score.

    :param history_f1: List of best F1 scores per generation
    :param threshold_pct: Percentage of best score to consider as convergence (default: 0.95 = 95%)
    :return: Generation number where convergence was reached, or len(history_f1) if never reached
    """

    try:
        if not history_f1:  # If no history data
            return 0  # Return 0 as fallback

        try:  # Attempt to compute convergence generation
            best_f1 = max(history_f1)  # Find the best F1 score achieved
            if best_f1 <= 0:  # If best F1 is zero or negative
                return len(history_f1)  # Return total generations as fallback

            threshold = best_f1 * threshold_pct  # Compute threshold value
            for gen, f1 in enumerate(history_f1, start=1):  # Iterate through history with 1-based generation numbers
                if f1 >= threshold:  # If this generation reached the threshold
                    return gen  # Return the generation number

            return len(history_f1)  # Return total generations if threshold never reached
        except Exception:  # If calculation fails
            return len(history_f1) if history_f1 else 0  # Return length or 0
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def aggregate_run_metrics(run_result):
    """
    Extract and aggregate metrics from a single run result for comparison table.

    :param run_result: Dict containing run results (best_ind, metrics, best_features, history_data, gens_ran)
    :return: Dict with aggregated metrics or None if data unavailable
    """

    try:
        if not run_result:  # If no result provided
            return None  # Return None

        try:  # Attempt to extract and compute metrics
            metrics = run_result.get("metrics", [])  # Get metrics tuple
            history_data = run_result.get("history_data", {})  # Get history data dict
            gens_ran = run_result.get("gens_ran", 0)  # Get generations executed

            best_f1_final = metrics[3] if len(metrics) > 3 else 0.0  # Final F1 score from test evaluation
            n_features = len(run_result.get("best_features", []))  # Number of selected features in best individual
            best_features_list = list(
                run_result.get("best_features", [])
            )  # Extract selected feature names list from best individual

            if isinstance(history_data, dict):  # If history data is available as dict
                best_f1_history = history_data.get("best_f1", [])  # Best F1 per generation
                best_features_history = history_data.get("best_features", [])  # Best features per generation
                avg_f1_history = history_data.get("avg_f1", [])  # Population avg F1 per generation
                avg_features_history = history_data.get("avg_features", [])  # Population avg features per generation
                pareto_size_history = history_data.get("pareto_size", [])  # Pareto front size per generation
                hypervolume_history = history_data.get("hypervolume", [])  # Hypervolume per generation
                diversity_history = history_data.get("diversity", [])  # Diversity per generation
            else:  # If history data not available or wrong format
                best_f1_history = []  # Empty list
                best_features_history = []  # noqa: F841 - retain the history unpacking layout
                avg_f1_history = []  # Empty list
                avg_features_history = []  # Empty list
                pareto_size_history = []  # Empty list
                hypervolume_history = []  # Empty list
                diversity_history = []  # noqa: F841 - retain the history unpacking layout

            avg_population_f1 = np.mean(avg_f1_history) if avg_f1_history else 0.0  # Mean of population averages
            avg_feature_count = np.mean(avg_features_history) if avg_features_history else 0.0  # Mean of feature counts
            pareto_size_final = pareto_size_history[-1] if pareto_size_history else 0  # Final Pareto front size
            hypervolume_final = hypervolume_history[-1] if hypervolume_history else 0.0  # Final hypervolume
            convergence_gen = compute_convergence_generation(
                best_f1_history, threshold_pct=0.95
            )  # Generation reaching 95% of best
            convergence_gen_safe = (
                int(convergence_gen) if convergence_gen is not None else 0
            )  # Ensure int type; default 0 when None

            return {
                "best_f1_final": float(best_f1_final),  # Final best F1 score
                "n_features": int(n_features),  # Number of features in the best individual
                "best_features_list": best_features_list,  # List of selected feature names from best individual
                "avg_population_f1": float(avg_population_f1),  # Average population F1 across generations
                "avg_feature_count": float(avg_feature_count),  # Average feature count across generations
                "pareto_size_final": int(pareto_size_final),  # Final Pareto front size
                "hypervolume_final": float(hypervolume_final),  # Final hypervolume metric
                "convergence_gen": int(convergence_gen_safe),  # Generation reaching convergence (0 if unknown)
                "gens_executed": int(gens_ran),  # Total generations actually executed
            }  # Return aggregated metrics dict

        except Exception:  # If any processing fails
            return None  # Return None
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_common_and_unique_features(comparison_rows: list, all_feature_sets: list) -> list:
    """
    Compute common and unique features strings for comparison rows.

    :param comparison_rows: List of row dicts produced for the dataset comparisons.
    :param all_feature_sets: Parallel list of sets containing features for each row.
    :return: The input list of row dicts with two new keys appended per row: common_features and unique_features.
    """

    try:  # Protect function computation to capture and report any unexpected errors
        if not comparison_rows:  # Verify if there are no comparison rows to process
            return comparison_rows  # Return early when no rows are present

        if not all_feature_sets:  # Verify if feature sets list is empty despite rows existing
            for row in comparison_rows:  # Iterate rows to ensure keys exist even when features missing
                row["common_features"] = ""  # Assign empty string when no feature sets available
                row["unique_features"] = ""  # Assign empty string when no feature sets available
            return comparison_rows  # Return rows after adding empty columns

        common_features_set = (
            set.intersection(*all_feature_sets) if len(all_feature_sets) > 1 else set(all_feature_sets[0])
        )  # Compute intersection of all run feature sets for this dataset

        common_features_str = ",".join(
            sorted(common_features_set)
        )  # Format the intersection as sorted comma-separated string

        for idx, row in enumerate(comparison_rows):  # Iterate each row to compute per-run unique features
            run_feature_set = (
                all_feature_sets[idx] if idx < len(all_feature_sets) else set()
            )  # Safely retrieve corresponding feature set

            other_sets = [
                all_feature_sets[j] for j in range(len(all_feature_sets)) if j != idx
            ]  # Build list of other runs' feature sets

            union_others = (
                set.union(*other_sets) if other_sets else set()
            )  # Compute union of other runs or empty set when none exist

            unique_features_set = (
                run_feature_set - union_others
            )  # Subtract union of others to get features exclusive to this run

            unique_features_str = ",".join(
                sorted(unique_features_set)
            )  # Format unique features as sorted comma-separated string

            row["common_features"] = common_features_str  # Assign same common features string to every row
            row["unique_features"] = unique_features_str  # Assign unique features string specific to this run

        return comparison_rows  # Return augmented rows to caller
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_comparison_rows(results_dict, min_pop, max_pop, dataset_name, cxpb, mutpb, n_generations):
    """
    Build a list of row dicts for the multi-run comparison table including cross-run feature overlap columns.

    Iterates over all population sizes in [min_pop, max_pop] and all runs
    within each population size, aggregating metrics per run. After collecting
    all rows, computes common_features (intersection across all runs) and
    unique_features (features exclusive to each run) and appends them as columns.

    :param results_dict: Dict mapping pop_size to {"runs": [...], ...}.
    :param min_pop: Minimum population size to include.
    :param max_pop: Maximum population size to include.
    :param dataset_name: Dataset name to record in each row.
    :param cxpb: Crossover probability to record in each row.
    :param mutpb: Mutation probability to record in each row.
    :param n_generations: Configured maximum number of generations.
    :return: List of row dicts with common_features and unique_features columns appended.
    """

    try:
        comparison_rows = []  # Initialize list to collect comparison row dicts
        all_feature_sets = []  # Initialize parallel list to collect feature sets per row for cross-run analysis

        for pop_size in range(min_pop, max_pop + 1):  # Iterate over all population sizes
            if pop_size not in results_dict:  # Skip population sizes with no results
                continue  # Skip to next population size

            runs_list = results_dict[pop_size].get("runs", [])  # Extract runs list for this population size

            for run_idx, run_result in enumerate(runs_list, start=1):  # Iterate runs with 1-based index
                aggregated = aggregate_run_metrics(run_result)  # Aggregate metrics from this run

                if aggregated is None:  # Skip runs with failed aggregation
                    continue  # Skip this run

                features_list_str = (
                    "[" + ",".join(aggregated["best_features_list"]) + "]"
                )  # Format selected features as CSV-safe bracketed string
                row = {
                    "dataset": dataset_name,  # Dataset name
                    "run_id": run_idx,  # Run identifier (1-based)
                    "pop_size": pop_size,  # Population size
                    "n_generations": int(n_generations),  # Configured maximum number of generations
                    "gens_executed": aggregated["gens_executed"],  # Actual generations executed before stopping
                    "cxpb": cxpb,  # Crossover probability
                    "mutpb": mutpb,  # Mutation probability
                    "best_f1_final": aggregated["best_f1_final"],  # Final best F1 score
                    "avg_population_f1": aggregated["avg_population_f1"],  # Average population F1
                    "n_features": aggregated["n_features"],  # Number of features in best individual
                    "avg_feature_count": aggregated["avg_feature_count"],  # Average feature count
                    "features_list": features_list_str,  # List of selected feature names from best individual
                    "pareto_size_final": aggregated["pareto_size_final"],  # Final Pareto size
                    "hypervolume_final": aggregated["hypervolume_final"],  # Final hypervolume
                    "convergence_gen": aggregated["convergence_gen"],  # Convergence generation
                }  # Build row dict with schema column order
                comparison_rows.append(row)  # Add row to comparison list
                all_feature_sets.append(
                    set(aggregated["best_features_list"])
                )  # Collect feature set for cross-run overlap computation

        comparison_rows = compute_common_and_unique_features(
            comparison_rows, all_feature_sets
        )  # Verify compute and append common/unique columns

        return comparison_rows  # Return collected comparison rows
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def print_comparison_table_summary(df_comparison, dataset_name, min_pop, max_pop):
    """
    Print a formatted summary of a multi-run comparison DataFrame to stdout.

    :param df_comparison: DataFrame produced by the comparison table pipeline.
    :param dataset_name: Name of the dataset being summarized.
    :param min_pop: Minimum population size tested.
    :param max_pop: Maximum population size tested.
    :return: None
    """

    try:
        print(f"\n{BackgroundColors.GREEN}{'='*80}{Style.RESET_ALL}")
        print(
            f"{BackgroundColors.GREEN}Multi-Run Comparison Summary for"
            f" {BackgroundColors.CYAN}{dataset_name}{Style.RESET_ALL}"
        )
        print(f"{BackgroundColors.GREEN}{'='*80}{Style.RESET_ALL}")
        print(
            f"{BackgroundColors.GREEN}Total Runs Analyzed: {BackgroundColors.CYAN}{len(df_comparison)}{Style.RESET_ALL}"
        )
        print(
            f"{BackgroundColors.GREEN}Population Sizes: {BackgroundColors.CYAN}{min_pop} - {max_pop}{Style.RESET_ALL}"
        )
        print(
            f"{BackgroundColors.GREEN}Mean Best F1:"
            f" {BackgroundColors.CYAN}{df_comparison['best_f1_final'].mean():.4f}{Style.RESET_ALL}"
        )
        print(
            f"{BackgroundColors.GREEN}Std Best F1:"
            f" {BackgroundColors.CYAN}{df_comparison['best_f1_final'].std():.4f}{Style.RESET_ALL}"
        )
        print(
            f"{BackgroundColors.GREEN}Mean Final Features:"
            f" {BackgroundColors.CYAN}{df_comparison['n_features'].mean():.2f}{Style.RESET_ALL}"
        )
        print(
            f"{BackgroundColors.GREEN}Mean Convergence Gen:"
            f" {BackgroundColors.CYAN}{df_comparison['convergence_gen'].mean():.1f}{Style.RESET_ALL}"
        )
        print(f"{BackgroundColors.GREEN}{'='*80}{Style.RESET_ALL}\n")
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def generate_run_comparison_table(results_dict, csv_path, dataset_name, min_pop, max_pop, n_generations, cxpb, mutpb):
    """
    Generate a CSV comparison table aggregating metrics across all runs and population sizes.

    :param results_dict: Dict mapping pop_size to {"runs": [...], "avg_metrics": ..., "common_features": ...}
    :param csv_path: Path to the dataset CSV (used to determine output directory)
    :param dataset_name: Name of the dataset
    :param min_pop: Minimum population size tested
    :param max_pop: Maximum population size tested
    :param n_generations: Number of generations configured
    :param cxpb: Crossover probability used
    :param mutpb: Mutation probability used
    :return: Path to the saved comparison CSV file, or None if generation failed
    """

    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Generating multi-run comparison table for"
            f" {BackgroundColors.CYAN}{dataset_name}{Style.RESET_ALL}"
        )  # Log generation start

        try:  # Attempt to generate comparison table
            ga_export_cfg = CONFIG.get("genetic_algorithm", {}).get("export", {})
            ga_results_dir_raw = ga_export_cfg.get("results_dir") or os.path.join(
                "Feature_Analysis", "Genetic_Algorithm"
            )
            if os.path.isabs(ga_results_dir_raw):
                output_dir = os.path.abspath(os.path.expanduser(ga_results_dir_raw))
            else:
                output_dir = os.path.abspath(
                    os.path.expanduser(os.path.join(os.path.dirname(csv_path) or ".", ga_results_dir_raw))
                )
            comparison_dir = os.path.join(output_dir, "ga_run_comparisons")  # Subdirectory for comparison tables
            os.makedirs(comparison_dir, exist_ok=True)  # Ensure directory exists

            comparison_rows = build_comparison_rows(
                results_dict, min_pop, max_pop, dataset_name, cxpb, mutpb, n_generations
            )  # Build comparison data rows for all population sizes and runs

            if not comparison_rows:  # If no rows generated
                verbose_output(
                    f"{BackgroundColors.YELLOW}No comparison data available to generate table{Style.RESET_ALL}"
                )  # Log warning
                return None  # Return None

            df_comparison = pd.DataFrame(comparison_rows)  # Create DataFrame from rows

            csv_column_order = [
                "dataset",
                "run_id",
                "pop_size",
                "n_generations",
                "gens_executed",
                "cxpb",
                "mutpb",
                "best_f1_final",
                "avg_population_f1",
                "n_features",
                "avg_feature_count",
                "features_list",
                "pareto_size_final",
                "hypervolume_final",
                "convergence_gen",
                "common_features",
                "unique_features",
            ]  # Define required CSV column order including cross-run feature analysis columns
            df_comparison = df_comparison.reindex(
                columns=csv_column_order
            )  # Enforce exact column order for output schema

            df_comparison = df_comparison.sort_values(["pop_size", "run_id"]).reset_index(
                drop=True
            )  # Sort and reset index

            base_dataset_name = safe_filename(os.path.splitext(os.path.basename(csv_path))[0])  # Sanitized dataset name
            comparison_filename = f"{base_dataset_name}_multi_run_comparison.csv"  # Deterministic filename
            comparison_path = os.path.join(comparison_dir, comparison_filename)  # Full path

            df_comparison = run_metadata.annotate_hardware(df_comparison, column="Report_Hardware")
            generate_csv_and_image(
                df_comparison, comparison_path, is_visualizable=True
            )  # Save CSV and generate PNG image

            verbose_output(
                f"{BackgroundColors.GREEN}Saved multi-run comparison table to"
                f" {BackgroundColors.CYAN}{comparison_path}{Style.RESET_ALL}"
            )  # Log success

            print_comparison_table_summary(
                df_comparison, dataset_name, min_pop, max_pop
            )  # Print formatted summary statistics for the comparison table

            return comparison_path  # Return path to saved file

        except Exception as e:  # If any error occurs
            verbose_output(
                f"{BackgroundColors.YELLOW}Failed to generate comparison table: {e}{Style.RESET_ALL}"
            )  # Log error
            return None  # Return None
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def collect_all_runs_data(results_dict, min_pop, max_pop):
    """
    Collect per-run history and final metrics from a population sweep results dict.

    Iterates over all population sizes in [min_pop, max_pop] and all runs within
    each size, returning only runs that contain a valid history_data dict.

    :param results_dict: Dict mapping pop_size to {"runs": [...], ...}.
    :param min_pop: Minimum population size to include.
    :param max_pop: Maximum population size to include.
    :return: List of dicts, each with keys "pop_size", "run_id", "history_data",
             "final_f1", "final_features".
    """

    try:
        all_runs_data = []  # Initialize list to collect run records
        for pop_size in range(min_pop, max_pop + 1):  # Iterate over all population sizes
            if pop_size not in results_dict:  # Skip population sizes with no results
                continue  # Skip to next population size
            runs_list = results_dict[pop_size].get("runs", [])  # Extract runs list for this population size
            for run_idx, run_result in enumerate(runs_list, start=1):  # Iterate runs with 1-based index
                history_data = run_result.get("history_data", {})  # Get history data
                metrics = run_result.get("metrics", [])  # Get final metrics
                if not isinstance(history_data, dict):  # Skip runs with missing or invalid history
                    continue  # Skip this run
                run_info = {
                    "pop_size": pop_size,  # Population size used for this run
                    "run_id": run_idx,  # Run identifier (1-based)
                    "history_data": history_data,  # Full history data dict for this run
                    "final_f1": metrics[3] if len(metrics) > 3 else 0.0,  # Final best F1-score
                    "final_features": len(run_result.get("best_features", [])),  # Final selected feature count
                }  # Build run info record
                all_runs_data.append(run_info)  # Append to collection
        return all_runs_data  # Return collected run records
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def plot_comparison_overlay_f1(all_runs_data, comparison_dir, base_dataset_name, dataset_name, total_runs):
    """
    Generate overlay line plot of best F1-score convergence across all runs.

    :param all_runs_data: List of run data dictionaries with history_data, pop_size, run_id.
    :param comparison_dir: Output directory for comparison plots.
    :param base_dataset_name: Sanitized dataset name for filename construction.
    :param dataset_name: Display name of the dataset for plot titles.
    :param total_runs: Total number of runs for title annotation.
    :return: Path to saved plot, or None if generation failed.
    """

    try:
        plt.figure(figsize=(12, 7))  # Create figure with larger dimensions
        cmap = plt.cm.get_cmap('tab10' if total_runs <= 10 else 'tab20')  # Get colormap based on number of runs
        colors = [
            cmap(i / min(total_runs, 20 if total_runs > 10 else 10)) for i in range(total_runs)
        ]  # Generate color list

        for idx, run_data in enumerate(all_runs_data):  # For each run
            best_f1_history = run_data["history_data"].get("best_f1", [])  # Get best F1 history
            if not best_f1_history:  # If no history data
                continue  # Skip this run

            generations = list(range(1, len(best_f1_history) + 1))  # Generate generation numbers
            color = colors[idx % len(colors)]  # Select color from palette
            label = f"Pop{run_data['pop_size']}_Run{run_data['run_id']}"  # Create label

            plt.plot(
                generations, best_f1_history, linestyle="-", color=color, linewidth=1.5, alpha=0.7, label=label
            )  # Plot run

        plt.xlabel("Generation", fontsize=12)  # Set X-axis label
        plt.ylabel("Best F1-Score", fontsize=12)  # Set Y-axis label
        plt.title(f"Multi-Run Best F1-Score Overlay\n{dataset_name} ({total_runs} runs)", fontsize=14)  # Set plot title
        plt.grid(True, linestyle="--", alpha=0.3)  # Add grid with reduced alpha
        if total_runs <= 15:  # If 15 runs or fewer
            plt.legend(loc="best", fontsize=8, ncol=2)  # Add legend with 2 columns
        plt.tight_layout()  # Adjust layout
        plot_path = os.path.join(comparison_dir, f"{base_dataset_name}_overlay_best_f1.png")  # Define plot path
        ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
        plt.close()  # Close plot
        return plot_path  # Return saved plot path
    except Exception:  # If plotting fails
        plt.close()  # Close plot
        return None  # Return None on failure


def plot_comparison_distributions(all_runs_data, comparison_dir, base_dataset_name, dataset_name, total_runs):
    """
    Generate distribution histograms for final F1-scores, feature counts, and hypervolumes.

    :param all_runs_data: List of run data dictionaries with final_f1, final_features, and history_data.
    :param comparison_dir: Output directory for comparison plots.
    :param base_dataset_name: Sanitized dataset name for filename construction.
    :param dataset_name: Display name of the dataset for plot titles.
    :param total_runs: Total number of runs for title annotation.
    :return: List of paths to saved distribution plots.
    """

    try:
        saved = []  # List to collect paths of saved distribution plots

        try:  # Try to create F1-score distribution histogram
            final_f1_scores = [run["final_f1"] for run in all_runs_data]  # Extract final F1 scores

            plt.figure(figsize=(10, 6))  # Create figure
            plt.hist(
                final_f1_scores, bins=min(20, max(5, total_runs // 2)), color="#2ca02c", alpha=0.7, edgecolor="black"
            )  # Plot histogram
            plt.axvline(
                float(np.mean(final_f1_scores)),
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {np.mean(final_f1_scores):.4f}",
            )  # Add mean line
            plt.axvline(
                float(np.median(final_f1_scores)),
                color="blue",
                linestyle="--",
                linewidth=2,
                label=f"Median: {np.median(final_f1_scores):.4f}",
            )  # Add median line
            plt.xlabel("Final Best F1-Score", fontsize=12)  # Set X-axis label
            plt.ylabel("Frequency", fontsize=12)  # Set Y-axis label
            plt.title(
                f"Distribution of Final Best F1-Scores\n{dataset_name} ({total_runs} runs)", fontsize=14
            )  # Set plot title
            plt.legend(loc="best")  # Add legend
            plt.grid(True, linestyle="--", alpha=0.3, axis="y")  # Add Y-axis grid
            plt.tight_layout()  # Adjust layout
            plot_path = os.path.join(comparison_dir, f"{base_dataset_name}_dist_final_f1.png")  # Define plot path
            ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
            plt.close()  # Close plot
            saved.append(plot_path)  # Add to saved plots list
        except Exception:  # If plotting fails
            plt.close()  # Close plot

        try:  # Try to create feature count distribution histogram
            final_features = [run["final_features"] for run in all_runs_data]  # Extract final feature counts

            plt.figure(figsize=(10, 6))  # Create figure
            plt.hist(
                final_features, bins=min(20, max(5, total_runs // 2)), color="#ff7f0e", alpha=0.7, edgecolor="black"
            )  # Plot histogram
            plt.axvline(
                float(np.mean(final_features)),
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {np.mean(final_features):.1f}",
            )  # Add mean line
            plt.axvline(
                float(np.median(final_features)),
                color="blue",
                linestyle="--",
                linewidth=2,
                label=f"Median: {np.median(final_features):.0f}",
            )  # Add median line
            plt.xlabel("Final Feature Count", fontsize=12)  # Set X-axis label
            plt.ylabel("Frequency", fontsize=12)  # Set Y-axis label
            plt.title(
                f"Distribution of Final Feature Counts\n{dataset_name} ({total_runs} runs)", fontsize=14
            )  # Set plot title
            plt.legend(loc="best")  # Add legend
            plt.grid(True, linestyle="--", alpha=0.3, axis="y")  # Add Y-axis grid
            plt.tight_layout()  # Adjust layout
            plot_path = os.path.join(comparison_dir, f"{base_dataset_name}_dist_final_features.png")  # Define plot path
            ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
            plt.close()  # Close plot
            saved.append(plot_path)  # Add to saved plots list
        except Exception:  # If plotting fails
            plt.close()  # Close plot

        try:  # Try to create hypervolume distribution histogram
            final_hypervolumes = []  # List to store hypervolume values
            for run in all_runs_data:  # For each run
                hv_history = run["history_data"].get("hypervolume", [])  # Get hypervolume history
                if hv_history:  # If hypervolume data exists
                    final_hypervolumes.append(hv_history[-1])  # Add final hypervolume

            if final_hypervolumes:  # If any hypervolume data collected
                plt.figure(figsize=(10, 6))  # Create figure
                plt.hist(
                    final_hypervolumes,
                    bins=min(20, max(5, len(final_hypervolumes) // 2)),
                    color="#8c564b",
                    alpha=0.7,
                    edgecolor="black",
                )  # Plot histogram
                plt.axvline(
                    float(np.mean(final_hypervolumes)),
                    color="red",
                    linestyle="--",
                    linewidth=2,
                    label=f"Mean: {np.mean(final_hypervolumes):.4f}",
                )  # Add mean line
                plt.axvline(
                    float(np.median(final_hypervolumes)),
                    color="blue",
                    linestyle="--",
                    linewidth=2,
                    label=f"Median: {np.median(final_hypervolumes):.4f}",
                )  # Add median line
                plt.xlabel("Final Hypervolume", fontsize=12)  # Set X-axis label
                plt.ylabel("Frequency", fontsize=12)  # Set Y-axis label
                plt.title(
                    f"Distribution of Final Hypervolume\n{dataset_name} ({len(final_hypervolumes)} runs)", fontsize=14
                )  # Set plot title
                plt.legend(loc="best")  # Add legend
                plt.grid(True, linestyle="--", alpha=0.3, axis="y")  # Add Y-axis grid
                plt.tight_layout()  # Adjust layout
                plot_path = os.path.join(
                    comparison_dir, f"{base_dataset_name}_dist_final_hypervolume.png"
                )  # Define plot path
                ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
                plt.close()  # Close plot
                saved.append(plot_path)  # Add to saved plots list
        except Exception:  # If plotting fails
            plt.close()  # Close plot

        return saved  # Return all saved distribution plot paths
    except Exception:  # If overall distribution plotting fails
        return []  # Return empty list on failure


def plot_comparison_per_run_bars(all_runs_data, comparison_dir, base_dataset_name, dataset_name, total_runs):
    """
    Generate per-run bar charts for final F1-scores, feature counts, and hypervolumes.

    :param all_runs_data: Run dictionaries with final_f1, final_features,
        pop_size, run_id, and history_data.
    :param comparison_dir: Output directory for comparison plots.
    :param base_dataset_name: Sanitized dataset name for filename construction.
    :param dataset_name: Display name of the dataset for plot titles.
    :param total_runs: Total number of runs for title annotation.
    :return: List of paths to saved bar chart plots.
    """

    try:
        saved = []  # List to collect paths of saved bar chart plots

        try:  # Try to create F1-score bar chart with quartile coloring
            run_labels = [f"P{run['pop_size']}_R{run['run_id']}" for run in all_runs_data]  # Create run labels
            final_f1_scores = [run["final_f1"] for run in all_runs_data]  # Extract final F1 scores

            plt.figure(figsize=(max(12, total_runs * 0.4), 6))  # Create figure with width scaled to number of runs
            bars = plt.bar(
                range(len(run_labels)), final_f1_scores, color="#1f77b4", alpha=0.7, edgecolor="black"
            )  # Create bar chart

            sorted_f1 = sorted(final_f1_scores)  # Sort F1 scores
            threshold_high = (
                sorted_f1[int(0.75 * len(sorted_f1))] if len(sorted_f1) > 4 else max(sorted_f1)
            )  # Top 25% threshold
            threshold_low = (
                sorted_f1[int(0.25 * len(sorted_f1))] if len(sorted_f1) > 4 else min(sorted_f1)
            )  # Bottom 25% threshold

            for idx, (bar, f1) in enumerate(zip(bars, final_f1_scores)):  # For each bar
                if f1 >= threshold_high:  # If in top 25%
                    bar.set_color("#2ca02c")  # Green
                elif f1 <= threshold_low:  # If in bottom 25%
                    bar.set_color("#d62728")  # Red

            plt.xlabel("Run ID", fontsize=12)  # Set X-axis label
            plt.ylabel("Final Best F1-Score", fontsize=12)  # Set Y-axis label
            plt.title(f"Final Best F1-Score per Run\n{dataset_name} ({total_runs} runs)", fontsize=14)  # Set plot title
            plt.xticks(
                range(len(run_labels)), run_labels, rotation=45, ha="right", fontsize=8
            )  # Set X-axis ticks with rotation
            plt.grid(True, linestyle="--", alpha=0.3, axis="y")  # Add Y-axis grid
            plt.tight_layout()  # Adjust layout
            plot_path = os.path.join(comparison_dir, f"{base_dataset_name}_bar_final_f1.png")  # Define plot path
            ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
            plt.close()  # Close plot
            saved.append(plot_path)  # Add to saved plots list
        except Exception:  # If plotting fails
            plt.close()  # Close plot

        try:  # Try to create feature count bar chart
            run_labels = [f"P{run['pop_size']}_R{run['run_id']}" for run in all_runs_data]  # Create run labels
            final_features = [run["final_features"] for run in all_runs_data]  # Extract final feature counts

            plt.figure(figsize=(max(12, total_runs * 0.4), 6))  # Create figure with width scaled to number of runs
            plt.bar(
                range(len(run_labels)), final_features, color="#ff7f0e", alpha=0.7, edgecolor="black"
            )  # Create bar chart
            plt.xlabel("Run ID", fontsize=12)  # Set X-axis label
            plt.ylabel("Final Feature Count", fontsize=12)  # Set Y-axis label
            plt.title(f"Final Feature Count per Run\n{dataset_name} ({total_runs} runs)", fontsize=14)  # Set plot title
            plt.xticks(
                range(len(run_labels)), run_labels, rotation=45, ha="right", fontsize=8
            )  # Set X-axis ticks with rotation
            plt.grid(True, linestyle="--", alpha=0.3, axis="y")  # Add Y-axis grid
            plt.tight_layout()  # Adjust layout
            plot_path = os.path.join(comparison_dir, f"{base_dataset_name}_bar_final_features.png")  # Define plot path
            ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
            plt.close()  # Close plot
            saved.append(plot_path)  # Add to saved plots list
        except Exception:  # If plotting fails
            plt.close()  # Close plot

        try:  # Try to create hypervolume bar chart
            run_info_with_hv = []  # List to store runs with hypervolume data
            for run in all_runs_data:  # For each run
                hv_history = run["history_data"].get("hypervolume", [])  # Get hypervolume history
                if hv_history:  # If hypervolume data exists
                    run_info_with_hv.append(
                        {
                            "label": f"P{run['pop_size']}_R{run['run_id']}",  # Run label
                            "hypervolume": hv_history[-1],  # Final hypervolume
                        }
                    )  # Add to list

            if run_info_with_hv:  # If any runs have hypervolume data
                run_labels_hv = [r["label"] for r in run_info_with_hv]  # Extract labels
                hypervolumes = [r["hypervolume"] for r in run_info_with_hv]  # Extract hypervolumes

                plt.figure(figsize=(max(12, len(run_labels_hv) * 0.4), 6))  # Create figure
                plt.bar(
                    range(len(run_labels_hv)), hypervolumes, color="#8c564b", alpha=0.7, edgecolor="black"
                )  # Create bar chart
                plt.xlabel("Run ID", fontsize=12)  # Set X-axis label
                plt.ylabel("Final Hypervolume", fontsize=12)  # Set Y-axis label
                plt.title(
                    f"Final Hypervolume per Run\n{dataset_name} ({len(run_labels_hv)} runs)", fontsize=14
                )  # Set plot title
                plt.xticks(
                    range(len(run_labels_hv)), run_labels_hv, rotation=45, ha="right", fontsize=8
                )  # Set X-axis ticks
                plt.grid(True, linestyle="--", alpha=0.3, axis="y")  # Add Y-axis grid
                plt.tight_layout()  # Adjust layout
                plot_path = os.path.join(
                    comparison_dir, f"{base_dataset_name}_bar_final_hypervolume.png"
                )  # Define plot path
                ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
                plt.close()  # Close plot
                saved.append(plot_path)  # Add to saved plots list
        except Exception:  # If plotting fails
            plt.close()  # Close plot

        return saved  # Return all saved bar chart plot paths
    except Exception:  # If overall bar chart plotting fails
        return []  # Return empty list on failure


def plot_comparison_aggregated_convergence(all_runs_data, comparison_dir, base_dataset_name, dataset_name):
    """
    Generate aggregated mean plus/minus standard deviation convergence plot for best F1-scores.

    :param all_runs_data: List of run data dictionaries with history_data containing best_f1 lists.
    :param comparison_dir: Output directory for comparison plots.
    :param base_dataset_name: Sanitized dataset name for filename construction.
    :param dataset_name: Display name of the dataset for plot titles.
    :return: Path to saved plot, or None if generation failed.
    """

    try:
        all_f1_histories = []  # List to store all F1 histories
        max_gens = 0  # Track maximum generation count

        for run in all_runs_data:  # For each run
            best_f1_history = run["history_data"].get("best_f1", [])  # Get best F1 history
            if best_f1_history:  # If history exists
                all_f1_histories.append(best_f1_history)  # Add to list
                max_gens = max(max_gens, len(best_f1_history))  # Update max generations

        if not all_f1_histories or max_gens == 0:  # If no F1 histories collected
            return None  # Nothing to plot

        aligned_histories = []  # List to store aligned histories
        for history in all_f1_histories:  # For each history
            if len(history) < max_gens:  # If shorter than max
                padded = history + [history[-1]] * (max_gens - len(history))  # Pad with last value
                aligned_histories.append(padded)  # Add padded history
            else:  # If already at max length
                aligned_histories.append(history)  # Add as is

        histories_array = np.array(aligned_histories)  # Convert to numpy array
        mean_f1 = np.mean(histories_array, axis=0)  # Compute mean per generation
        std_f1 = np.std(histories_array, axis=0)  # Compute std dev per generation
        generations = list(range(1, max_gens + 1))  # Generate generation numbers

        plt.figure(figsize=(12, 7))  # Create figure
        plt.plot(generations, mean_f1, color="#1f77b4", linewidth=2.5, label="Mean Best F1")  # Plot mean
        plt.fill_between(
            generations, mean_f1 - std_f1, mean_f1 + std_f1, color="#1f77b4", alpha=0.2, label="± 1 Std Dev"
        )  # Fill std dev region
        plt.xlabel("Generation", fontsize=12)  # Set X-axis label
        plt.ylabel("Best F1-Score", fontsize=12)  # Set Y-axis label
        plt.title(
            f"Aggregated Best F1-Score Convergence (Mean ± Std Dev)\n{dataset_name} ({len(all_f1_histories)} runs)",
            fontsize=14,
        )  # Set plot title
        plt.legend(loc="best", fontsize=10)  # Add legend
        plt.grid(True, linestyle="--", alpha=0.3)  # Add grid
        plt.tight_layout()  # Adjust layout
        plot_path = os.path.join(comparison_dir, f"{base_dataset_name}_aggregated_convergence.png")  # Define plot path
        ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
        plt.close()  # Close plot
        return plot_path  # Return saved plot path
    except Exception:  # If plotting fails
        plt.close()  # Close plot
        return None  # Return None on failure


def plot_comparison_scatter_and_correlations(
    all_runs_data, comparison_dir, base_dataset_name, dataset_name, total_runs
):
    """
    Generate scatter plot of F1 vs features and correlation heatmap across runs.

    :param all_runs_data: List of run data dictionaries with final_f1, final_features, pop_size, and history_data.
    :param comparison_dir: Output directory for comparison plots.
    :param base_dataset_name: Sanitized dataset name for filename construction.
    :param dataset_name: Display name of the dataset for plot titles.
    :param total_runs: Total number of runs for title annotation.
    :return: List of paths to saved scatter and correlation plots.
    """

    try:
        saved = []  # List to collect paths of saved plots

        try:  # Try to create scatter plot
            final_f1_scores = [run["final_f1"] for run in all_runs_data]  # Extract final F1 scores
            final_features = [run["final_features"] for run in all_runs_data]  # Extract final feature counts
            colors_pop = [run["pop_size"] for run in all_runs_data]  # Extract population sizes for coloring

            plt.figure(figsize=(10, 7))  # Create figure
            scatter = plt.scatter(
                final_features,
                final_f1_scores,
                c=colors_pop,
                cmap="viridis",
                s=100,
                alpha=0.6,
                edgecolors="black",
                linewidth=1,
            )  # Create scatter plot
            plt.colorbar(scatter, label="Population Size")  # Add colorbar
            plt.xlabel("Final Feature Count", fontsize=12)  # Set X-axis label
            plt.ylabel("Final Best F1-Score", fontsize=12)  # Set Y-axis label
            plt.title(
                f"Best F1-Score vs Feature Count\n{dataset_name} ({total_runs} runs)", fontsize=14
            )  # Set plot title
            plt.grid(True, linestyle="--", alpha=0.3)  # Add grid
            plt.tight_layout()  # Adjust layout
            plot_path = os.path.join(
                comparison_dir, f"{base_dataset_name}_scatter_f1_vs_features.png"
            )  # Define plot path
            ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
            plt.close()  # Close plot
            saved.append(plot_path)  # Add to saved plots list
        except Exception:  # If plotting fails
            plt.close()  # Close plot

        try:  # Try to create correlation heatmap
            metrics_data = []  # List to store metrics for each run
            for run in all_runs_data:  # For each run
                history = run["history_data"]  # Get history data
                hv_history = history.get("hypervolume", [])  # Get hypervolume history
                div_history = history.get("diversity", [])  # Get diversity history

                metrics_row = {
                    "Final F1": run["final_f1"],  # Final F1 score
                    "Final Features": run["final_features"],  # Final feature count
                    "Final Hypervolume": hv_history[-1] if hv_history else np.nan,  # Final hypervolume
                    "Final Diversity": div_history[-1] if div_history else np.nan,  # Final diversity
                }  # Build metrics row
                metrics_data.append(metrics_row)  # Add to list

            df_metrics = pd.DataFrame(metrics_data)  # Create DataFrame
            df_metrics = df_metrics.dropna(axis=1, how="all")  # Drop columns with all NaN values

            if df_metrics.shape[1] >= 2:  # If at least 2 metrics available
                correlation_matrix = df_metrics.corr()  # Compute correlation matrix

                plt.figure(figsize=(8, 6))  # Create figure
                sns.heatmap(
                    correlation_matrix,
                    annot=True,
                    cmap="coolwarm",
                    center=0,
                    vmin=-1,
                    vmax=1,
                    square=True,
                    linewidths=1,
                    cbar_kws={"shrink": 0.8},
                )  # Create heatmap
                plt.title(
                    f"Metric Correlation Heatmap\n{dataset_name} ({total_runs} runs)", fontsize=14
                )  # Set plot title
                plt.tight_layout()  # Adjust layout
                plot_path = os.path.join(
                    comparison_dir, f"{base_dataset_name}_correlation_heatmap.png"
                )  # Define plot path
                ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
                plt.close()  # Close plot
                saved.append(plot_path)  # Add to saved plots list
        except Exception:  # If plotting fails
            plt.close()  # Close plot

        return saved  # Return all saved scatter and correlation plot paths
    except Exception:  # If overall scatter/correlation plotting fails
        return []  # Return empty list on failure


def plot_comparison_boxplot_by_pop(all_runs_data, comparison_dir, base_dataset_name, dataset_name, min_pop, max_pop):
    """
    Generate boxplot of F1-score distribution grouped by population size.

    :param all_runs_data: List of run data dictionaries with final_f1 and pop_size.
    :param comparison_dir: Output directory for comparison plots.
    :param base_dataset_name: Sanitized dataset name for filename construction.
    :param dataset_name: Display name of the dataset for plot titles.
    :param min_pop: Minimum population size tested.
    :param max_pop: Maximum population size tested.
    :return: Path to saved plot, or None if generation failed or only one population size tested.
    """

    try:
        if max_pop <= min_pop:  # If only one population size tested
            return None  # Nothing to compare

        pop_sizes = sorted(set(run["pop_size"] for run in all_runs_data))  # Get unique population sizes
        f1_by_pop = {}  # Dict to store F1 scores by population size

        for pop in pop_sizes:  # For each population size
            f1_by_pop[pop] = [run["final_f1"] for run in all_runs_data if run["pop_size"] == pop]  # Collect F1 scores

        plt.figure(figsize=(10, 6))  # Create figure
        box_positions = list(range(1, len(f1_by_pop) + 1))  # Create box positions
        plt.boxplot(
            list(f1_by_pop.values()),
            positions=box_positions,
            patch_artist=True,
            boxprops=dict(facecolor="#1f77b4", alpha=0.7),
        )  # Create boxplot
        plt.xticks(box_positions, [f"Pop {p}" for p in f1_by_pop.keys()], fontsize=10)  # Set X-axis tick labels
        plt.xlabel("Population Size", fontsize=12)  # Set X-axis label
        plt.ylabel("Final Best F1-Score", fontsize=12)  # Set Y-axis label
        plt.title(f"F1-Score Distribution by Population Size\n{dataset_name}", fontsize=14)  # Set plot title
        plt.grid(True, linestyle="--", alpha=0.3, axis="y")  # Add Y-axis grid
        plt.tight_layout()  # Adjust layout
        plot_path = os.path.join(comparison_dir, f"{base_dataset_name}_boxplot_f1_by_pop.png")  # Define plot path
        ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure
        plt.close()  # Close plot
        return plot_path  # Return saved plot path
    except Exception:  # If plotting fails
        plt.close()  # Close plot
        return None  # Return None on failure


def print_comparison_plots_summary(saved_plots, comparison_dir):
    """
    Print a formatted summary of all multi-run comparison plots generated.

    :param saved_plots: List of paths to all saved comparison plots.
    :param comparison_dir: Directory where plots were saved.
    :return: None
    """

    try:
        if not saved_plots:  # If no plots were saved
            return  # Nothing to report

        verbose_output(
            f"{BackgroundColors.GREEN}Generated {len(saved_plots)} multi-run comparison plots in"
            f" {BackgroundColors.CYAN}{comparison_dir}{Style.RESET_ALL}"
        )  # Notify user
        print(f"\n{BackgroundColors.GREEN}{'='*80}{Style.RESET_ALL}")  # Print top separator line
        print(f"{BackgroundColors.GREEN}Multi-Run Visualization Summary{Style.RESET_ALL}")  # Print summary header
        print(f"{BackgroundColors.GREEN}{'='*80}{Style.RESET_ALL}")  # Print middle separator line
        print(
            f"{BackgroundColors.GREEN}Total Plots Generated: {BackgroundColors.CYAN}{len(saved_plots)}{Style.RESET_ALL}"
        )  # Print plot count
        print(
            f"{BackgroundColors.GREEN}Output Directory: {BackgroundColors.CYAN}{comparison_dir}{Style.RESET_ALL}"
        )  # Print output directory
        print(f"{BackgroundColors.GREEN}{'='*80}{Style.RESET_ALL}\n")  # Print bottom separator line
    except Exception:  # If printing fails
        pass  # Silently ignore summary output failures


def generate_multi_run_comparison_plots(
    results_dict, csv_path, dataset_name, min_pop, max_pop, n_generations, cxpb, mutpb
):
    """
    Generate comprehensive multi-run comparison visualization plots.

    Creates overlay plots, distribution plots, bar charts, aggregated convergence
    plots, and optional advanced visualizations for comparing multiple GA runs.

    :param results_dict: Dict mapping pop_size to {"runs": [...], "avg_metrics": ..., "common_features": ...}
    :param csv_path: Path to the dataset CSV (used to determine output directory)
    :param dataset_name: Name of the dataset
    :param min_pop: Minimum population size tested
    :param max_pop: Maximum population size tested
    :param n_generations: Number of generations configured
    :param cxpb: Crossover probability used
    :param mutpb: Mutation probability used
    :return: List of paths to all saved comparison plots
    """

    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Generating multi-run comparison plots for"
            f" {BackgroundColors.CYAN}{dataset_name}{Style.RESET_ALL}"
        )  # Log generation start

        try:  # Attempt to generate all comparison plots
            output_dir = resolve_ga_output_dir(csv_path)  # Resolve canonical GA output directory from configuration
            comparison_dir = os.path.join(
                output_dir, "ga_run_comparisons", "multi_run_plots"
            )  # Subdirectory for comparison plots
            os.makedirs(comparison_dir, exist_ok=True)  # Ensure directory exists

            base_dataset_name = safe_filename(os.path.splitext(os.path.basename(csv_path))[0])  # Sanitized dataset name
            saved_plots = []  # type: list[str]  # List to track all saved plot paths

            all_runs_data = collect_all_runs_data(
                results_dict, min_pop, max_pop
            )  # Collect per-run history and metrics from sweep results

            if not all_runs_data:  # If no run data available
                verbose_output(
                    f"{BackgroundColors.YELLOW}No run history data available for comparison plots{Style.RESET_ALL}"
                )  # Log warning
                return []  # Return empty list

            total_runs = len(all_runs_data)  # Count total runs
            verbose_output(
                f"{BackgroundColors.GREEN}Processing {BackgroundColors.CYAN}{total_runs}{BackgroundColors.GREEN} runs"
                f" for comparison visualization{Style.RESET_ALL}"
            )  # Log run count

            overlay_path = plot_comparison_overlay_f1(
                all_runs_data, comparison_dir, base_dataset_name, dataset_name, total_runs
            )  # Generate overlay F1-score convergence plot
            if overlay_path:  # If overlay plot was saved successfully
                saved_plots.append(overlay_path)  # Add overlay plot to saved list

            saved_plots.extend(
                plot_comparison_distributions(
                    all_runs_data, comparison_dir, base_dataset_name, dataset_name, total_runs
                )
            )  # Generate and collect distribution histogram plots

            saved_plots.extend(
                plot_comparison_per_run_bars(all_runs_data, comparison_dir, base_dataset_name, dataset_name, total_runs)
            )  # Generate and collect per-run bar chart plots

            agg_path = plot_comparison_aggregated_convergence(
                all_runs_data, comparison_dir, base_dataset_name, dataset_name
            )  # Generate aggregated convergence plot
            if agg_path:  # If aggregated convergence plot was saved successfully
                saved_plots.append(agg_path)  # Add aggregated plot to saved list

            saved_plots.extend(
                plot_comparison_scatter_and_correlations(
                    all_runs_data, comparison_dir, base_dataset_name, dataset_name, total_runs
                )
            )  # Generate and collect scatter and correlation plots

            boxplot_path = plot_comparison_boxplot_by_pop(
                all_runs_data, comparison_dir, base_dataset_name, dataset_name, min_pop, max_pop
            )  # Generate boxplot by population size
            if boxplot_path:  # If boxplot was saved successfully
                saved_plots.append(boxplot_path)  # Add boxplot to saved list

            print_comparison_plots_summary(saved_plots, comparison_dir)  # Print formatted summary of generated plots

            return saved_plots  # Return list of saved plot paths

        except Exception as e:  # If any error occurs during generation
            try:  # Try to close any open plots
                plt.close("all")  # Close all plots
            except Exception:  # Ignore errors during cleanup
                pass  # Do nothing
            verbose_output(
                f"{BackgroundColors.YELLOW}Failed to generate multi-run comparison plots: {e}{Style.RESET_ALL}"
            )  # Log warning
            return []  # Return empty list
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_feature_usage_counts(results_dict: dict, min_pop: int, max_pop: int, feature_names: list) -> tuple:
    """
    Compute per-feature usage counts across all GA runs from a population sweep results dict.

    :param results_dict: Dict mapping pop_size to {"runs": [...], ...}.
    :param min_pop: Minimum population size in the sweep.
    :param max_pop: Maximum population size in the sweep.
    :param feature_names: Complete list of all feature names in the dataset.
    :return: Tuple (feature_run_counts, total_runs), with feature names mapped
        to the number of runs using them.
    """

    try:
        feature_run_counts = {
            fname: 0 for fname in (feature_names if feature_names is not None else [])
        }  # Initialize counts to zero for every dataset feature
        total_runs = 0  # Initialize counter for total valid runs processed

        for pop_size in range(min_pop, max_pop + 1):  # Iterate over all population sizes in sweep
            if pop_size not in results_dict:  # Skip population sizes with no recorded results
                continue  # Move to next population size

            runs_list = results_dict[pop_size].get("runs", [])  # Extract completed runs list for this population size

            for run_result in runs_list:  # Iterate over each individual run result
                if not run_result:  # Skip invalid or empty run results
                    continue  # Move to next run

                total_runs += 1  # Increment valid run counter

                best_features = run_result.get("best_features", [])  # Extract list of features selected in this run
                best_features_safe = (
                    best_features if best_features is not None else []
                )  # Guard against None to prevent iteration errors

                for feature in best_features_safe:  # Iterate over each feature selected in this run
                    if feature in feature_run_counts:  # Update count for a known dataset feature
                        feature_run_counts[feature] += 1  # Increment usage count for this feature
                    else:  # Handle features not present in original feature_names (defensive)
                        feature_run_counts[feature] = 1  # Initialize count for previously unseen feature

        return feature_run_counts, total_runs  # Return feature usage counts and total run count
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def plot_feature_usage_top10(
    feature_run_counts: dict, total_runs: int, comparison_dir: str, base_dataset_name: str, dataset_name: str
) -> str | None:
    """
    Generate a horizontal bar chart of the top 10 most frequently selected features.

    :param feature_run_counts: Dict mapping feature name to number of runs in which it was selected.
    :param total_runs: Total number of GA runs executed.
    :param comparison_dir: Output directory where the plot will be saved.
    :param base_dataset_name: Sanitized dataset name used for the output filename.
    :param dataset_name: Display name of the dataset for the plot title.
    :return: Path to the saved plot file, or None if generation failed.
    """

    try:
        if not feature_run_counts or total_runs == 0:  # Verify that data is available before plotting
            return None  # Return None when no data is present

        features_sorted = sorted(
            feature_run_counts, key=lambda f: feature_run_counts[f], reverse=True
        )  # Sort all features descending by usage count
        top_features = features_sorted[:10]  # Select at most 10 highest-usage features
        top_counts = [feature_run_counts[f] for f in top_features]  # Extract counts for top features
        top_pcts = [(c / total_runs) * 100 for c in top_counts]  # Compute usage percentage for each top feature

        fig_height = max(6, len(top_features) * 0.6)  # Compute dynamic figure height based on feature count
        fig, ax = plt.subplots(figsize=(14, fig_height))  # Create figure with dynamic height

        y_pos = list(range(len(top_features)))  # Generate y-axis positions for bars
        bars = ax.barh(
            y_pos, top_pcts, color="#1f77b4", alpha=0.85, edgecolor="black", linewidth=0.5
        )  # Draw horizontal bars

        ax.set_yticks(y_pos)  # Set y-axis tick positions
        ax.set_yticklabels(top_features, fontsize=10)  # Set feature names as y-axis labels
        ax.invert_yaxis()  # Invert so highest usage appears at the top

        for bar, count, pct in zip(bars, top_counts, top_pcts):  # Annotate each bar with percentage and count labels
            ax.text(
                bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.2f}% ({count}/{total_runs})",
                va="center",
                ha="left",
                fontsize=9,
            )  # Place label just right of bar tip

        ax.set_xlabel("Percentage of Runs Using Feature (%)", fontsize=12)  # Set X-axis label
        ax.set_ylabel("Feature", fontsize=12)  # Set Y-axis label
        ax.set_title(
            f"Top 10 Most Frequently Selected Features\n{dataset_name} ({total_runs} runs)", fontsize=14
        )  # Set plot title
        ax.set_xlim(0, 115)  # Extend X limit to leave space for bar labels
        ax.grid(True, linestyle="--", alpha=0.3, axis="x")  # Add X-axis grid lines

        plt.tight_layout()  # Adjust layout to prevent clipping

        plot_path = os.path.join(
            comparison_dir, f"{base_dataset_name}_feature_usage_top10.png"
        )  # Construct full output path
        ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure at minimum 4K resolution
        plt.close()  # Close figure to free memory

        return plot_path  # Return path to saved plot
    except Exception:  # If plotting fails do not abort the pipeline
        plt.close()  # Close any open figure to prevent memory leak
        return None  # Return None on failure


def plot_feature_usage_used_only(
    feature_run_counts: dict, total_runs: int, comparison_dir: str, base_dataset_name: str, dataset_name: str
) -> str | None:
    """
    Generate a horizontal bar chart of all features selected in at least one GA run.

    :param feature_run_counts: Dict mapping feature name to number of runs in which it was selected.
    :param total_runs: Total number of GA runs executed.
    :param comparison_dir: Output directory where the plot will be saved.
    :param base_dataset_name: Sanitized dataset name used for the output filename.
    :param dataset_name: Display name of the dataset for the plot title.
    :return: Path to the saved plot file, or None if generation failed.
    """

    try:
        if not feature_run_counts or total_runs == 0:  # Verify that data is available before plotting
            return None  # Return None when no data is present

        used_features = {f: c for f, c in feature_run_counts.items() if c > 0}  # Filter to features used at least once

        if not used_features:  # Verify that at least one feature was used across runs
            return None  # Return None when no features were used

        features_sorted = sorted(
            used_features, key=lambda f: used_features[f], reverse=True
        )  # Sort used features descending by usage count
        counts_sorted = [used_features[f] for f in features_sorted]  # Extract counts in sorted order
        pcts_sorted = [(c / total_runs) * 100 for c in counts_sorted]  # Compute usage percentages in sorted order

        fig_height = max(6, len(features_sorted) * 0.35)  # Compute dynamic figure height based on feature count
        fig, ax = plt.subplots(figsize=(14, fig_height))  # Create figure with dynamic height

        y_pos = list(range(len(features_sorted)))  # Generate y-axis positions for bars
        bars = ax.barh(
            y_pos, pcts_sorted, color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.5
        )  # Draw horizontal bars

        ax.set_yticks(y_pos)  # Set y-axis tick positions
        ax.set_yticklabels(
            features_sorted, fontsize=max(5, min(10, int(200 / max(len(features_sorted), 1))))
        )  # Set feature name labels with size adaptive to count
        ax.invert_yaxis()  # Invert so highest usage appears at the top

        for bar, count, pct in zip(
            bars, counts_sorted, pcts_sorted
        ):  # Annotate each bar with percentage and count labels
            ax.text(
                bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.2f}% ({count}/{total_runs})",
                va="center",
                ha="left",
                fontsize=max(5, min(9, int(180 / max(len(features_sorted), 1)))),
            )  # Place label just right of bar tip with adaptive font size

        ax.set_xlabel("Percentage of Runs Using Feature (%)", fontsize=12)  # Set X-axis label
        ax.set_ylabel("Feature", fontsize=12)  # Set Y-axis label
        ax.set_title(
            f"Feature Usage Across Runs (Used At Least Once)\n{dataset_name} ({total_runs} runs)", fontsize=14
        )  # Set plot title
        ax.set_xlim(0, 115)  # Extend X limit to leave space for bar labels
        ax.grid(True, linestyle="--", alpha=0.3, axis="x")  # Add X-axis grid lines

        plt.tight_layout()  # Adjust layout to prevent clipping

        plot_path = os.path.join(
            comparison_dir, f"{base_dataset_name}_feature_usage_used_only.png"
        )  # Construct full output path
        ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure at minimum 4K resolution
        plt.close()  # Close figure to free memory

        return plot_path  # Return path to saved plot
    except Exception:  # If plotting fails do not abort the pipeline
        plt.close()  # Close any open figure to prevent memory leak
        return None  # Return None on failure


def plot_feature_usage_all_features(
    feature_run_counts: dict,
    total_runs: int,
    feature_names: list,
    comparison_dir: str,
    base_dataset_name: str,
    dataset_name: str,
) -> str | None:
    """
    Generate a horizontal bar chart of all dataset features including those never selected.

    :param feature_run_counts: Dict mapping feature name to number of runs in which it was selected.
    :param total_runs: Total number of GA runs executed.
    :param feature_names: Complete list of all feature names in the dataset.
    :param comparison_dir: Output directory where the plot will be saved.
    :param base_dataset_name: Sanitized dataset name used for the output filename.
    :param dataset_name: Display name of the dataset for the plot title.
    :return: Path to the saved plot file, or None if generation failed.
    """

    try:
        if (
            feature_names is None or len(feature_names) == 0 or total_runs == 0
        ):  # Verify that feature names and runs are available
            return None  # Return None when required data is missing

        all_counts = {
            f: feature_run_counts.get(f, 0) for f in feature_names
        }  # Build counts dict ensuring every dataset feature is present

        features_sorted = sorted(
            all_counts, key=lambda f: all_counts[f], reverse=True
        )  # Sort all features descending by usage count
        counts_sorted = [all_counts[f] for f in features_sorted]  # Extract counts in sorted order
        pcts_sorted = [(c / total_runs) * 100 for c in counts_sorted]  # Compute usage percentages in sorted order

        fig_height = max(6, len(features_sorted) * 0.35)  # Compute dynamic figure height based on feature count
        fig, ax = plt.subplots(figsize=(14, fig_height))  # Create figure with dynamic height

        bar_colors = [
            "#d62728" if c == 0 else "#1f77b4" for c in counts_sorted
        ]  # Assign red to unused features and blue to used features
        y_pos = list(range(len(features_sorted)))  # Generate y-axis positions for bars
        bars = ax.barh(
            y_pos, pcts_sorted, color=bar_colors, alpha=0.85, edgecolor="black", linewidth=0.5
        )  # Draw horizontal bars with per-bar colors

        ax.set_yticks(y_pos)  # Set y-axis tick positions
        ax.set_yticklabels(
            features_sorted, fontsize=max(5, min(10, int(200 / max(len(features_sorted), 1))))
        )  # Set feature name labels with size adaptive to count
        ax.invert_yaxis()  # Invert so highest usage appears at the top

        for bar, count, pct in zip(
            bars, counts_sorted, pcts_sorted
        ):  # Annotate each bar with percentage and count labels
            ax.text(
                bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.2f}% ({count}/{total_runs})",
                va="center",
                ha="left",
                fontsize=max(5, min(9, int(180 / max(len(features_sorted), 1)))),
            )  # Place label just right of bar tip with adaptive font size

        ax.set_xlabel("Percentage of Runs Using Feature (%)", fontsize=12)  # Set X-axis label
        ax.set_ylabel("Feature", fontsize=12)  # Set Y-axis label
        ax.set_title(
            f"Feature Usage Across Runs (All Features)\n{dataset_name} ({total_runs} runs)", fontsize=14
        )  # Set plot title
        ax.set_xlim(0, 115)  # Extend X limit to leave space for bar labels
        ax.grid(True, linestyle="--", alpha=0.3, axis="x")  # Add X-axis grid lines

        plt.tight_layout()  # Adjust layout to prevent clipping

        plot_path = os.path.join(
            comparison_dir, f"{base_dataset_name}_feature_usage_all_features.png"
        )  # Construct full output path
        ensure_figure_min_4k_and_save(fig=plt.gcf(), path=plot_path, dpi=300)  # Save figure at minimum 4K resolution
        plt.close()  # Close figure to free memory

        return plot_path  # Return path to saved plot
    except Exception:  # If plotting fails do not abort the pipeline
        plt.close()  # Close any open figure to prevent memory leak
        return None  # Return None on failure


def generate_feature_usage_charts(
    results_dict: dict, csv_path: str, dataset_name: str, min_pop: int, max_pop: int, feature_names: list
) -> list:
    """
    Generate all three feature usage frequency horizontal bar charts for a completed GA sweep.

    :param results_dict: Dict mapping pop_size to {"runs": [...], ...}.
    :param csv_path: Path to the dataset CSV used to resolve the output directory.
    :param dataset_name: Display name of the dataset for plot titles.
    :param min_pop: Minimum population size in the sweep.
    :param max_pop: Maximum population size in the sweep.
    :param feature_names: Complete list of all feature names in the dataset.
    :return: List of paths to all saved feature usage plot files.
    """

    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Generating feature usage charts for"
            f" {BackgroundColors.CYAN}{dataset_name}{Style.RESET_ALL}"
        )  # Log generation start

        try:  # Attempt to generate all feature usage charts
            output_dir = resolve_ga_output_dir(csv_path)  # Resolve canonical GA output directory from configuration
            comparison_dir = os.path.join(
                output_dir, "ga_run_comparisons", "multi_run_plots"
            )  # Reuse the same directory as other multi-run plots
            os.makedirs(comparison_dir, exist_ok=True)  # Ensure directory exists

            base_dataset_name = safe_filename(
                os.path.splitext(os.path.basename(csv_path))[0]
            )  # Sanitized dataset name for filenames
            saved_plots = []  # List to track all saved feature usage plot paths

            feature_run_counts, total_runs = compute_feature_usage_counts(
                results_dict, min_pop, max_pop, feature_names
            )  # Compute per-feature usage counts across all runs

            if total_runs == 0:  # Verify that at least one run completed before plotting
                verbose_output(
                    f"{BackgroundColors.YELLOW}No runs found for feature usage charts{Style.RESET_ALL}"
                )  # Log warning when no runs are available
                return []  # Return empty list when no data is available

            top10_path = plot_feature_usage_top10(
                feature_run_counts, total_runs, comparison_dir, base_dataset_name, dataset_name
            )  # Generate top-10 usage chart
            if top10_path:  # Verify plot was saved successfully
                saved_plots.append(top10_path)  # Add top-10 plot path to saved list

            used_only_path = plot_feature_usage_used_only(
                feature_run_counts, total_runs, comparison_dir, base_dataset_name, dataset_name
            )  # Generate used-only usage chart
            if used_only_path:  # Verify plot was saved successfully
                saved_plots.append(used_only_path)  # Add used-only plot path to saved list

            all_features_path = plot_feature_usage_all_features(
                feature_run_counts, total_runs, feature_names, comparison_dir, base_dataset_name, dataset_name
            )  # Generate all-features usage chart
            if all_features_path:  # Verify plot was saved successfully
                saved_plots.append(all_features_path)  # Add all-features plot path to saved list

            verbose_output(
                f"{BackgroundColors.GREEN}Saved {BackgroundColors.CYAN}{len(saved_plots)}{BackgroundColors.GREEN}"
                f" feature usage chart(s) to {BackgroundColors.CYAN}{comparison_dir}{Style.RESET_ALL}"
            )  # Log success with count and directory

            return saved_plots  # Return list of saved plot paths

        except Exception as e:  # If any error occurs during plot generation
            try:  # Try to close any open plots
                plt.close("all")  # Close all open figures
            except Exception:  # Ignore cleanup errors
                pass  # Do nothing
            verbose_output(
                f"{BackgroundColors.YELLOW}Failed to generate feature usage charts: {e}{Style.RESET_ALL}"
            )  # Log warning but do not abort pipeline
            return []  # Return empty list on failure
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def print_metrics(metrics, *, num_features):
    """
    Print performance metrics including multi-objective fitness values.

    :param metrics: Winning run CV and test metrics, optionally followed by elapsed seconds.
    :param num_features: Number of selected features in the winning mask.
    :return: None
    """

    try:
        if not metrics:  # If metrics is None or empty
            return  # Do nothing

        cv_acc, cv_prec, cv_rec, cv_f1, cv_fpr, cv_fnr, test_acc, test_prec, test_rec, test_f1, test_fpr, test_fnr = (
            metrics[:12] if len(metrics) >= 12 else metrics
        )  # Unpack first 12 metrics (backward compatible)
        print(
            f"\n{BackgroundColors.GREEN}CV Performance Metrics for the Random Forest Classifier using the best feature"
            f" subset ({int(num_features)} features):{Style.RESET_ALL}"
        )
        print(
            f"   {BackgroundColors.GREEN}Accuracy: {BackgroundColors.CYAN}{cv_acc}{Style.RESET_ALL}"
        )  # Output full-precision CV accuracy
        print(
            f"   {BackgroundColors.GREEN}Precision: {BackgroundColors.CYAN}{cv_prec}{Style.RESET_ALL}"
        )  # Output full-precision CV precision
        print(
            f"   {BackgroundColors.GREEN}Recall: {BackgroundColors.CYAN}{cv_rec}{Style.RESET_ALL}"
        )  # Output full-precision CV recall
        print(
            f"   {BackgroundColors.GREEN}F1-Score: {BackgroundColors.CYAN}{cv_f1}{Style.RESET_ALL}"
        )  # Output full-precision CV F1 score
        print(
            f"   {BackgroundColors.GREEN}False Positive Rate (FPR): {BackgroundColors.CYAN}{cv_fpr}{Style.RESET_ALL}"
        )  # Output full-precision CV false positive rate
        print(
            f"   {BackgroundColors.GREEN}False Negative Rate (FNR): {BackgroundColors.CYAN}{cv_fnr}{Style.RESET_ALL}"
        )  # Output full-precision CV false negative rate
        print(
            f"\n{BackgroundColors.GREEN}Test Performance Metrics for the Random Forest Classifier using the best"
            f" feature subset ({int(num_features)} features):{Style.RESET_ALL}"
        )
        print(
            f"   {BackgroundColors.GREEN}Accuracy: {BackgroundColors.CYAN}{test_acc}{Style.RESET_ALL}"
        )  # Output full-precision test accuracy
        print(
            f"   {BackgroundColors.GREEN}Precision: {BackgroundColors.CYAN}{test_prec}{Style.RESET_ALL}"
        )  # Output full-precision test precision
        print(
            f"   {BackgroundColors.GREEN}Recall: {BackgroundColors.CYAN}{test_rec}{Style.RESET_ALL}"
        )  # Output full-precision test recall
        print(
            f"   {BackgroundColors.GREEN}F1-Score: {BackgroundColors.CYAN}{test_f1}{Style.RESET_ALL}"
        )  # Output full-precision test F1 score
        print(
            f"   {BackgroundColors.GREEN}False Positive Rate (FPR): {BackgroundColors.CYAN}{test_fpr}{Style.RESET_ALL}"
        )  # Output full-precision test false positive rate
        print(
            f"   {BackgroundColors.GREEN}False Negative Rate (FNR): {BackgroundColors.CYAN}{test_fnr}{Style.RESET_ALL}"
        )  # Output full-precision test false negative rate
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def compute_union_features_across_runs(runs_list):
    """
    Compute the sorted union of feature names selected across multiple GA runs.

    This function centralizes the previously inlined logic that built a set of
    ``best_features`` from each run and returned a sorted list. It preserves
    the original behavior of swallowing exceptions and returning an empty
    list on error so callers do not need to handle failures.

    :param runs_list: Iterable of per-run dictionaries which may contain the
                      key "best_features" mapping to a list of feature names.
    :return: Sorted list of unique feature names present in any run, or an
             empty list if input is falsy or an error occurs.
    """

    try:
        union_feats_local = []  # Default empty result if nothing to process
        if runs_list:  # Only attempt work when runs_list is truthy
            union_set = set()  # type: set[str]  # Collect unique feature names
            for r in runs_list:  # Iterate every run dict in the provided list
                union_set.update(
                    r.get("best_features", []) or []
                )  # Add features from this run to the set, using empty list if key is missing or falsy
            union_feats_local = sorted(list(union_set))  # Produce a stable, sorted list
        return union_feats_local  # Return the computed union list
    except Exception:
        return []


def parse_rfe_ranking_from_json(json_path):
    """
    Attempt to parse RFE rankings from a JSON summary file.

    :param json_path: Path to the RFE_Summary.json file.
    :return: Dictionary of feature names to RFE rankings, or None if parsing failed or file does not exist.
    """

    try:
        if not verify_filepath_exists(json_path):  # If JSON summary does not exist
            return None  # Signal that JSON was not available

        try:  # Attempt to parse JSON
            with open(json_path, "r", encoding="utf-8") as jf:  # Open JSON file
                data = json.load(jf)  # Load JSON content
            if isinstance(data, dict):  # Ensure data is a dictionary
                if "rfe_ranking" in data and isinstance(data["rfe_ranking"], dict):  # Rfe_ranking key
                    return data["rfe_ranking"]  # Use provided ranking
                if (
                    "per_run" in data and isinstance(data["per_run"], list) and len(data["per_run"]) > 0
                ):  # Per_run list exists
                    first = data["per_run"][0]  # First run entry
                    if (
                        isinstance(first, dict) and "ranking" in first and isinstance(first["ranking"], dict)
                    ):  # Ranking dict
                        return first["ranking"]  # Use ranking
        except Exception as e:  # If parsing JSON fails
            print(
                f"{BackgroundColors.YELLOW}Failed to parse RFE JSON summary: {str(e)}. Skipping RFE ranking"
                f" extraction.{Style.RESET_ALL}"
            )  # Warn user
            return {}  # Return empty dict to signal attempted but failed

        return {}  # File existed but no ranking found
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def parse_rfe_ranking_from_csv(csv_path_runs):
    """
    Attempt to parse RFE rankings from a CSV runs summary file.

    :param csv_path_runs: Path to the RFE_Runs_Summary.csv file.
    :return: Dictionary of feature names to RFE rankings, or None if parsing failed or file does not exist.
    """

    try:
        if not verify_filepath_exists(csv_path_runs):  # If CSV summary does not exist
            return None  # Signal that CSV was not available

        try:  # Attempt to parse CSV
            with open(csv_path_runs, "r", encoding="utf-8") as cf:  # Open CSV file
                reader = csv.DictReader(cf)  # Use DictReader to parse headered CSV
                for row in reader:  # Iterate rows
                    for key, val in row.items():  # For each column value
                        if val and isinstance(val, str) and val.strip().startswith("{"):  # Looks like JSON
                            try:  # Try parse JSON string
                                parsed = json.loads(val)  # Parse JSON string
                                if isinstance(parsed, dict) and all(
                                    isinstance(k, str) for k in parsed.keys()
                                ):  # Likely ranking
                                    return parsed  # Return parsed dict as ranking
                            except Exception:  # Ignore parse errors and continue
                                pass  # Do nothing
        except Exception as e:  # If reading CSV fails
            print(
                f"{BackgroundColors.YELLOW}Failed to parse RFE CSV summary: {str(e)}. Skipping RFE ranking"
                f" extraction.{Style.RESET_ALL}"
            )  # Warn user

        return None  # CSV existed but no ranking found
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def parse_rfe_ranking_from_txt(legacy_txt):
    """
    Attempt to parse RFE rankings from a legacy plain-text results file.

    :param legacy_txt: Path to the legacy RFE TXT file.
    :return: Dictionary of feature names to RFE rankings (may be empty on parse failure).
    """

    try:
        rfe_ranking = {}  # Initialize empty ranking dictionary

        try:  # Attempt to parse TXT file
            with open(legacy_txt, "r", encoding="utf-8") as f:  # Open legacy TXT
                lines = f.readlines()  # Read lines
            for line in lines:  # Iterate lines
                line = line.strip()  # Strip whitespace
                if not line:  # Skip empty lines
                    continue  # Continue
                m = re.match(r"^\s*(\d+)\.?\s+(.+?)\s*$", line)  # Try numeric prefix
                if m:  # If matched numbered list
                    rank = int(m.group(1))  # Get rank number
                    feat = m.group(2).strip()  # Get feature name
                    rfe_ranking[feat] = rank  # Store ranking
        except Exception as e:  # If parsing fails
            print(
                f"{BackgroundColors.YELLOW}Failed to parse legacy RFE TXT: {str(e)}. Returning empty"
                f" ranking.{Style.RESET_ALL}"
            )  # Notify user

        return rfe_ranking  # Return the RFE rankings dictionary
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def extract_rfe_ranking(csv_path):
    """
    Extract RFE rankings from the RFE results file.

    :param csv_path: Path to the original CSV file for saving outputs.
    :return: Dictionary of feature names and their RFE rankings.
    """

    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Extracting RFE rankings from results file.{Style.RESET_ALL}"
        )  # Output the verbose message

        rfe_ranking = {}  # type: dict[str, Any]  # Store feature names and their RFE rankings
        dir_path = os.path.dirname(csv_path)  # Directory that contains dataset
        rfe_export_cfg = CONFIG.get("rfe", {}).get("export", {})
        rfe_results_dir_raw = rfe_export_cfg.get("results_dir") or os.path.join("Feature_Analysis", "RFE")
        if os.path.isabs(rfe_results_dir_raw):
            resolved_rfe_dir = os.path.abspath(os.path.expanduser(rfe_results_dir_raw))
        else:
            resolved_rfe_dir = os.path.abspath(os.path.expanduser(os.path.join(dir_path or ".", rfe_results_dir_raw)))
        json_path = os.path.join(resolved_rfe_dir, "RFE_Summary.json")  # Path to new JSON summary
        csv_path_runs = os.path.join(resolved_rfe_dir, "RFE_Runs_Summary.csv")  # Path to runs summary CSV
        legacy_txt = os.path.join(
            resolved_rfe_dir, "RFE_results_RandomForestClassifier.txt"
        )  # Legacy TXT path (fallback)

        json_result = parse_rfe_ranking_from_json(json_path)  # Attempt to extract ranking from JSON summary
        if json_result is not None:  # If JSON parsing returned a result (even empty dict means file was found)
            return json_result  # Return ranking extracted from JSON

        csv_result = parse_rfe_ranking_from_csv(csv_path_runs)  # Attempt to extract ranking from CSV summary
        if csv_result is not None:  # If CSV parsing returned a result
            return csv_result  # Return ranking extracted from CSV

        if not verify_filepath_exists(legacy_txt):  # If no legacy file either
            print(
                f"{BackgroundColors.YELLOW}RFE results not found (tried JSON/CSV/TXT). Skipping RFE ranking"
                f" extraction.{Style.RESET_ALL}"
            )  # Notify user
            return rfe_ranking  # Return empty dictionary

        return parse_rfe_ranking_from_txt(legacy_txt)  # Parse and return ranking from legacy TXT file
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def extract_elapsed_from_metrics(metrics, index=6):
    """
    Safely extract an elapsed-time value from a metrics tuple.

    :param metrics: Metrics tuple (acc, prec, rec, f1, fpr, fnr, elapsed) or None
    :param index: Index within the tuple where elapsed time is expected (default 6)
    :return: elapsed value (float) if available, otherwise None
    """

    try:
        if not metrics:  # If metrics is None or falsy
            return None  # Return None
        try:  # Try to extract elapsed time
            if isinstance(metrics, (list, tuple)) and len(metrics) > index:  # Verify index is valid
                return metrics[index]  # Return elapsed time
        except Exception:  # On any error
            pass  # Ignore errors

        return None  # Return None if extraction fails
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_base_row(
    csv_path,
    best_pop_size,
    n_generations,
    n_train,
    n_test,
    test_frac,
    rfe_ranking,
    elapsed_time_s=None,
    cxpb=None,
    mutpb=None,
):
    """
    Build the base dictionary row used for the consolidated GA CSV output.

    :param csv_path: Path to the original dataset CSV.
    :param best_pop_size: Population size that produced the best result.
    :param n_generations: Number of generations used in the GA.
    :param n_train: Number of training samples.
    :param n_test: Number of testing samples.
    :param test_frac: Train/test fraction.
    :param rfe_ranking: Dictionary with RFE rankings (will be JSON-encoded).
    :param elapsed_time_s: Elapsed seconds for best-model training (optional).
    :param cxpb: Crossover probability used in the GA (optional).
    :param mutpb: Mutation probability used in the GA (optional).
    :return: Dictionary representing the base row for CSV output.
    """

    try:
        return {  # Base row for CSV
            "dataset": os.path.splitext(os.path.basename(csv_path))[0],  # Dataset name
            "dataset_path": csv_path,  # Dataset path
            "run_index": "best",  # Indicates best run
            "population_size": best_pop_size,  # Population size
            "n_generations": n_generations,  # Number of generations
            "cxpb": cxpb,  # Crossover probability used in GA
            "mutpb": mutpb,  # Mutation probability used in GA
            "n_train": n_train,  # Number of training samples
            "n_test": n_test,  # Number of testing samples
            "train_test_ratio": test_frac,  # Train/test fraction
            "elapsed_time_s": (
                int(round(elapsed_time_s)) if elapsed_time_s is not None else None
            ),  # Elapsed seconds for best-model training
            "rfe_ranking": json.dumps(rfe_ranking, ensure_ascii=False),  # RFE ranking as JSON string
        }
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def truncate_value(value):
    """
    Format a numeric value to 4 decimal places, or return None if not possible.

    :param value: Numeric value
    :return: Formatted string or None
    """

    try:
        return numeric_formatting.truncate_value(value)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def normalize_elapsed_column_df(df):
    """
    Normalize elapsed time column name to "elapsed_time_s" if the legacy
    "elapsed_time" column is present.

    :param df: pandas DataFrame
    :return: DataFrame with "elapsed_time_s" column
    """

    try:
        if (
            "elapsed_time" in df.columns and "elapsed_time_s" not in df.columns
        ):  # If legacy column present and new column missing
            df["elapsed_time_s"] = df["elapsed_time"]  # Copy legacy elapsed_time into the new elapsed_time_s column
            df.drop(
                columns=["elapsed_time"], inplace=True
            )  # Remove the legacy elapsed_time column to avoid duplication
        return df  # Return DataFrame with normalized elapsed time column
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_existing_results(csv_out):
    """
    Load an existing consolidated CSV if present, returning an empty
    DataFrame on error or when file is missing.

    :param csv_out: path to consolidated CSV
    :return: pandas.DataFrame
    """

    try:
        if verify_filepath_exists(csv_out):  # If the consolidated CSV exists
            try:  # Try to read the file into a DataFrame
                df = pd.read_csv(csv_out, dtype=object)  # Read CSV preserving types as object
                df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names
                return df  # Return the DataFrame
            except Exception:  # On any read error
                return pd.DataFrame()  # Return empty DataFrame as a fallback
        return pd.DataFrame()  # File not present — return empty DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def merge_replace_existing(df_existing, df_new):
    """
    Merge "df_new" into "df_existing" using replace-by-"dataset_path"
    semantics: any existing rows whose "dataset_path" appears in "df_new"
    are removed before appending "df_new".

    :param df_existing: existing DataFrame (may be empty)
    :param df_new: incoming DataFrame with new rows
    :return: merged DataFrame
    """

    try:
        if (
            not df_existing.empty and "dataset_path" in df_new.columns
        ):  # If existing rows present and incoming rows include dataset_path
            new_paths = df_new["dataset_path"].unique().tolist()  # Compute unique dataset paths from incoming rows
            df_existing = df_existing[
                ~df_existing["dataset_path"].isin(new_paths)
            ]  # Remove any existing rows that match those paths
        df_combined = pd.concat(
            [df_existing, df_new], ignore_index=True, sort=False
        )  # Concatenate remaining existing rows with new rows
        return df_combined  # Return the merged DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def get_hardware_specifications():
    """
    Returns system specs: real CPU model (Windows/Linux/macOS), physical cores,
    RAM in GB, and OS name/version.

    :return: Dictionary with keys: cpu_model, cores, ram_gb, os
    """

    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Fetching system specifications...{Style.RESET_ALL}"
        )  # Output the verbose message

        return run_metadata.get_hardware_specifications(psutil, platform, subprocess, optional_psutil=True)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def populate_hardware_column(df, column_name="hardware"):
    """
    Populate "df[column_name]" with a readable hardware description built from
    "get_hardware_specifications()". On failure the column will be set to None.

    :param df: pandas.DataFrame to modify in-place
    :param column_name: Name of the column to set (default: "hardware")
    :return: The modified DataFrame
    """

    try:
        return run_metadata.annotate_hardware(
            df,
            column=column_name,
            specifications_provider=get_hardware_specifications,
        )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def ensure_expected_columns(df_combined, columns):
    """
    Ensure the expected columns exist on the combined DataFrame; add
    missing columns with None values.

    :param df_combined: pandas.DataFrame
    :param columns: list of expected column names
    :return: DataFrame with ensured columns
    """

    try:
        for column in columns:  # Iterate over expected column names
            if column not in df_combined.columns:  # If the column is missing from the DataFrame
                df_combined[column] = None  # Add the missing column and fill with None
        return df_combined  # Return DataFrame with ensured columns
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def run_index_sort(val):
    """
    Convert run_index values into sortable numeric keys where "best"
    sorts before numeric indices.

    :param val: run_index value (string or numeric)
    :return: numeric sort key
    """

    try:
        try:  # Try to normalize and parse the run index
            s = str(val).strip()  # Convert the value to string and strip whitespace
            if s.lower() == "best":  # If value is the literal "best"
                return -1  # Force "best" to sort before numeric indices
            return int(float(s))  # Convert numeric-like strings to integer for sorting
        except Exception:  # On any parsing error
            return 10**9  # Use a very large number to push malformed values to the end
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def sort_run_index_first(df_combined):
    """
    Sort by "dataset", "dataset_path" and a numeric-coded "run_index"
    where the string "best" is forced to come before numeric runs.

    :param df_combined: pandas.DataFrame
    :return: sorted DataFrame
    """

    try:
        df_combined["run_index_sort"] = df_combined["run_index"].apply(
            run_index_sort
        )  # Create temporary numeric sort key
        df_combined.sort_values(
            by=["dataset", "dataset_path", "run_index_sort"], inplace=True, ascending=[True, True, True]
        )  # Sort by dataset, path, then run order
        df_combined.drop(columns=["run_index_sort"], inplace=True)  # Remove temporary sort key column
        return df_combined  # Return the sorted DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def merge_and_sort_with_existing_csv(df_new, csv_out, results_cols):
    """
    Merge new result rows with an existing CSV file (if present) and sort by timestamp.

    If "csv_out" exists, reads it, ensures all expected columns are present,
    concatenates with "df_new", and sorts by timestamp (newest first).
    If no existing file, returns "df_new" unchanged.

    :param df_new: DataFrame of new result rows to append.
    :param csv_out: Path to the existing (or target) CSV file.
    :param results_cols: List of expected column names for ordering and completeness.
    :return: DataFrame with merged and sorted rows.
    """

    try:
        if verify_filepath_exists(
            csv_out
        ):  # If the consolidated CSV already exists, we need to merge with existing data
            df_existing = pd.read_csv(csv_out, dtype=str)  # Read existing CSV as strings to avoid type issues
            _, hardware_column = run_metadata.result_hardware_header(results_cols or list(df_new.columns), "hardware")
            df_existing = run_metadata.align_hardware_column(df_existing, hardware_column)
            # Use the file modification time when an existing CSV lacks a timestamp.
            if "timestamp" not in df_existing.columns:
                print(
                    f"{BackgroundColors.YELLOW}Warning: Existing CSV missing 'timestamp' column. Adding default"
                    f" timestamps.{Style.RESET_ALL}"
                )  # Warn user about missing timestamp
                mtime = os.path.getmtime(csv_out)  # Get file modification time
                back_ts = datetime.datetime.fromtimestamp(mtime).strftime(
                    "%Y-%m-%d_%H_%M_%S"
                )  # Format timestamp based on file modification time
                df_existing["timestamp"] = back_ts  # Add the timestamp column with the default value
            # Add missing result columns before concatenating rows.
            for c in results_cols or []:
                if c not in df_existing.columns:  # If an expected column is missing
                    df_existing[c] = None  # Add the missing column with None values
            df_combined = pd.concat(
                [df_existing[results_cols or []], df_new], ignore_index=True, sort=False
            )  # Combine existing and new DataFrames, ensuring column order
            try:  # Try to sort by timestamp if the column exists and is properly formatted
                df_combined["timestamp_dt"] = pd.to_datetime(
                    df_combined["timestamp"], format="%Y-%m-%d_%H_%M_%S", errors="coerce"
                )  # Parse timestamp into datetime, coercing errors to NaT
                df_combined = cast(Any, df_combined).sort_values(
                    by="timestamp_dt", ascending=False
                )  # Sort by the parsed datetime column in descending order (newest first)
                df_combined = df_combined.drop(
                    columns=["timestamp_dt"]
                )  # Remove the temporary datetime column after sorting
            except (
                Exception
            ):  # If sorting by timestamp fails (e.g., due to parsing issues), fall back to sorting by timestamp string
                df_combined = cast(Any, df_combined).sort_values(
                    by="timestamp", ascending=False
                )  # Sort by timestamp as a string (may not be perfectly chronological if formatting is inconsistent)
            return df_combined.reset_index(drop=True)  # Reset index after sorting and return
        return df_new  # No existing CSV, use the new DataFrame directly
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def write_consolidated_csv(rows, output_dir):
    """
    Write the consolidated GA results rows to a CSV file inside "output_dir".

    :param rows: List of dictionaries representing rows.
    :param output_dir: Directory where "Genetic_Algorithm_Results.csv" will be saved.
    :return: None
    """

    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Writing consolidated Genetic Algorithm results CSV.{Style.RESET_ALL}"
        )  # Output the verbose message

        with csv_write_lock:  # Thread-safe CSV write operation
            try:  # Try to write the consolidated CSV
                os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

                df_new = pd.DataFrame(rows)  # Create DataFrame from provided rows

                df_new = normalize_elapsed_column_df(
                    df_new
                )  # Normalize legacy elapsed_time to elapsed_time_s in new rows

                results_cols = CONFIG.get("genetic_algorithm", {}).get("export", {}).get("results_csv_columns")
                results_filename = CONFIG.get("genetic_algorithm", {}).get("export", {}).get("results_filename")
                if not isinstance(results_filename, str) or not results_filename:
                    raise ValueError(
                        "genetic_algorithm.export.results_filename must be set and non-empty in configuration"
                    )
                if not results_filename.lower().endswith('.csv'):
                    raise ValueError("genetic_algorithm.export.results_filename must end with .csv")
                csv_out = os.path.join(output_dir, results_filename)  # Build path for consolidated CSV

                results_cols, hardware_column = run_metadata.result_hardware_header(
                    results_cols or list(df_new.columns),
                    "hardware",
                )
                df_new = run_metadata.align_hardware_column(df_new, hardware_column)
                df_new = populate_hardware_column(df_new, column_name=hardware_column)
                df_out = merge_and_sort_with_existing_csv(df_new, csv_out, results_cols)  # Preserve historical hardware

                df_out = ensure_expected_columns(
                    df_out, results_cols or []
                )  # Add any missing expected columns with None values

                df_out = df_out.loc[:, results_cols or list(df_out.columns)]  # Reorder columns into the canonical order

                for col in df_out.columns:  # Iterate over all columns
                    col_l = col.lower()  # Lowercase column name for case-insensitive verification
                    if (
                        "time" in col_l or "elapsed" in col_l or col in ("hardware", "timestamp")
                    ):  # Skip time-related and special columns
                        df_out[col] = cast(pd.Series, df_out[col]).apply(
                            lambda v: int(v) if pd.notnull(v) and str(v).isdigit() else v
                        )  # Convert time-related columns to int if possible
                    if any(
                        m in col_l for m in ("accuracy", "precision", "recall", "f1", "fpr", "fnr", "auc", "roc")
                    ):  # Verify if column holds a classification metric that must preserve full precision
                        continue  # Preserve full-precision classification metric column without truncation

                generate_csv_and_image(
                    cast(pd.DataFrame, df_out), csv_out, is_visualizable=True
                )  # Persist consolidated CSV and generate PNG image
                print(
                    f"\n{BackgroundColors.GREEN}Genetic Algorithm consolidated results saved to"
                    f" {BackgroundColors.CYAN}{csv_out}{Style.RESET_ALL}"
                )  # Notify user of success
            except Exception as e:  # On any error during the write process
                print(
                    f"{BackgroundColors.RED}Failed to write consolidated GA CSV: {str(e)}{Style.RESET_ALL}"
                )  # Print failure message with exception
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def determine_best_features_and_ranking(best_ind, feature_names, csv_path):
    """
    Determine the selected feature names for a binary GA individual and
    extract RFE rankings from existing results.

    :param best_ind: Sequence (list/array) representing the GA individual (0/1 mask).
    :param feature_names: List of feature names aligned with "best_ind".
    :param csv_path: Path to the dataset CSV (used to locate RFE summary files).
    :return: Tuple "(best_feats, ranking)" where "best_feats" is a list of selected
             feature names and "ranking" is the RFE ranking dictionary (may be empty).
    """

    try:
        best_feats = [
            f for f, bit in zip(feature_names if feature_names is not None else [], best_ind) if bit == 1
        ]  # Build list of features selected by the binary mask
        ranking = extract_rfe_ranking(csv_path)  # Try to extract an existing RFE ranking for additional metadata
        print(
            f"\n{BackgroundColors.GREEN}Best features subset found:"
            f" {BackgroundColors.CYAN}{best_feats}{Style.RESET_ALL}"
        )  # Verbose output for user
        return best_feats, ranking  # Return selected features list and ranking dictionary
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def determine_rf_metrics(metrics_in):
    """
    Normalize a metrics tuple/sequence to the expected RF-metrics slice used
    downstream by "save_results". The consolidated CSV expects up to 12
    metric values (cv + test metrics); this function ensures the returned
    value is either a 12-element-like slice or "None" when not available.

    :param metrics_in: Metrics sequence or None.
    :return: Sliced metrics (first 12 elements) or None.
    """

    try:
        if metrics_in is not None:  # Verify if metrics are provided
            return (
                metrics_in[:12] if len(metrics_in) >= 12 else None
            )  # Only keep first 12 values if available (cv metrics + test metrics)
        return None  # Return None if no metrics provided
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def maybe_evaluate_on_test(rf_m, best_ind_local, X, y, X_test, y_test):
    """
    If RF metrics are not provided, optionally evaluate the best individual on
    the provided test set to produce test metrics.

    :param rf_m: Existing RF metrics (may be None).
    :param best_ind_local: GA individual (binary mask) to evaluate.
    :param X: Full feature matrix used for training (numpy array or DataFrame).
    :param y: Training labels.
    :param X_test: Optional test feature matrix.
    :param y_test: Optional test labels.
    :return: RF metrics tuple (possibly produced by "evaluate_feature_mask") or the original "rf_m".
    """

    try:
        if (
            rf_m is None and X_test is not None and y_test is not None
        ):  # Only perform evaluation if metrics are missing and a test set is available
            return evaluate_feature_mask(
                best_ind_local, X, y, X_test
            )  # Evaluate feature mask on test set to generate metrics
        return rf_m  # Return existing metrics if already available
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def construct_model_artifact_paths(csv_path):
    """
    Create a timestamped Models directory and build file paths for model artifacts.

    :param csv_path: Path to the dataset CSV file (used to derive filenames and resolve output dir).
    :return: Tuple of (models_dir, timestamp_str, base_name, model_path, scaler_path, features_path, params_path).
    """

    try:
        ga_results_resolved = resolve_ga_output_dir(
            csv_path
        )  # Resolve canonical GA output directory from configuration
        models_dir_local = os.path.join(ga_results_resolved, "Models")  # Build models subdirectory path
        os.makedirs(models_dir_local, exist_ok=True)  # Create models directory if it doesn't exist
        ts = datetime.datetime.now().strftime("%Y_%m_%d-%H_%M_%S")  # Generate timestamp string for filenames
        base_name_local = re.sub(
            r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(csv_path))[0]
        )  # Sanitize dataset name for use in filename
        model_path_local = os.path.join(
            models_dir_local, f"GA-{base_name_local}-{ts}-model.joblib"
        )  # Construct full path for model file
        scaler_path_local = os.path.join(
            models_dir_local, f"GA-{base_name_local}-{ts}-scaler.joblib"
        )  # Construct full path for scaler file
        features_path_local = os.path.join(
            models_dir_local, f"GA-{base_name_local}-{ts}-features.json"
        )  # Construct full path for features file
        params_path_local = os.path.join(
            models_dir_local, f"GA-{base_name_local}-{ts}-params.json"
        )  # Construct full path for params file

        return (
            models_dir_local,
            ts,
            base_name_local,
            model_path_local,
            scaler_path_local,
            features_path_local,
            params_path_local,
        )  # Return all artifact paths
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def prepare_output_paths_and_base(
    csv_path, rf_metrics, best_pop_size, n_generations, rfe_ranking, y, y_test, cxpb, mutpb
):
    """
    Prepare filesystem paths and base CSV row metadata for the GA run.

    This function computes train/test counts and fraction, extracts a base
    elapsed time from provided RF metrics, constructs the canonical base row
    used in the consolidated CSV and creates a timestamped models directory
    and filenames for the model, scaler, features and params artifacts.

    :param csv_path: Path to the original dataset CSV file.
    :param rf_metrics: RF metrics tuple (used to extract an elapsed time if present).
    :param best_pop_size: Population size that produced the best result.
    :param n_generations: Number of generations used by GA (for metadata).
    :param rfe_ranking: RFE ranking dictionary to include in base row.
    :param y: Training labels (used to compute "n_train").
    :param y_test: Optional test labels (used to compute "n_test").
    :param cxpb: Crossover probability used (included in base row).
    :param mutpb: Mutation probability used (included in base row).
    :return: Tuple containing computed values and prepared paths:
             (n_train, n_test, test_frac, elapsed_base, base_row,
              models_dir, ts, base_name, model_path, scaler_path,
              features_path, params_path)
    """

    try:
        n_train_local = len(y) if y is not None else None  # Compute counts and test fraction
        n_test_local = len(y_test) if y_test is not None else None  # Compute test sample count
        test_frac_local = None  # Initialize test fraction as None
        if (
            n_train_local is not None and n_test_local is not None and (n_train_local + n_test_local) > 0
        ):  # Verify both counts are valid
            test_frac_local = float(n_test_local) / float(n_train_local + n_test_local)  # Calculate test set fraction

        elapsed_base = extract_elapsed_from_metrics(rf_metrics)  # Extract elapsed seconds from RF metrics (if present)
        base_row_local = build_base_row(  # Build the canonical base row used by consolidated CSV
            csv_path,
            best_pop_size,
            n_generations,
            n_train_local,
            n_test_local,
            test_frac_local,
            rfe_ranking,
            elapsed_time_s=elapsed_base,
            cxpb=cxpb,
            mutpb=mutpb,
        )

        ga_export = CONFIG.get("genetic_algorithm", {}).get(  # noqa: F841
            "export", {}
        )  # Read GA export configuration (kept for reference/logging)
        (
            models_dir_local,
            ts,
            base_name_local,
            model_path_local,
            scaler_path_local,
            features_path_local,
            params_path_local,
        ) = construct_model_artifact_paths(
            csv_path
        )  # Create timestamped models directory and build all artifact file paths

        return (  # Return all computed paths and metadata as a tuple
            n_train_local,
            n_test_local,
            test_frac_local,
            elapsed_base,
            base_row_local,
            models_dir_local,
            ts,
            base_name_local,
            model_path_local,
            scaler_path_local,
            features_path_local,
            params_path_local,
        )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def train_and_save_final_model(
    best_feats_local,
    X,
    y,
    feature_names,
    X_test,
    model_path_local,
    scaler_path_local,
    features_path_local,
    params_path_local,
):
    """
    Train a RandomForestClassifier on the selected feature subset, persist the
    trained model, scaler, selected-features list and model parameters.

    :param best_feats_local: List of selected feature names.
    :param X: Full feature matrix (DataFrame or ndarray).
    :param y: Training labels.
    :param feature_names: List of all feature names corresponding to columns in "X".
    :param X_test: Optional test feature matrix (used to select test columns consistently).
    :param model_path_local: Path where the trained model ".joblib" will be saved.
    :param scaler_path_local: Path where the fitted scaler ".joblib" will be saved.
    :param features_path_local: Path where the JSON file with "best_feats_local" will be saved.
    :param params_path_local: Path where the model "get_params()" JSON will be saved.
    :return: Tuple "(model_local, model_params_local, training_time_local, X_test_selected_local)".
    """

    try:
        df_features_local = prepare_feature_dataframe(
            X, feature_names
        )  # Convert feature matrix to DataFrame with column names
        scaler_local = StandardScaler()  # Initialize standard scaler for feature normalization
        start_scale_local = time.perf_counter()  # Record scaling start time
        X_scaled_local = scaler_local.fit_transform(
            df_features_local.values
        )  # Fit scaler on features and transform to normalized values
        scaling_time_local = time.perf_counter() - start_scale_local  # Calculate feature scaling duration
        try:  # Attach scaling time to scaler_local using setattr to avoid Pylance attribute warning
            setattr(scaler_local, "_scaling_time", round(float(scaling_time_local), 6))  # Store scaling time on scaler
        except Exception:  # If setting attribute fails, continue without raising
            pass  # Preserve prior silent failure behavior
        sel_indices_local = [
            i for i, f in enumerate(feature_names) if f in best_feats_local
        ]  # Get indices of selected features
        X_final_local = (
            X_scaled_local[:, sel_indices_local] if sel_indices_local else X_scaled_local
        )  # Select only chosen feature columns from scaled data
        X_test_selected_local = (
            X_test[:, sel_indices_local] if sel_indices_local and X_test is not None else X_test
        )  # Select same feature columns from test data
        model_local = RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=resolve_n_jobs(log=False)
        )  # Instantiate Random Forest classifier with 100 trees (silent resolver)
        start_train_local = time.perf_counter()  # Record training start time
        fit_final_rf(model_local, X_final_local, y)  # Train model on selected features
        training_time_local = time.perf_counter() - start_train_local  # Calculate training duration

        dump(model_local, model_path_local)  # Serialize and save trained model to disk
        dump(scaler_local, scaler_path_local)  # Serialize and save fitted scaler to disk
        with open(features_path_local, "w", encoding="utf-8") as fh:  # Open features file for writing
            json.dump(best_feats_local, fh)  # Write selected features list as JSON
        model_params_local = model_local.get_params()  # Extract model hyperparameters
        with open(params_path_local, "w", encoding="utf-8") as ph:  # Open params file for writing
            json.dump(model_params_local, ph, default=str)  # Write model parameters as JSON with string fallback

        print(
            f"{BackgroundColors.GREEN}Saved final model to {BackgroundColors.CYAN}{model_path_local}{Style.RESET_ALL}"
        )  # Notify user of saved model path
        print(
            f"{BackgroundColors.GREEN}Saved scaler to {BackgroundColors.CYAN}{scaler_path_local}{Style.RESET_ALL}"
        )  # Notify user of saved scaler path
        print(
            f"{BackgroundColors.GREEN}Saved params to {BackgroundColors.CYAN}{params_path_local}{Style.RESET_ALL}"
        )  # Notify user of saved params path

        return (
            model_local,
            model_params_local,
            training_time_local,
            X_test_selected_local,
            round(float(scaling_time_local), 6),
        )  # Return trained model, params, timing and selected test features
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def evaluate_final_on_test(model_local, X_test_selected_local, y_test):
    """
    Evaluate a trained classifier on the provided test set and compute a
    standard set of metrics (accuracy, precision, recall, f1, fpr, fnr,
    testing_time_seconds).

    :param model_local: Trained classifier with a "predict" method.
    :param X_test_selected_local: Test features selected to match training subset.
    :param y_test: True test labels.
    :return: Tuple "(metrics_tuple, testing_time_seconds)" where "metrics_tuple" is
             "(acc, prec, rec, f1, fpr, fnr, testing_time)" or a tuple of Nones on error.
    """

    try:
        eval_m = None  # type: tuple[Any, ...] | None
        testing_time_local = None  # Initialize testing time as None
        try:  # Attempt to evaluate model on test set
            start_test_local = time.perf_counter()  # Record testing start time
            y_pred_local = model_local.predict(X_test_selected_local)  # Generate predictions on test set
            acc_local = accuracy_score(y_test, y_pred_local)  # Calculate accuracy metric
            prec_local = precision_score(
                y_test, y_pred_local, average="weighted", zero_division=cast(Any, 0)
            )  # Calculate weighted precision metric
            rec_local = recall_score(
                y_test, y_pred_local, average="weighted", zero_division=cast(Any, 0)
            )  # Calculate weighted recall metric
            f1_local = f1_score(
                y_test, y_pred_local, average="weighted", zero_division=cast(Any, 0)
            )  # Calculate weighted F1 score
            if len(np.unique(y_test)) == 2:  # Verify if binary classification problem
                cm_local = confusion_matrix(y_test, y_pred_local)  # Generate confusion matrix for binary classification
                if cm_local.shape == (2, 2):  # Verify if standard 2x2 binary confusion matrix
                    tn_local, fp_local, fn_local, tp_local = (
                        cm_local.ravel()
                    )  # Extract true negatives, false positives, false negatives, true positives
                    fpr_local = (
                        fp_local / (fp_local + tn_local) if (fp_local + tn_local) > 0 else 0
                    )  # Calculate false positive rate
                    fnr_local = (
                        fn_local / (fn_local + tp_local) if (fn_local + tp_local) > 0 else 0
                    )  # Calculate false negative rate
                else:  # Handle non-standard confusion matrix shape
                    total_local = cm_local.sum() if cm_local.size > 0 else 1  # Calculate total predictions
                    fpr_local = (
                        float(cm_local.sum() - np.trace(cm_local)) / float(total_local) if total_local > 0 else 0
                    )  # Estimate FPR from matrix
                    fnr_local = fpr_local  # Use FPR as FNR estimate
            else:  # Handle multi-class classification
                cm_local = confusion_matrix(y_test, y_pred_local)  # Generate confusion matrix for multi-class
                supports_local = cm_local.sum(axis=1)  # Calculate support (samples per class)
                fprs_local = []  # Initialize list for per-class false positive rates
                fnrs_local = []  # Initialize list for per-class false negative rates
                for i_local in range(cm_local.shape[0]):  # Iterate over each class
                    tp_l = cm_local[i_local, i_local]  # Extract true positives for class i
                    fn_l = cm_local[i_local, :].sum() - tp_l  # Calculate false negatives for class i
                    fp_l = cm_local[:, i_local].sum() - tp_l  # Calculate false positives for class i
                    tn_l = cm_local.sum() - (tp_l + fp_l + fn_l)  # Calculate true negatives for class i
                    denom_fnr_l = (
                        (tp_l + fn_l) if (tp_l + fn_l) > 0 else 1
                    )  # Calculate FNR denominator with zero protection
                    denom_fpr_l = (
                        (fp_l + tn_l) if (fp_l + tn_l) > 0 else 1
                    )  # Calculate FPR denominator with zero protection
                    fnr_i_l = fn_l / denom_fnr_l  # Calculate false negative rate for class i
                    fpr_i_l = fp_l / denom_fpr_l  # Calculate false positive rate for class i
                    fprs_local.append((fpr_i_l, supports_local[i_local]))  # Store FPR with class support
                    fnrs_local.append((fnr_i_l, supports_local[i_local]))  # Store FNR with class support
                total_support_local = (
                    float(supports_local.sum()) if supports_local.sum() > 0 else 1.0
                )  # Calculate total support across all classes
                fpr_local = float(
                    sum(v * s for v, s in fprs_local) / total_support_local
                )  # Calculate weighted average FPR
                fnr_local = float(
                    sum(v * s for v, s in fnrs_local) / total_support_local
                )  # Calculate weighted average FNR
            testing_time_local = time.perf_counter() - start_test_local  # Calculate testing duration
            eval_m = (
                acc_local,
                prec_local,
                rec_local,
                f1_local,
                fpr_local,
                fnr_local,
                testing_time_local,
            )  # Package all metrics into tuple
        except Exception:  # Catch any evaluation errors
            eval_m = (None, None, None, None, None, None, None)  # Return tuple of None values on error
        return eval_m, testing_time_local  # Return metrics tuple and testing time
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_and_write_run_results(
    ts,
    model_local,
    model_params_local,
    training_time_local,
    testing_time_local,
    rf_metrics_local,
    test_frac_local,
    elapsed_run_time,
    n_generations,
    best_pop_size,
    best_features,
    rfe_ranking,
    output_dir,
    csv_path,
    feature_extraction_time_s=None,
    union_features_across_runs=None,
):
    """
    Build the consolidated run row dictionary for the best GA individual and
    write it to the consolidated CSV via "write_consolidated_csv".

    :param ts: Timestamp string used for this run artifacts.
    :param model_local: Trained model instance.
    :param model_params_local: Dictionary of model hyperparameters ("get_params()").
    :param training_time_local: Training duration in seconds.
    :param testing_time_local: Testing duration in seconds (or None).
    :param rf_metrics_local: RF metrics tuple (cv/test metrics slice) or None.
    :param test_frac_local: Fraction of data used for testing (float) or None.
    :param elapsed_run_time: Total GA elapsed time in seconds (or None).
    :param n_generations: Number of generations used (or None).
    :param best_pop_size: Population size used for best run (or None).
    :param best_features: List of selected feature names.
    :param rfe_ranking: RFE ranking dictionary.
    :param output_dir: Directory where consolidated CSV is stored.
    :param csv_path: Original dataset CSV path (used for dataset name/path metadata).
    :param feature_extraction_time_s: Time spent on feature extraction/scaling in seconds (optional).
    :param union_features_across_runs: Union of features selected across all GA runs (optional).
    :return: None
    """

    try:
        cv_method_local = (
            "StratifiedKFold(n_splits=10)"
            if n_generations is not None or best_pop_size is not None
            else "train_test_split"
        )  # Determine CV method used based on GA execution

        run_row = {  # Build consolidated run row dictionary
            "timestamp": ts,  # Timestamp of model training
            "tool": "Genetic Algorithm",  # Tool name identifier
            "run_index": "best",  # Run index indicating best result
            "model": model_local.__class__.__name__,  # Model class name
            "dataset": os.path.relpath(csv_path),  # Relative path to dataset
            "hyperparameters": (
                json.dumps(model_params_local, default=str) if model_params_local is not None else None
            ),  # JSON-encoded model hyperparameters
            "cv_method": cv_method_local,  # Cross-validation method used
            "train_test_split": (
                f"{1-test_frac_local:.0%}/{test_frac_local:.0%}" if test_frac_local is not None else "80/20"
            ),  # Train/test ratio as percentage string
            "scaling": "StandardScaler",  # Scaler applied to training features
            "cv_accuracy": (
                rf_metrics_local[0] if rf_metrics_local and len(rf_metrics_local) > 0 else None
            ),  # Cross-validation accuracy score
            "cv_precision": (
                rf_metrics_local[1] if rf_metrics_local and len(rf_metrics_local) > 1 else None
            ),  # Cross-validation precision score
            "cv_recall": (
                rf_metrics_local[2] if rf_metrics_local and len(rf_metrics_local) > 2 else None
            ),  # Cross-validation recall score
            "cv_f1_score": (
                rf_metrics_local[3] if rf_metrics_local and len(rf_metrics_local) > 3 else None
            ),  # Cross-validation F1 score
            "cv_fpr": (
                rf_metrics_local[4] if rf_metrics_local and len(rf_metrics_local) > 4 else None
            ),  # Cross-validation false positive rate
            "cv_fnr": (
                rf_metrics_local[5] if rf_metrics_local and len(rf_metrics_local) > 5 else None
            ),  # Cross-validation false negative rate
            "test_accuracy": (
                rf_metrics_local[6] if rf_metrics_local and len(rf_metrics_local) > 6 else None
            ),  # Test set accuracy score
            "test_precision": (
                rf_metrics_local[7] if rf_metrics_local and len(rf_metrics_local) > 7 else None
            ),  # Test set precision score
            "test_recall": (
                rf_metrics_local[8] if rf_metrics_local and len(rf_metrics_local) > 8 else None
            ),  # Test set recall score
            "test_f1_score": (
                rf_metrics_local[9] if rf_metrics_local and len(rf_metrics_local) > 9 else None
            ),  # Test set F1 score
            "test_fpr": (
                rf_metrics_local[10] if rf_metrics_local and len(rf_metrics_local) > 10 else None
            ),  # Test set false positive rate
            "test_fnr": (
                rf_metrics_local[11] if rf_metrics_local and len(rf_metrics_local) > 11 else None
            ),  # Test set false negative rate
            "feature_extraction_time_s": (
                round(float(feature_extraction_time_s), 6) if feature_extraction_time_s is not None else None
            ),  # Time spent on feature scaling in seconds
            "training_time_s": (
                round(float(training_time_local), 6) if training_time_local is not None else None
            ),  # Model training duration in seconds
            "testing_time_s": (
                round(float(testing_time_local), 6) if testing_time_local is not None else None
            ),  # Model testing duration in seconds
            "elapsed_run_time": (
                round(float(elapsed_run_time), 6) if elapsed_run_time is not None else None
            ),  # Total GA run elapsed time in seconds
            "hardware": run_metadata.current_hardware(get_hardware_specifications),  # Capture the new run host
            "best_features": json.dumps(best_features),  # JSON-encoded list of selected feature names
            "union_features_across_runs": (
                json.dumps(union_features_across_runs) if union_features_across_runs is not None else None
            ),  # JSON-encoded union of features across all runs
            "rfe_ranking": json.dumps(rfe_ranking),  # JSON-encoded RFE ranking dictionary
        }

        write_consolidated_csv([run_row], output_dir)  # Persist run row to consolidated GA results CSV
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def prepare_output_dir_and_feature_extraction_time(csv_path, final_scaling_time):
    """
    Resolve and create the GA output directory and safely convert the feature scaling duration to seconds.

    Resolves the canonical output directory from the csv_path, ensures it exists, and
    robustly converts final_scaling_time to a rounded float (6 decimal places) for use
    as the feature_extraction_time_s metadata field.

    :param csv_path: Path to the original CSV dataset; used to resolve the output directory.
    :param final_scaling_time: Raw scaling/feature-extraction duration value to convert (may
                               be None or non-numeric, in which case None is returned).
    :return: Tuple of (output_dir: str, feature_extraction_time_s: float or None).
    """

    try:
        output_dir = resolve_ga_output_dir(csv_path)  # Resolve canonical GA output directory from configuration
        os.makedirs(output_dir, exist_ok=True)  # Create the directory if it doesn't exist

        try:  # Try to round the feature extraction time
            feature_extraction_time_s = (
                round(float(final_scaling_time), 6) if final_scaling_time is not None else None
            )  # Round scaling time to 6 decimal places
        except Exception:  # On conversion failure
            feature_extraction_time_s = None  # Default to None

        return output_dir, feature_extraction_time_s  # Return resolved directory and converted timing value
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def build_save_results_metadata(
    best_features,
    rf_metrics,
    output_dir,
    rfe_ranking,
    n_train,
    n_test,
    test_frac,
    n_generations,
    best_pop_size,
    runs_list,
    elapsed_for_base,
    model_path,
    scaler_path,
    features_path,
    params_path,
):
    """
    Assemble the save_results return dictionary from its constituent metadata fields.

    Constructs the standardised metadata dictionary returned to callers of save_results,
    encoding elapsed time as integer seconds and preserving all artifact path references.

    :param best_features: List of feature names selected by the best GA individual.
    :param rf_metrics: Normalised RF metrics tuple (cv metrics + optional test metrics).
    :param output_dir: Canonical GA output directory path.
    :param rfe_ranking: RFE ranking dictionary mapping feature names to rank values.
    :param n_train: Number of training samples, or None if unavailable.
    :param n_test: Number of test samples, or None if unavailable.
    :param test_frac: Test fraction used during dataset splitting, or None if unavailable.
    :param n_generations: Number of GA generations run (metadata only).
    :param best_pop_size: Population size that produced the best result (metadata only).
    :param runs_list: List of per-run result dicts, or None if not applicable.
    :param elapsed_for_base: Raw elapsed time value used for the base row (converted to int seconds).
    :param model_path: File path to the saved Random Forest model artifact.
    :param scaler_path: File path to the saved StandardScaler artifact.
    :param features_path: File path to the saved selected-features JSON.
    :param params_path: File path to the saved model hyperparameters JSON.
    :return: Dictionary with all save_results metadata fields.
    """

    try:
        return {  # Return metadata dictionary for downstream analysis
            "best_features": best_features,  # List of selected feature names
            "rf_metrics": rf_metrics,  # RF metrics tuple (cv + test)
            "output_dir": output_dir,  # Output directory path
            "rfe_ranking": rfe_ranking,  # RFE ranking dictionary
            "n_train": n_train,  # Number of training samples
            "n_test": n_test,  # Number of testing samples
            "test_frac": test_frac,  # Test fraction used
            "n_generations": n_generations,  # Number of GA generations
            "best_pop_size": best_pop_size,  # Best population size
            "runs_list": runs_list,  # Per-run results list
            "elapsed_time_s": (
                int(round(elapsed_for_base)) if elapsed_for_base is not None else None
            ),  # Elapsed time in integer seconds
            "model_path": model_path,  # Path to saved model artifact
            "scaler_path": scaler_path,  # Path to saved scaler artifact
            "features_path": features_path,  # Path to saved features JSON
            "params_path": params_path,  # Path to saved params JSON
        }
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_ga_best_metrics(best_ind, feature_names, csv_path, metrics, X, y, X_test, y_test):
    """
    Extract selected features, normalize metrics, and optionally re-evaluate the best individual on a test set.

    :param best_ind: Best DEAP individual (binary mask) from the completed GA run.
    :param feature_names: List of feature names corresponding to individual gene indices.
    :param csv_path: Path to the dataset CSV used for deriving the RFE ranking output path.
    :param metrics: Optional precomputed metrics tuple; when None the individual is re-evaluated.
    :param X: Training feature set used for re-evaluation when metrics are absent.
    :param y: Training target variable used for re-evaluation when metrics are absent.
    :param X_test: Test feature set used for re-evaluation when metrics are absent.
    :param y_test: Test target variable used for re-evaluation when metrics are absent.
    :return: Tuple of (best_features, rfe_ranking, rf_metrics).
    """

    best_features, rfe_ranking = determine_best_features_and_ranking(
        best_ind, feature_names, csv_path
    )  # Extract selected feature names and their RFE ranking from the best individual
    rf_metrics = determine_rf_metrics(metrics)  # Normalize the provided metrics to the expected 12-element slice
    rf_metrics = maybe_evaluate_on_test(
        rf_metrics, best_ind, X, y, X_test, y_test
    )  # Re-evaluate best individual on the test set when precomputed metrics are absent
    return best_features, rfe_ranking, rf_metrics  # Return extracted features, ranking, and final metrics as a tuple


def run_model_training_and_evaluation(
    best_features,
    X,
    y,
    feature_names,
    X_test,
    y_test,
    model_path,
    scaler_path,
    features_path,
    params_path,
    csv_path,
):
    """
    Train the final Random Forest on selected features, evaluate it on the test set, and prepare the output directory.

    :param best_features: List of feature name strings selected by the GA for final model training.
    :param X: Full feature matrix (DataFrame or array) used for training the final model.
    :param y: Target variable (Series or array) used for training the final model.
    :param feature_names: Complete list of feature names corresponding to columns in X.
    :param X_test: Test feature matrix evaluated against the trained model.
    :param y_test: Test target variable used to compute evaluation metrics.
    :param model_path: File path where the trained Random Forest model artifact is persisted.
    :param scaler_path: File path where the fitted StandardScaler artifact is persisted.
    :param features_path: File path where the selected features JSON artifact is persisted.
    :param params_path: File path where the model hyperparameters JSON artifact is persisted.
    :param csv_path: Dataset CSV path used to derive the output directory location.
    :return: Tuple of model_local, model_params, training_time_s,
        X_test_selected, eval_metrics, testing_time_s, output_dir, and
        feature_extraction_time_s.
    """

    model_local, model_params, training_time_s, X_test_selected, final_scaling_time = train_and_save_final_model(
        best_features, X, y, feature_names, X_test, model_path, scaler_path, features_path, params_path
    )  # Train final Random Forest on selected features and persist artifacts

    eval_metrics, testing_time_s = evaluate_final_on_test(
        model_local, X_test_selected, y_test
    )  # Evaluate trained model on held-out test set

    output_dir, feature_extraction_time_s = prepare_output_dir_and_feature_extraction_time(
        csv_path, final_scaling_time
    )  # Resolve output directory, create it if needed, and convert scaling time to seconds

    return (
        model_local,
        model_params,
        training_time_s,
        X_test_selected,
        eval_metrics,
        testing_time_s,
        output_dir,
        feature_extraction_time_s,
    )  # Return all training pipeline outputs for downstream persistence


def save_results(
    best_ind,
    feature_names,
    X,
    y,
    csv_path,
    metrics=None,
    X_test=None,
    y_test=None,
    n_generations=None,
    best_pop_size=None,
    runs_list=None,
    union_features_across_runs=None,
    cxpb=None,
    mutpb=None,
    elapsed_run_time=None,
):
    """
    Persist the GA best-result information to disk (consolidated CSV and auxiliary files).

    This function performs the saving responsibilities previously embedded inside
    "save_and_analyze_results": it determines the selected features, extracts RFE
    rankings, optionally re-evaluates the best individual on a provided test set,
    builds the consolidated CSV rows and writes them to disk.

    :param best_ind: Best individual from the Genetic Algorithm (binary mask/list).
    :param feature_names: List of feature names corresponding to bits in "best_ind".
    :param X: Feature set (DataFrame or numpy array) used during GA/training.
    :param y: Target variable (Series or array) used during GA/training.
    :param csv_path: Path to the original CSV file for saving outputs.
    :param metrics: Optional precomputed metrics tuple for the best individual.
    :param X_test: Optional test features to evaluate the best individual if "metrics" is None.
    :param y_test: Optional test labels to evaluate the best individual if "metrics" is None.
    :param n_generations: Number of GA generations used (for metadata only).
    :param best_pop_size: Population size that yielded the best result (for metadata only).
    :param runs_list: Optional list of per-run results (each a dict with keys "metrics","best_features" or "best_ind").
    :param union_features_across_runs: Optional precomputed union of features selected across all runs.
    :param cxpb: Crossover probability used in the GA (for metadata only).
    :param mutpb: Mutation probability used in the GA (for metadata only).
    :param elapsed_run_time: Optional total elapsed time for the GA run (for metadata only).
    :return: Dictionary with saved metadata: {
                "best_features": list,
                "rf_metrics": tuple or None,
                "output_dir": str,
                "rfe_ranking": dict,
                "n_train": int or None,
                "n_test": int or None,
                "test_frac": float or None,
                "n_generations": int or None,
                "best_pop_size": int or None,
                "runs_list": list or None
             }
    """

    try:
        best_features, rfe_ranking, rf_metrics = resolve_ga_best_metrics(
            best_ind, feature_names, csv_path, metrics, X, y, X_test, y_test
        )  # Extract features, ranking, and normalized metrics in one step

        (
            n_train,
            n_test,
            test_frac,
            elapsed_for_base,
            base_row,
            models_dir,
            ts,
            base_name,
            model_path,
            scaler_path,
            features_path,
            params_path,
        ) = prepare_output_paths_and_base(
            csv_path, rf_metrics, best_pop_size, n_generations, rfe_ranking, y, y_test, cxpb, mutpb
        )  # Prepare all output paths and base row metadata

        (
            model_local,
            model_params,
            training_time_s,
            X_test_selected,
            eval_metrics,
            testing_time_s,
            output_dir,
            feature_extraction_time_s,
        ) = run_model_training_and_evaluation(
            best_features,
            X,
            y,
            feature_names,
            X_test,
            y_test,
            model_path,
            scaler_path,
            features_path,
            params_path,
            csv_path,
        )  # Train final model on selected features, evaluate on test set, and prepare output directory

        build_and_write_run_results(
            ts,
            model_local,
            model_params,
            training_time_s,
            testing_time_s,
            rf_metrics,
            test_frac,
            elapsed_run_time,
            n_generations,
            best_pop_size,
            best_features,
            rfe_ranking,
            output_dir,
            csv_path,
            feature_extraction_time_s,
            union_features_across_runs,
        )  # Build and persist the consolidated run row to the GA results CSV

        return build_save_results_metadata(
            best_features,
            rf_metrics,
            output_dir,
            rfe_ranking,
            n_train,
            n_test,
            test_frac,
            n_generations,
            best_pop_size,
            runs_list,
            elapsed_for_base,
            model_path,
            scaler_path,
            features_path,
            params_path,
        )  # Assemble and return the standardised save_results metadata dictionary
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def prepare_feature_dataframe(X, feature_names):
    """
    Ensure features are available as a pandas DataFrame with appropriate column names.

    :param X: Feature matrix (DataFrame or numpy array).
    :param feature_names: Optional iterable of feature names.
    :return: pandas.DataFrame with feature columns.
    """

    try:
        if not isinstance(X, pd.DataFrame):  # If X is not a pandas DataFrame
            try:  # Try to create a DataFrame with original feature names
                df_features = pd.DataFrame(
                    X, columns=pd.Index(list(feature_names))
                )  # Create DataFrame with original feature names
            except Exception:  # If creating DataFrame with original feature names fails
                df_features = pd.DataFrame(X)  # Create DataFrame without original feature names
                df_features.columns = [f"feature_{i}" for i in range(df_features.shape[1])]  # Generic feature names
        else:  # If X is already a pandas DataFrame
            df_features = X.copy()  # Use the DataFrame as is

        return df_features  # Return the prepared DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def analyze_top_features(df, y, top_features, csv_path="."):
    """
    Analyze and visualize the top features.

    :param df: DataFrame containing the features.
    :param y: Target variable.
    :param top_features: List of top feature names.
    :param csv_path: Path to the original CSV file for saving outputs.
    :return: None
    """

    try:
        df_analysis = df[top_features].copy()  # Create a copy of the DataFrame with only the top features
        df_analysis["Target"] = pd.Series(y, index=df_analysis.index).astype(
            str
        )  # Add the target variable to the DataFrame

        base_dataset_name = os.path.splitext(os.path.basename(csv_path))[0]  # Base name of the dataset

        ga_export_cfg = CONFIG.get("genetic_algorithm", {}).get("export", {})  # Read GA export configuration
        ga_results_dir_raw = ga_export_cfg.get("results_dir") or os.path.join(
            "Feature_Analysis", "Genetic_Algorithm", "Classes_Distribution", base_dataset_name
        )  # Resolve output dir from config or use default

        if os.path.isabs(ga_results_dir_raw):  # If results dir is absolute, use it directly
            output_dir = os.path.abspath(
                os.path.expanduser(ga_results_dir_raw)
            )  # Normalize absolute output directory path
        else:  # If results dir is relative, resolve it relative to csv_path
            output_dir = os.path.abspath(
                os.path.expanduser(os.path.join(os.path.dirname(csv_path) or ".", ga_results_dir_raw))
            )  # Resolve to absolute path relative to dataset
        os.makedirs(output_dir, exist_ok=True)  # Create the directory if it doesn't exist

        summary = df_analysis.groupby("Target")[top_features].agg(
            ["mean", "std"]
        )  # Calculate mean and std for each feature grouped by target
        summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]  # Flatten MultiIndex columns

        summary_csv_path = f"{output_dir}/{base_dataset_name}_feature_summary.csv"  # Path to save the summary CSV
        summary = run_metadata.annotate_hardware(summary.reset_index())  # Preserve Target in index-free CSV and PNG
        generate_csv_and_image(
            summary, summary_csv_path, is_visualizable=True
        )  # Save summary CSV and generate PNG image
        print(
            f"\n{BackgroundColors.GREEN}Features summary saved to"
            f" {BackgroundColors.CYAN}{summary_csv_path}{Style.RESET_ALL}"
        )  # Notify user

        for feature in top_features:  # For each top feature
            plt.figure(figsize=(8, 5))  # Create a new figure
            sns.boxplot(x="Target", y=feature, data=df_analysis, hue="Target", palette="Set2", dodge=False)  # Boxplot
            plt.title(f"Distribution of '{feature}' by class")  # Title
            plt.xlabel("Traffic Type")  # X-axis label
            plt.ylabel(feature)  # Y-axis label
            plt.tight_layout()  # Adjust layout
            ensure_figure_min_4k_and_save(
                fig=plt.gcf(), path=f"{output_dir}/{base_dataset_name}-{safe_filename(feature)}.png"
            )  # Save the plot
            plt.close()  # Close the plot to free memory
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def analyze_results(saved_info, X, y, feature_names, csv_path):
    """
    Analyze and visualize results that were previously saved by "save_results".

    :param saved_info: Dictionary returned from "save_results" (must contain key "best_features").
    :param X: Feature set (DataFrame or numpy array) used during GA/training.
    :param y: Target variable (Series or array) used during GA/training.
    :param feature_names: List of original feature names used to construct the DataFrame.
    :param csv_path: Path to the original CSV file for saving outputs (used by analyzers).
    :return: None
    """

    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Analyzing saved results from Genetic Algorithm feature"
            f" selection.{Style.RESET_ALL}"
        )  # Output the verbose message

        best_features = (
            saved_info.get("best_features", []) if isinstance(saved_info, dict) else []
        )  # Extract best features
        if not best_features:  # Nothing to analyze
            return  # Exit early

        df_features = prepare_feature_dataframe(X, feature_names)  # Prepare DataFrame for analysis

        if not isinstance(y, pd.Series):  # If y is not a pandas Series
            try:  # Try to create a Series with original indices
                y_series = pd.Series(y, index=df_features.index)  # Create Series with original indices
            except Exception:  # If creating Series with original indices fails
                y_series = pd.Series(y)  # Create Series without original indices
        else:  # If y is already a pandas Series
            y_series = (
                y.reindex(df_features.index) if not df_features.index.equals(y.index) else y
            )  # Align indices if necessary

        analyze_top_features(
            df_features, y_series, best_features, csv_path=csv_path
        )  # Analyze and visualize the top features
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def finalize_sweep_best_result(
    best_result,
    feature_names,
    X_train,
    y_train,
    X_test,
    y_test,
    csv_path,
    n_generations,
    cxpb,
    mutpb,
    elapsed_run_time,
):
    """
    Process the best result from a population sweep: print summary, save results, and analyze.

    :param best_result: Tuple of (best_pop_size, runs_list, common_features) from aggregation.
    :param feature_names: List of feature names from the dataset.
    :param X_train: Training feature set.
    :param y_train: Training target variable.
    :param X_test: Test feature set (or None).
    :param y_test: Test target variable (or None).
    :param csv_path: Path to the dataset CSV.
    :param n_generations: Number of generations configured for the sweep.
    :param cxpb: Crossover probability used.
    :param mutpb: Mutation probability used.
    :param elapsed_run_time: Total elapsed time in seconds for the entire sweep.
    :return: None
    """

    try:
        best_pop_size, runs_list, common_features = best_result  # Unpack the best result
        print(
            f"\n{BackgroundColors.GREEN}Best population size: {BackgroundColors.CYAN}{best_pop_size}{Style.RESET_ALL}"
        )  # Print best population size
        print(
            f"{BackgroundColors.GREEN}Common features across runs:"
            f" {BackgroundColors.CYAN}{len(common_features)}{Style.RESET_ALL}"
        )  # Print common feature count
        best_run = max(runs_list, key=lambda r: r["metrics"][3])  # Select the run with the best F1-Score
        best_ind = best_run["best_ind"]  # Get the best individual from the best run
        best_metrics = best_run["metrics"]
        if CONFIG.get("execution", {}).get("verbose", False):
            print_metrics(best_metrics, num_features=sum(best_ind))

        union_feats = compute_union_features_across_runs(
            runs_list
        )  # Compute the union of features across all runs for this population size

        saved = save_results(
            best_ind,
            feature_names,
            X_train,
            y_train,
            csv_path,
            metrics=best_metrics,
            X_test=X_test,
            y_test=y_test,
            n_generations=n_generations,
            best_pop_size=best_pop_size,
            runs_list=runs_list,
            union_features_across_runs=union_feats,
            cxpb=cxpb,
            mutpb=mutpb,
            elapsed_run_time=elapsed_run_time,
        )  # Save the best results
        analyze_results(saved, X_train, y_train, feature_names, csv_path)  # Analyze the saved results
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def log_sweep_start(dataset_name, min_pop, max_pop, n_generations, runs):
    """
    Resolve the default run count, emit a verbose start message, clear the fitness cache,
    and send a Telegram notification announcing the beginning of the population sweep.

    :param dataset_name: Name of the dataset being swept.
    :param min_pop: Minimum population size in the sweep.
    :param max_pop: Maximum population size in the sweep.
    :param n_generations: Number of generations per GA run.
    :param runs: Requested number of runs per population size, or None to read from config.
    :return: Resolved run count (int).
    """

    try:
        if runs is None:  # If runs is not provided, use the configured default
            runs = CONFIG.get("execution", {}).get("runs", 5)  # Default to configured runs or 5

        verbose_output(
            f"{BackgroundColors.GREEN}Starting population sweep for dataset"
            f" {BackgroundColors.CYAN}{dataset_name}{BackgroundColors.GREEN} from size"
            f" {BackgroundColors.CYAN}{min_pop}{BackgroundColors.GREEN} to"
            f" {BackgroundColors.CYAN}{max_pop}{BackgroundColors.GREEN}, running"
            f" {BackgroundColors.CYAN}{n_generations}{BackgroundColors.GREEN} generations and"
            f" {BackgroundColors.CYAN}{runs}{BackgroundColors.GREEN} runs each.{Style.RESET_ALL}"
        )  # Log start message with sweep configuration details

        clear_fitness_cache()  # Clear any existing fitness cache to ensure fresh evaluations for the sweep

        send_telegram_message(
            TELEGRAM_BOT, [f"Starting population sweep for dataset {dataset_name} from size {min_pop} to {max_pop}"]
        )  # Send start notification to Telegram

        return runs  # Return resolved run count for use in sweep
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def create_sweep_results_and_pool(min_pop, max_pop, data, scratch):
    global GA_ACTIVE_WORKERS, GA_COORDINATOR_BUDGET
    GA_COORDINATOR_BUDGET = None
    results = {
        p: {"runs": [], "avg_metrics": None, "common_features": set()} for p in range(min_pop, max_pop + 1)
    }  # type: dict[int, dict[str, Any]]
    with global_state_lock:
        requested = CPU_PROCESSES
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if requested is not None and requested < 1:
        raise ValueError("--cpu-processes must be positive")
    if os.name == "nt":  # ProcessPoolExecutor Windows limit.
        available = min(available, 61)
    budget = CONFIG["genetic_algorithm"]["multiprocessing"].get("hybrid_cpu_budget")
    candidate = CONFIG["genetic_algorithm"]["multiprocessing"].get("performance_candidate", False)
    if candidate:
        available = cpu_quota_limit(available)
    if budget is not None:
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
            raise ValueError("--hybrid-cpu-budget must be positive")
        budget = min(budget, available)
    if candidate and (budget is None or CONFIG["genetic_algorithm"]["multiprocessing"].get("n_jobs") != 1):
        raise ValueError("GA performance candidate requires an explicit hybrid CPU budget and --n-jobs 1")
    GA_ACTIVE_WORKERS = min(requested or available, available, max_pop, budget or available)
    print(
        f"[GA] Mask workers={GA_ACTIVE_WORKERS}, RF n_jobs={resolve_n_jobs()},"
        f" verbose={CONFIG['execution']['verbose']}, hybrid_budget={budget}",
        flush=True,
    )
    if GA_ACTIVE_WORKERS == 1 and budget is None:
        return results, None
    x_path, y_path = Path(scratch) / "X.npy", Path(scratch) / "y.npy"
    np.save(x_path, data[0], allow_pickle=False)
    np.save(y_path, data[2], allow_pickle=False)
    shared_splits = None
    if candidate:
        # Private directory per executor, including repeated benchmark invocations.
        split_folder = Path(tempfile.mkdtemp(prefix="cv-", dir=scratch)) / "indices"
        try:
            split_bytes = write_shared_splits(
                split_folder, data[0], data[2], CONFIG["genetic_algorithm"]["cross_validation"]["n_folds"]
            )
        except ValueError:
            # Preserve the existing per-mask split failure/holdout behavior.
            print("[GA] Shared CV preparation unavailable; retaining per-mask fallback", flush=True)
        else:
            shared_splits = str(split_folder)
            print(f"[GA] Shared CV indices: {split_bytes} file bytes, read-only mappings", flush=True)
    ctx = multiprocessing.get_context("spawn")
    # Parent updates only after cache resolution or durable completion; within
    # a batch the target is nonincreasing, even with queued work. Workers read
    # the new target at the next estimator construction, not during a fit.
    target = ctx.Value("i", 0) if budget is not None and not candidate else None
    manager = ctx.Manager() if candidate else None
    try:
        quotas = manager.dict() if manager is not None else None
        executor = ProcessPoolExecutor(
            max_workers=GA_ACTIVE_WORKERS,
            mp_context=ctx,
            initializer=ga_worker_init,
            initargs=(
                CONFIG,
                CURRENT_RUNTIME_PROCESS_NAME,
                str(x_path),
                str(y_path),
                ga_software_identity(),
                budget,
                target,
                shared_splits,
                quotas,
            ),
        )  # type: Any
    except BaseException:
        if manager is not None:
            manager.shutdown()
        raise
    executor.ga_manager = manager
    executor.ga_quotas = quotas
    executor.ga_hybrid_target = target
    executor.ga_hybrid_budget = budget
    executor.ga_reserved_budget = budget if candidate else None
    GA_COORDINATOR_BUDGET = executor.ga_reserved_budget
    return results, executor


def execute_sweep_iteration_loop(
    runs,
    min_pop,
    max_pop,
    n_generations,
    cxpb,
    mutpb,
    X_train,
    y_train,
    X_test,
    y_test,
    feature_names,
    dataset_name,
    csv_path,
    folds,
    progress_bar,
    progress_state,
    shared_pool,
    results,
):
    """
    Execute all GA iterations across the full grid of runs and population sizes.

    Iterates over every (run, pop_size) combination, calls run_single_ga_iteration for each,
    appends successful results to the shared results dict, and sends Telegram progress messages.

    :param runs: Total number of runs per population size.
    :param min_pop: Minimum population size (inclusive).
    :param max_pop: Maximum population size (inclusive).
    :param n_generations: Number of GA generations per run.
    :param cxpb: Crossover probability.
    :param mutpb: Mutation probability.
    :param X_train: Training feature matrix.
    :param y_train: Training target labels.
    :param X_test: Test feature matrix.
    :param y_test: Test target labels.
    :param feature_names: List of feature column names.
    :param dataset_name: Dataset name used in Telegram messages.
    :param csv_path: Path to the CSV dataset.
    :param folds: Number of cross-validation folds.
    :param progress_bar: Optional tqdm progress bar instance.
    :param progress_state: Shared progress-tracking dict.
    :param shared_pool: Active multiprocessing pool forwarded to run_single_ga_iteration.
    :param results: Mutable dict (mutated in-place) mapping pop_size to run result lists.
    :return: None
    """

    try:
        for run in range(runs):  # For each run
            for pop_size in range(min_pop, max_pop + 1):  # For each population size
                send_telegram_message(
                    TELEGRAM_BOT, [f"Starting Run {run + 1}/{runs} - population size {pop_size}/{max_pop}"]
                )  # Send start message for this run and population size
                start_pop_time = time.perf_counter()  # Start timing this population size iteration
                result = run_single_ga_iteration(
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    feature_names,
                    pop_size,
                    n_generations,
                    cxpb,
                    mutpb,
                    run + 1,
                    runs,
                    dataset_name,
                    csv_path,
                    max_pop,
                    progress_bar,
                    progress_state,
                    folds,
                    shared_pool=shared_pool,
                )  # Run GA iteration for this (run, pop_size) combination
                elapsed_pop_time = (
                    time.perf_counter() - start_pop_time
                )  # Calculate elapsed time for this population size

                if result:  # If result is valid
                    results[pop_size]["runs"].append(result)  # Append result to runs list

                f1_score = (
                    result.get("metrics", [None] * 4)[3] if result else None
                )  # Extract F1-Score from metrics if available
                f1_msg = (
                    f" - F1: {f1_score:.4f}" if f1_score is not None else ""
                )  # Prepare F1 score message if available
                if result:
                    print(
                        f"[GA][RUN {run + 1}/{runs}][POP {pop_size}] run_complete "
                        f"generations={result.get('gens_ran', 0)}, session_seconds={elapsed_pop_time:.3f}{f1_msg}",
                        flush=True,
                    )
                send_telegram_message(
                    TELEGRAM_BOT,
                    f"Completed run {run + 1}/{runs} - population size {pop_size}/{max_pop} {f1_msg} in"
                    f" {calculate_execution_time(elapsed_pop_time)}",
                )  # Send completion message for this run and population size
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def close_shared_pool_safely(shared_pool):
    if shared_pool is not None:
        shared_pool.shutdown(wait=True, cancel_futures=True)
        manager = getattr(shared_pool, "ga_manager", None)
        if manager is not None:
            manager.shutdown()


def generate_sweep_visualization_artifacts(
    results, csv_path, dataset_name, min_pop, max_pop, n_generations, cxpb, mutpb, feature_names
):
    """
    Generate the full suite of post-sweep visualisation outputs.

    Attempts to produce three independent artefact types — the run comparison CSV table,
    the multi-run comparison plots, and the feature usage bar charts — with each wrapped
    in its own try/except so that a failure in one does not prevent the others.

    :param results: Aggregated sweep results dict mapping pop_size to run data.
    :param csv_path: Path to the original CSV dataset (used to derive output paths).
    :param dataset_name: Dataset name used in plot titles and file names.
    :param min_pop: Minimum population size used for the sweep.
    :param max_pop: Maximum population size used for the sweep.
    :param n_generations: Number of GA generations per run (used in plot metadata).
    :param cxpb: Crossover probability used in the sweep (used in plot metadata).
    :param mutpb: Mutation probability used in the sweep (used in plot metadata).
    :param feature_names: List of feature names used for the feature usage charts.
    :return: None
    """

    try:
        try:  # Attempt to generate comparison table
            generate_run_comparison_table(
                results, csv_path, dataset_name, min_pop, max_pop, n_generations, cxpb, mutpb
            )  # Generate CSV comparison table with aggregated metrics
        except Exception as e:  # If table generation fails
            verbose_output(
                f"{BackgroundColors.YELLOW}Skipping comparison table generation due to error: {e}{Style.RESET_ALL}"
            )  # Log warning but continue

        try:  # Attempt to generate comparison plots
            generate_multi_run_comparison_plots(
                results, csv_path, dataset_name, min_pop, max_pop, n_generations, cxpb, mutpb
            )  # Generate multi-run comparison visualization plots
        except Exception as e:  # If plot generation fails
            verbose_output(
                f"{BackgroundColors.YELLOW}Skipping multi-run comparison plots due to error: {e}{Style.RESET_ALL}"
            )  # Log warning but continue

        try:  # Attempt to generate feature usage charts
            generate_feature_usage_charts(
                results, csv_path, dataset_name, min_pop, max_pop, feature_names
            )  # Generate horizontal bar charts showing feature usage frequency across all GA runs
        except Exception as e:  # If feature usage chart generation fails
            verbose_output(
                f"{BackgroundColors.YELLOW}Skipping feature usage charts due to error: {e}{Style.RESET_ALL}"
            )  # Log warning but continue
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


class SweepLockError(Exception):
    """The selected GA output scope could not be admitted safely."""


class SweepLockBusy(SweepLockError):
    """Another coordinator still owns the selected GA output scope."""


class SweepLockUnavailable(SweepLockError):
    """The configured filesystem or lock backend cannot provide exclusion."""


class SweepLock:
    """Own the fixed output lock and the configured state-directory lock."""

    def __init__(self, paths):
        from contextlib import ExitStack

        self.paths = paths
        self._held = ExitStack()
        self.acquired = False

    def acquire(self):
        from contextlib import ExitStack
        from filelock import FileLock

        if self.acquired:
            raise RuntimeError("GA output lock is already acquired")
        with ExitStack() as held:
            for path in self.paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                held.enter_context(FileLock(str(path), timeout=0))
            self._held = held.pop_all()
            self.acquired = True

    def release(self):
        self._held.close()
        self.acquired = False

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.release()


def acquire_sweep_lock(csv_path, sweep_lock=None):
    from filelock import FileLock, Timeout, UnixFileLock

    try:
        output_dir = Path(resolve_ga_output_dir(csv_path)).resolve()
        canonical = (output_dir / "ga_progress" / "ga-sweep.lock").resolve()
        configured = (
            output_dir / CONFIG["genetic_algorithm"]["progress"]["state_dir_name"] / "ga-sweep.lock"
        ).resolve()
    except (OSError, RuntimeError) as error:
        raise SweepLockUnavailable(f"GA cannot resolve output lock: {error}") from error
    paths = tuple(dict.fromkeys((canonical, configured)))
    if sweep_lock is not None:
        if type(sweep_lock) is not SweepLock or sweep_lock.paths != paths or not sweep_lock.acquired:
            raise ValueError("Sweep lock belongs to a different GA output scope")
        return sweep_lock
    if os.name == "posix" and FileLock is not UnixFileLock:
        raise SweepLockUnavailable("GA requires a kernel-backed file lock on POSIX")
    lock = SweepLock(paths)
    try:
        lock.acquire()
    except Timeout as error:
        raise SweepLockBusy(
            f"GA output is already owned or draining: {output_dir}; lock: {error.lock_file}. "
            "Inspect the active run with `make boot-recovery-status`, cancel a verified managed run "
            "with `make boot-recovery-cancel ARGS='--run-id ID --terminate'`, then retry after release. "
            "For an unmanaged holder, verify its process and lock ownership before stopping it."
        ) from error
    except (OSError, NotImplementedError) as error:
        raise SweepLockUnavailable(f"GA cannot safely acquire output lock {paths}: {error}") from error
    return lock


def run_population_sweep(
    dataset_name,
    csv_path,
    n_generations=200,
    min_pop=20,
    max_pop=20,
    cxpb=0.5,
    mutpb=0.01,
    runs=None,
    progress_bar=None,
    sweep_lock=None,
):
    """
    Executes a genetic algorithm (GA) for feature selection across multiple population sizes and runs.

    This function performs a "population sweep," testing different population sizes
    to identify the set of features that maximizes classification performance
    (F1-Score) on the training dataset using 10-fold Stratified Cross-Validation.
    For each population size, it runs the GA multiple times to verify for divergence.

    Only matching fitness caches and checkpoints are resumed. Other identities remain
    on disk while a fresh cache is created; reuse requires a verified migration.

    :param dataset_name: Name of the dataset being processed.
    :param csv_path: Path to the CSV dataset.
    :param n_generations: Number of generations to run the GA for each population size.
    :param min_pop: Minimum population size to test.
    :param max_pop: Maximum population size to test.
    :param cxpb: Crossover probability for the GA.
    :param mutpb: Mutation probability for the GA.
    :param runs: Number of runs for each population size.
    :param progress_bar: Optional tqdm progress bar instance to update with progress.
    :return: Dictionary mapping population sizes to their results including runs and divergence.
    """

    state_dir = Path(resolve_ga_output_dir(csv_path)) / CONFIG["genetic_algorithm"]["progress"]["state_dir_name"]
    sweep_lock = acquire_sweep_lock(csv_path, sweep_lock)

    try:
        runs = log_sweep_start(
            dataset_name, min_pop, max_pop, n_generations, runs
        )  # Resolve run count, log start, clear cache, send Telegram start notification

        source_digest = file_digest(csv_path)
        data = prepare_sweep_data(csv_path, dataset_name, min_pop, max_pop, n_generations, runs)  # Prepare dataset
        if data is None:  # If preparation failed
            return {}  # Exit early

        X_train, X_test, y_train, y_test, feature_names = data  # Unpack prepared data

        folds = (
            CONFIG.get("genetic_algorithm", {}).get("cross_validation", {}).get("n_folds", 10)
        )  # Use configured constant for CV folds

        progress_state = compute_progress_state(
            min_pop, max_pop, n_generations, runs, progress_bar, folds=folds
        )  # Compute progress state for tracking

        global GA_FITNESS_ID, GA_RUN_ID, GA_STORE, GA_CV_SPLITS, GA_ACTIVE_WORKERS, GA_COORDINATOR_BUDGET
        if file_digest(csv_path) != source_digest:
            raise RuntimeError("Source CSV changed during dataset preparation; restart the sweep")
        GA_FITNESS_ID, GA_RUN_ID = ga_sweep_identity(data, csv_path)
        GA_RUN_ID = identity(GA_RUN_ID, min_pop, max_pop, runs, n_generations, cxpb, mutpb)
        GA_CV_SPLITS = None
        start_run_time = time.perf_counter()
        # Use an exclusive sweep lock: prevent concurrent coordinators overwriting the same checkpoints.
        try:
            with sweep_lock:
                migration, old_software, migration_kind = ga_recovery_source()
                if migration_kind == "raw-v3":
                    old_fitness, old_run_base = ga_sweep_identity(data, csv_path, old_software)
                    if CONFIG["genetic_algorithm"]["multiprocessing"].get("performance_candidate"):
                        old_fitness = identity(old_fitness, "performance-candidate-v1")
                        old_run_base = identity(
                            old_fitness,
                            array_digest(data[1]),
                            array_digest(data[3]),
                            CONFIG["genetic_algorithm"]["early_stop"]["generations"],
                        )
                    old_run_id = identity(old_run_base, min_pop, max_pop, runs, n_generations, cxpb, mutpb)
                    old_states = (
                        state_dir
                        / (run_state_id(old_run_id, csv_path, pop, n_generations, cxpb, mutpb, run, folds) + suffix)
                        for pop in range(min_pop, max_pop + 1)
                        for run in range(1, runs + 1)
                        for suffix in ("_gen.pkl", "_run.pkl")
                    )
                    if (state_dir / f"fitness-{old_fitness}.sqlite3").exists() or any(
                        path.is_file() for path in old_states
                    ):
                        migration = state_dir.parent
                    else:
                        migration = None
                if migration:
                    if not CONFIG["execution"]["resume_progress"] or (
                        migration_kind != "raw-v3" and not CONFIG["genetic_algorithm"]["caching"]["enabled"]
                    ):
                        raise RuntimeError("GA migration requires resume and caching to be enabled")
                    old_fitness, old_run = ga_sweep_identity(data, csv_path, old_software)
                    if migration_kind == "raw-v3" and CONFIG["genetic_algorithm"]["multiprocessing"].get(
                        "performance_candidate"
                    ):
                        old_fitness = identity(old_fitness, "performance-candidate-v1")
                        old_run = identity(
                            old_fitness,
                            array_digest(data[1]),
                            array_digest(data[3]),
                            CONFIG["genetic_algorithm"]["early_stop"]["generations"],
                        )
                    old_run = identity(old_run, min_pop, max_pop, runs, n_generations, cxpb, mutpb)
                    migrate_v2_recovery(
                        migration,
                        state_dir,
                        old_fitness,
                        GA_FITNESS_ID,
                        old_run,
                        GA_RUN_ID,
                        csv_path,
                        min_pop,
                        max_pop,
                        n_generations,
                        cxpb,
                        mutpb,
                        runs,
                        folds,
                        len(feature_names),
                        migration_kind=migration_kind,
                    )
                if CONFIG["execution"]["resume_progress"] and CONFIG["genetic_algorithm"]["caching"]["enabled"]:
                    db_path = state_dir / f"fitness-{GA_FITNESS_ID}.sqlite3"
                    if not db_path.exists() and not migration and any(state_dir.glob("fitness-*.sqlite3")):
                        print(
                            f"[GA] Starting a fresh fitness cache: {db_path}. Other fitness identities and their "
                            "checkpoints are preserved and will not be reused without verified migration."
                        )
                    GA_STORE = FitnessStore(db_path)
                with tempfile.TemporaryDirectory(prefix="ga-worker-", dir=state_dir) as scratch:
                    results, shared_pool = create_sweep_results_and_pool(min_pop, max_pop, data, scratch)
                    try:
                        execute_sweep_iteration_loop(
                            runs,
                            min_pop,
                            max_pop,
                            n_generations,
                            cxpb,
                            mutpb,
                            X_train,
                            y_train,
                            X_test,
                            y_test,
                            feature_names,
                            dataset_name,
                            csv_path,
                            folds,
                            progress_bar,
                            progress_state,
                            shared_pool,
                            results,
                        )
                    finally:
                        close_shared_pool_safely(shared_pool)
                GA_ACTIVE_WORKERS = 1  # No mask workers remain during final export/training.
                best_score, best_result, _, results = aggregate_sweep_results(
                    results, min_pop, max_pop, dataset_name
                )  # Aggregate results and find best

                generate_sweep_visualization_artifacts(
                    results, csv_path, dataset_name, min_pop, max_pop, n_generations, cxpb, mutpb, feature_names
                )  # Generate comparison table, multi-run comparison plots, and feature usage charts

                elapsed_run_time = (
                    time.perf_counter() - start_run_time
                )  # Calculate elapsed time for the entire run process

                if best_result:  # If a best result was found
                    finalize_sweep_best_result(
                        best_result,
                        feature_names,
                        X_train,
                        y_train,
                        X_test,
                        y_test,
                        csv_path,
                        n_generations,
                        cxpb,
                        mutpb,
                        elapsed_run_time,
                    )  # Process best result: print summary, save results, and run analysis
                else:  # If no valid result was found
                    print(f"{BackgroundColors.RED}No valid results found during the sweep.{Style.RESET_ALL}")

                send_telegram_message(
                    TELEGRAM_BOT, [f"Population sweep completed for {dataset_name}"]
                )  # Send completion message

                return results  # Return the results dictionary
        finally:
            if GA_STORE is not None:
                GA_STORE.close()
            GA_STORE = None
            GA_FITNESS_ID = GA_RUN_ID = GA_CV_SPLITS = GA_ACTIVE_WORKERS = GA_COORDINATOR_BUDGET = None
            fitness_cache.clear()

    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics
    finally:
        sweep_lock.release()


def to_seconds(obj):
    """
    Converts various time-like objects to seconds.

    :param obj: The object to convert (can be int, float, timedelta, datetime, etc.)
    :return: The equivalent time in seconds as a float, or None if conversion fails
    """

    try:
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

    try:
        return runtime_timing.calculate_execution_time(start_time, finish_time, convert=to_seconds)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def row_style_for_zebra(row):
    """
    Top-level function to produce zebra row styles for pandas Styler.

    :param row: pandas Series representing a row
    :return: List[str] of CSS style strings for each cell
    """

    return dataframe_reporting.row_stripes(row)


def apply_zebra_style(df: pd.DataFrame) -> Styler:
    """
    Apply zebra-striping style to a DataFrame using pandas Styler.

    :param df: Input DataFrame to style
    :return: pandas Styler with zebra row background colors applied
    """

    try:
        styled = dataframe_reporting.style_frame(df, row_style_for_zebra, bordered=True)
        if "Target" in df.columns:
            styled.hide(axis="index").set_table_styles(
                [{"selector": "thead th", "props": [("white-space", "nowrap")]}]
            ).set_properties(subset=df.columns.drop("Hardware", errors="ignore"), **{"white-space": "nowrap"})
        return styled
    except Exception as e:
        print(str(e))  # Print error for visibility
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Notify via Telegram
        raise  # Propagate error to caller


def export_dataframe_image(styled_df: Styler, output_path: Union[str, Path]):
    """
    Export a pandas Styler to a PNG image using the shared table-image renderer.

    :param styled_df: pandas Styler to export
    :param output_path: Destination PNG file path
    :raises: Propagates genuine image-write failures after browser fallback
    """
    try:
        out_p = dataframe_reporting.prepare_output_path(output_path, always_mkdir=True)
        render_table_image(styled_df, out_p)
    except Exception as e:
        print(str(e))  # Print export error for visibility
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Notify via Telegram about export failure
        raise  # Propagate exception to caller


def generate_table_image_from_dataframe(df: pd.DataFrame, output_path: Union[str, Path]):
    """
    Generate a zebra-striped PNG table image from an in-memory DataFrame.

    :param df: In-memory DataFrame to render
    :param output_path: Target PNG path (same directory as CSV)
    :raises: PermissionError if directory is not writable, or other export errors
    """
    try:
        dataframe_reporting.render_frame(df, output_path, apply_zebra_style, export_dataframe_image, filesystem=os)
    except Exception:
        raise  # Propagate any exception (no silent failures)


def generate_csv_and_image(df: pd.DataFrame, csv_path: Union[str, Path], is_visualizable: bool = True):
    """
    Save DataFrame to CSV and optionally generate a corresponding zebra-striped PNG image.

    :param df: DataFrame to save
    :param csv_path: Destination CSV path
    :param is_visualizable: Whether to generate PNG image alongside CSV
    :raises: Propagates IO and export errors (no silent failures)
    """
    try:
        csv_p = dataframe_reporting.prepare_output_path(csv_path, check_writable=True, always_mkdir=True, filesystem=os)
        df.to_csv(str(csv_p), index=False)  # Persist DataFrame to CSV preserving column order and content
        dataframe_reporting.maybe_render(
            df,
            is_visualizable,
            lambda: generate_table_image_from_dataframe(df, csv_p.with_suffix(".png")),
            lambda error: print(
                f"{BackgroundColors.YELLOW}Warning: PNG generation failed for {csv_p.name}: {error}{Style.RESET_ALL}"
            ),
        )
    except Exception:
        raise  # Propagate exceptions to caller


def play_sound():
    """
    Play a sound when the program finishes and skip if the operating system is Windows.

    :return: None.
    """

    try:
        current_os = platform.system()  # Get the current operating system
        if current_os == "Windows":  # If the current operating system is Windows
            return  # Do nothing

        sound_file = CONFIG["sound"]["file"]  # Get sound file from config
        if verify_filepath_exists(sound_file):  # If the sound file exists
            if (
                current_os in CONFIG["sound"]["commands"]
            ):  # If the platform.system() is in the sound commands dictionary
                os.system(f"{CONFIG['sound']['commands'][current_os]} {sound_file}")  # Play the sound
            else:  # If the platform.system() is not in the sound commands dictionary
                print(
                    f"{BackgroundColors.RED}The {BackgroundColors.CYAN}{current_os}{BackgroundColors.RED} is not in the"
                    f" {BackgroundColors.CYAN}sound commands dictionary{BackgroundColors.RED}. Please add"
                    f" it!{Style.RESET_ALL}"
                )
        else:  # If the sound file does not exist
            print(
                f"{BackgroundColors.RED}Sound file {BackgroundColors.CYAN}{sound_file}{BackgroundColors.RED} not found."
                f" Make sure the file exists.{Style.RESET_ALL}"
            )
    except Exception as e:
        print(f"Warning: completion sound unavailable: {e}")


def initialize_run_ga_config(config, csv_path):
    """
    Initialise the global CONFIG and CPU_PROCESSES values for a programmatic GA run.

    If a config dict is provided it replaces the global CONFIG; otherwise defaults are used
    when CONFIG is empty.  CPU_PROCESSES is set from the merged config when not yet
    initialised.  A default csv_path is substituted when None is passed.

    :param config: Optional configuration dict to use; None means use existing or defaults.
    :param csv_path: Optional CSV dataset path; None substitutes the built-in default path.
    :return: Resolved csv_path string (the original value or the default if None was given).
    """

    try:
        global CONFIG, CPU_PROCESSES  # Use global configuration and CPU_PROCESSES

        if config is not None:  # If configuration provided
            CONFIG = config  # Use provided configuration
        elif not CONFIG:  # If no configuration set (empty dict)
            CONFIG = get_default_config()  # Use defaults

        with global_state_lock:  # Thread-safe initialization
            if config is not None or CPU_PROCESSES is None:  # Refresh explicit config
                CPU_PROCESSES = CONFIG["genetic_algorithm"]["multiprocessing"]["cpu_processes"]  # Set from config

        if csv_path is None:  # If no path provided
            csv_path = "./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv"  # Use default

        return csv_path  # Return resolved csv_path for downstream use
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def extract_ga_run_parameters(csv_path):
    """
    Read and return all GA execution parameters from the global CONFIG.

    Extracts genetic algorithm, execution, and dataset parameters required to run the
    population sweep, consolidating all CONFIG.get() calls into one place.

    :param csv_path: Path to the CSV dataset; used to derive the dataset_name.
    :return: Tuple of (n_generations, min_pop, max_pop, cxpb, mutpb, runs, skip_train, dataset_name).
    """

    try:
        n_generations = CONFIG.get("genetic_algorithm", {}).get("n_generations", 200)  # Get generations from config
        min_pop = CONFIG.get("genetic_algorithm", {}).get("min_pop", 20)  # Get min population from config
        max_pop = CONFIG.get("genetic_algorithm", {}).get("max_pop", 20)  # Get max population from config
        cxpb = CONFIG.get("genetic_algorithm", {}).get("cxpb", 0.5)  # Get crossover probability from config
        mutpb = CONFIG.get("genetic_algorithm", {}).get("mutpb", 0.01)  # Get mutation probability from config
        runs = CONFIG.get("execution", {}).get("runs", 5)  # Get number of runs from config
        skip_train = CONFIG.get("execution", {}).get(
            "skip_train_if_model_exists", False
        )  # Get skip train flag from config
        dataset_name = os.path.splitext(os.path.basename(csv_path))[0]  # Extract dataset name from path

        return (
            n_generations,
            min_pop,
            max_pop,
            cxpb,
            mutpb,
            runs,
            skip_train,
            dataset_name,
        )  # Return all GA run parameters
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def log_ga_run_start(dataset_name):
    """
    Print the welcome banner, initialise the Telegram bot, and send a run-start notification.

    Records and returns the start timestamp so the caller can compute total execution time.

    :param dataset_name: Dataset name embedded in the Telegram start notification.
    :return: datetime.datetime start timestamp recorded immediately before the Telegram send.
    """

    try:
        print(
            f"{BackgroundColors.CLEAR_TERMINAL}{BackgroundColors.BOLD}{BackgroundColors.GREEN}Welcome to the"
            f" {BackgroundColors.CYAN}Genetic Algorithm Feature Selection{BackgroundColors.GREEN}"
            f" program!{Style.RESET_ALL}",
            end="\n\n",
        )  # Print welcome message

        start_time = datetime.datetime.now()  # Record start time

        setup_telegram_bot()  # Setup Telegram bot

        send_telegram_message(
            TELEGRAM_BOT,
            [
                f"Starting Genetic Algorithm Feature Selection for {dataset_name} at"
                f" {start_time.strftime('%Y-%m-%d %H:%M:%S')}"
            ],
        )  # Send start message

        return start_time  # Return recorded start time for elapsed-time computation
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def start_resource_monitor_if_enabled():
    """
    Start the background resource monitor thread when enabled in configuration.

    Reads the resource_monitor config section and calls start_resource_monitor_safe with
    all configured parameters.  When the feature is disabled in config this is a no-op.

    :return: None
    """

    try:
        if (
            CONFIG.get("genetic_algorithm", {}).get("resource_monitor", {}).get("enabled", True)
        ):  # If resource monitor enabled
            start_resource_monitor_safe(
                interval_seconds=CONFIG.get("genetic_algorithm", {})
                .get("resource_monitor", {})
                .get("interval_seconds", 30),
                reserve_cpu_frac=CONFIG.get("genetic_algorithm", {})
                .get("resource_monitor", {})
                .get("reserve_cpu_frac", 0.15),
                reserve_mem_frac=CONFIG.get("genetic_algorithm", {})
                .get("resource_monitor", {})
                .get("reserve_mem_frac", 0.15),
                min_procs=CONFIG.get("genetic_algorithm", {}).get("resource_monitor", {}).get("min_procs", 1),
                max_procs=CONFIG.get("genetic_algorithm", {}).get("resource_monitor", {}).get("max_procs", None),
                min_gens_before_update=CONFIG.get("genetic_algorithm", {})
                .get("resource_monitor", {})
                .get("min_gens_before_update", 10),
                daemon=CONFIG.get("genetic_algorithm", {}).get("resource_monitor", {}).get("daemon", True),
            )  # Start resource monitor thread with configured parameters
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def finalize_ga_run(dataset_name, start_time, sweep_results):
    """
    Print timing information, log verbose results, send a completion Telegram message, and play the completion sound.

    Called after the population sweep completes to handle all post-sweep output and
    notification duties.  Verbose result printing is controlled by the execution.verbose
    config flag.

    :param dataset_name: Dataset name embedded in the completion notification.
    :param start_time: datetime.datetime start timestamp recorded before the sweep began.
    :param sweep_results: Dict of sweep results forwarded to verbose logging when enabled.
    :return: None
    """

    try:
        verbose = CONFIG.get("execution", {}).get("verbose", False)  # Read verbose flag from config
        if verbose and sweep_results:  # If verbose mode is on and results exist
            print(
                f"\n{BackgroundColors.GREEN}Detailed sweep results by population size:{Style.RESET_ALL}"
            )  # Print header
            for pop_size, result in sweep_results.items():
                print(f"  Pop {pop_size}: {len(result['runs'])} runs -> {result}")

        finish_time = datetime.datetime.now()  # Record finish time
        print(
            f"{BackgroundColors.GREEN}Start time:"
            f" {BackgroundColors.CYAN}{start_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{BackgroundColors.GREEN}Finish"
            " time:"
            f" {BackgroundColors.CYAN}{finish_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{BackgroundColors.GREEN}Execution"
            f" time: {BackgroundColors.CYAN}{calculate_execution_time(start_time, finish_time)}{Style.RESET_ALL}"
        )  # Print start, finish, and elapsed execution time
        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Program finished.{Style.RESET_ALL}"
        )  # Print completion banner

        send_telegram_message(
            TELEGRAM_BOT,
            [
                f"Genetic Algorithm feature selection completed for {dataset_name}. Execution time:"
                f" {calculate_execution_time(start_time, finish_time)}"
            ],
        )  # Send completion message with total execution time

        if CONFIG.get("execution", {}).get("play_sound", True):  # If sound enabled
            play_sound()  # Resolve paths before interpreter shutdown clears module globals.
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def run_genetic_algorithm(config=None, csv_path=None):
    """
    Execute genetic algorithm feature selection with provided configuration.
    This function is the main orchestration entry point for programmatic execution.

    :param config: Configuration dictionary (uses defaults if None)
    :param csv_path: Path to CSV dataset (uses config/default if None)
    :return: Dictionary with sweep results
    """

    sweep_lock = None
    try:
        csv_path = initialize_run_ga_config(config, csv_path)  # Resolve CONFIG, CPU_PROCESSES, and csv_path defaults

        n_generations, min_pop, max_pop, cxpb, mutpb, runs, skip_train, dataset_name = extract_ga_run_parameters(
            csv_path
        )  # Read all GA run parameters from CONFIG

        sweep_lock = acquire_sweep_lock(csv_path)

        start_time = log_ga_run_start(
            dataset_name
        )  # Print welcome banner, init Telegram, send start notification, record start time

        if skip_train:  # If skip training enabled
            should_return = handle_skip_train_if_model_exists(csv_path)  # Try loading existing model
            if should_return:  # If model loaded successfully
                return {}  # Exit early

        start_resource_monitor_if_enabled()  # Start background resource monitor when configured

        sweep_results = run_population_sweep(
            dataset_name,
            csv_path,
            n_generations=n_generations,
            min_pop=min_pop,
            max_pop=max_pop,
            cxpb=cxpb,
            mutpb=mutpb,
            runs=runs,
            progress_bar=None,
            sweep_lock=sweep_lock,
        )  # Execute population sweep across configured population size range and run count

        finalize_ga_run(
            dataset_name, start_time, sweep_results
        )  # Print timing, log verbose results, send completion notification, play optional completion sound

        return sweep_results  # Return sweep results
    except SweepLockError:
        raise
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics
    finally:
        if sweep_lock is not None:
            sweep_lock.release()


def main():
    """
    Main function for CLI execution. Initializes configuration and executes GA.

    :return: None
    """
    if __name__ == "__main__":
        preflight_table_images()  # Verify image output before expensive computation.

    try:
        global CONFIG, logger, CURRENT_RUNTIME_PROCESS_NAME  # Declare global variables

        cli_args = parse_cli_args()  # Parse command-line arguments

        CONFIG = initialize_config(
            config_path=cli_args.config if hasattr(cli_args, "config") else None, cli_args=cli_args
        )  # Initialize merged configuration
        set_runtime_process_name(
            getattr(cli_args, "process_name", None), script_path=__file__, config=CONFIG
        )  # Re-apply with merged config so config.yaml can override only when CLI omitted the process name.
        CURRENT_RUNTIME_PROCESS_NAME = resolve_runtime_process_name(
            getattr(cli_args, "process_name", None), script_path=__file__, config=CONFIG
        )  # Preserve one exact resolved runtime title for child workers.

        logger = initialize_logger(CONFIG)  # Initialize logger with configuration

        global CPU_PROCESSES  # Declare global CPU_PROCESSES
        with global_state_lock:  # Thread-safe initialization
            CPU_PROCESSES = CONFIG["genetic_algorithm"]["multiprocessing"][
                "cpu_processes"
            ]  # Set initial CPU processes from config

        if (
            hasattr(cli_args, "csv_path") and cli_args.csv_path
        ):  # If CSV path provided via CLI, use it; otherwise, use config or default
            csv_path = cli_args.csv_path  # Use CSV path from CLI arguments if provided
        else:  # If no CSV path provided via CLI, verify config and then default
            csv_path = CONFIG.get("paths", {}).get("csv_path")  # Use CSV path from config if available
        if not csv_path:  # If no CSV path provided via CLI or config, use default
            csv_path = "./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv"  # Default CSV path

        run_genetic_algorithm(config=CONFIG, csv_path=csv_path)  # Run genetic algorithm with configuration
    except SweepLockError:
        raise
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
    except SweepLockError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(75 if isinstance(error, SweepLockBusy) else 78) from None
    except KeyboardInterrupt:  # User-initiated interrupt
        try:  # Attempt friendly shutdown notification on interrupt
            print("Execution interrupted by user (KeyboardInterrupt)")  # Inform terminal about user interrupt
            send_telegram_message(
                TELEGRAM_BOT, ["Genetic Algorithm execution interrupted by user (KeyboardInterrupt)"]
            )  # Notify via Telegram
        except Exception:  # Ignore notification failures during interrupt handling
            pass  # Continue to cleanup even if notification fails
        try:  # Attempt to flush/close logger for clean logs on interrupt
            if (
                "logger" in globals() and globals().get("logger") is not None
            ):  # Verify logger existence to avoid attribute errors
                try:  # Try flushing and closing logger
                    globals()["logger"].flush()  # Flush logger buffer
                    globals()["logger"].close()  # Close logger handle
                except Exception:  # Ignore flush/close errors
                    pass  # Swallow to continue shutdown
        except Exception:  # Ignore unexpected errors during logger cleanup
            pass  # Swallow to continue shutdown
        raise  # Re-raise KeyboardInterrupt to allow upstream handling
    except BaseException as e:  # Catch everything (including SystemExit) and report
        try:  # Try to log and notify about the fatal error
            print(f"Fatal error: {e}")  # Print the exception message to terminal for logs
            tb_str = traceback.format_exc()  # Preserve full traceback string for local printing and inspection
            try:  # Send detailed exception via existing notifier (reuse implementation)
                send_exception_via_telegram(type(e), e, e.__traceback__)  # Use existing notifier to send full traceback
            except Exception:  # If telegram send fails, attempt to print the traceback as fallback
                try:  # Try printing fallback traceback
                    traceback.print_exc()  # Print full traceback to stderr as fallback
                except Exception:  # If even printing fails, swallow
                    pass  # Swallow to avoid masking original error
        except Exception:  # If notification preparation fails, attempt to print traceback
            try:  # Try printing traceback if preparation failed
                traceback.print_exc()  # Print traceback to stderr
            except Exception:  # If printing fails, swallow
                pass  # Swallow to avoid further errors
        try:  # Attempt to flush and close logger to preserve logs on fatal errors
            if "logger" in globals() and globals().get("logger") is not None:  # Verify logger exists
                try:  # Try to flush/close logger
                    globals()["logger"].flush()  # Flush logger buffer
                    globals()["logger"].close()  # Close logger handle
                except Exception:  # Ignore logger cleanup failures
                    pass  # Continue after best-effort cleanup
            else:  # Fallback if logger unavailable
                try:  # Try to flush/close sys.stdout if possible
                    if hasattr(sys.stdout, "flush"):  # Verify stdout flush
                        try:
                            sys.stdout.flush()  # Attempt to flush stdout
                        except Exception:  # Ignore flush errors
                            pass  # Continue cleanup
                    if hasattr(sys.stdout, "close"):  # Verify stdout close
                        try:
                            sys.stdout.close()  # Attempt to close stdout
                        except Exception:  # Ignore close errors
                            pass  # Continue cleanup
                except Exception:  # Ignore any errors while handling stdout
                    pass  # Continue after best-effort cleanup
        except Exception:  # Ignore any logger cleanup failures
            pass  # Continue to re-raise after best-effort cleanup
        exit_if_memory_exhaustion(e)
        raise  # Re-raise exception to preserve exit semantics
