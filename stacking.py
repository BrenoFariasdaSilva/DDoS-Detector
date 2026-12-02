"""
================================================================================
Individual and Stacking Ensemble Classifier Evaluation Script (stacking.py)
================================================================================
Author      : Breno Farias da Silva
Created     : 2025-12-01
Description :
    Orchestrates evaluation of individual classifiers and a stacking ensemble
    across multiple feature sets derived from the project's feature-analysis
    artifacts (Genetic Algorithm, RFE, PCA). The script centralizes dataset
    loading, preprocessing, feature-set assembly, per-model evaluation and the
    export of consolidated CSV results for downstream analysis.

Core capabilities:
    - Automatic loading and sanitization of CSV datasets (NaN/infinite removal)
    - Integration of GA, RFE and PCA outputs to build alternative feature sets
    - Scaling, optional PCA projection and selective feature subsetting
    - Evaluation of many classifiers (RF, SVM, XGBoost, LightGBM, etc.) and a
        stacking meta-classifier combining their predictions
    - Calculation of standard metrics (accuracy, precision, recall, F1) plus
        FPR/FNR and elapsed-time reporting
    - Export of `Stacking_Classifier_Results.csv` including `features_list`
        and hardware metadata for reproducibility
    - Utilities to discover feature-analysis files at file, parent or dataset level

Usage:
    - Configure `DATASETS` mapping or call `main()` directly.
    - Run: `python3 stacking.py` or via the repository Makefile target.

Outputs:
    - `Stacking_Classifier_Results.csv` (per-dataset `Feature_Analysis/` directory)
    - Terminal logs, optional Telegram notifications and sound on completion

Notes & conventions:
    - Input CSVs are expected under `Datasets/<DatasetName>/...` and the last
        column conventionally contains the target variable.
    - Feature-analysis artifacts are expected under `.../Feature_Analysis/`:
        `Genetic_Algorithm_Results.csv`, `RFE_Run_Results.csv`, `PCA_Results.csv`.
    - Defaults assume CSV input; Parquet support can be added as needed.
    - Toggle `VERBOSE = True` for additional diagnostic output.

Execution Modes:
    - `separate_files`: Separate files evaluation where every attack is treated as
        a single positive class and non-attack as negative.
    - `combined_files`: Combined files evaluation where each distinct attack type
        is treated as its own class label for per-attack evaluation.
    - `both`: Run both `separate_files` and `combined_files` evaluations; outputs are
        written under separate subfolders (`separate_files` and `combined_files`).
    - Default: `both` (configurable via CLI or `CONFIG['execution']['execution_mode']`).

TODOs:
    - Add CLI argument parsing for dataset paths and runtime flags.
    - Add native Parquet support and safer large-file streaming.
    - Add voting ensemble baseline and parallelize per-feature-set evaluations.

Dependencies:
    - Python >= 3.8
    - pandas, numpy, scikit-learn, colorama, lightgbm, xgboost
    - Optional: telegram_bot for notifications
"""
if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle
        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass


from utils import notification_context
from utils import dataset_preprocessing as dataset_preprocessing
from utils import dataset_readers
from utils import label_detection
from utils import file_discovery
from utils import feature_names
from utils import resource_reporting
from utils import dataframe_reporting
from utils import runtime_logging
from utils import configuration
import arff  # Liac-arff, used to load ARFF files
import argparse  # For parsing command-line arguments
import ast  # For safely evaluating Python literals
import atexit  # For playing a sound when the program finishes
import concurrent.futures  # For parallel execution
import copy  # For isolating per-run configuration without mutating caller state
from contextlib import contextmanager  # For scoped cache file locking across threads and processes
import ctypes  # For configuring Linux feature workers to terminate with their coordinator
from utils import runtime_timing
from utils import dataset_paths
from utils import numeric_formatting
from utils import run_metadata
from utils import figure_export
from utils.table_images import preflight_table_images, render_table_image  # Shared venv-local browser setup and PNG export
import datetime  # For getting the current date and time
import fcntl  # For coordinating stacking artifact loads and atomic replacements on Linux
import gc  # For explicit garbage collection to reclaim memory from deleted objects
import glob  # For file pattern matching
import hashlib  # Build stable digests for compact classifier metadata
import json  # Import json for handling JSON strings within the CSV
import lightgbm as lgb  # For LightGBM model  # noqa: F401 (runtime dependency)
import math  # For mathematical operations
import matplotlib  # For plotting configuration
matplotlib.use('Agg')  # Use non-interactive backend for server environments
import matplotlib.pyplot as plt  # For creating t-SNE visualization plots
import multiprocessing as mp  # For process-isolated explainability execution  # noqa: F401 (runtime dependency)
import numpy as np  # Import numpy for numerical operations
import optuna  # For Bayesian hyperparameter optimization (AutoML)
import os  # For running a command in the terminal
import pandas as pd  # Import pandas for data manipulation
import pickle  # For loading PCA objects
import platform  # For getting the operating system name
import psutil  # For verifying system RAM
import queue as queue_module  # For queue timeout exceptions from explainability status channels
import re  # For regular expressions
import seaborn as sns  # For generating feature usage heatmaps
import shutil  # For removing temporary feature-source spill directories
import signal  # For selecting the feature-worker parent-death signal
import shap as shap  # For SHAP explainability analysis
import subprocess  # For running small system commands (sysctl/wmic)
import sys  # For system-specific parameters and functions
import telegram_bot as telegram_module  # For setting Telegram prefix and device info
import threading  # For low-overhead training RAM sampling
import time  # For measuring execution time
import tempfile  # For atomic cache file writes using temp-file and rename strategy
import traceback  # For formatting and printing exception tracebacks
import tracemalloc  # Capture optional Python allocation snapshots at phase boundaries
import uuid  # Generate collision-resistant watcher run identifiers
import yaml  # Import YAML library
from colorama import Style  # For terminal text styling
from fractions import Fraction  # For exact class-proportional synthetic quota arithmetic
from joblib import dump, load as load  # For exporting and loading trained models and scalers
from classifiers import catalog as classifier_catalog
from classifiers import random_forest as random_forest_classifier
from utils.stacking.gradient_profile import fit_gradient_profiled as fit_gradient_profiled
from classifiers.gradient_boosting import fit_exact as fit_gradient_training  # noqa: F401 (runtime dependency)
from utils.stacking.gradient_training import validate_gradient_training_workers
from classifiers.gradient_boosting import gradient_prediction_rows, predict_gradient_bounded
from utils.stacking.gradient_prediction import validate_gradient_prediction_rows
from classifiers.knn import predict_exact as predict_knn
from classifiers.random_forest import predict_exact as predict_random_forest
from utils.stacking.random_forest_prediction import resolve_rf_prediction_settings, validate_rf_prediction_workers
from utils.stacking.gradient_capacity import gradient_feature_fit_cap as gradient_feature_fit_cap
from utils.stacking.worker_resources import WorkerResourceSampler, worker_instant_snapshot
from utils.stacking.disk_arrays import DiskSyntheticSource as DiskSyntheticSource, allocate_matrix, copy_matrix as copy_matrix, merge_scaled_training as merge_scaled_training
from utils.stacking.combined_data import CombinedDatasetSession as CombinedDatasetSession, CombinedRunSplits as CombinedRunSplits, source_signatures as source_signatures
from utils.stacking.disk_forest import DiskForestTrees as DiskForestTrees, append_tree as append_tree, is_disk_forest, load_classifier_bundle as load_classifier_bundle, write_disk_forest_bundle
from lime.lime_tabular import LimeTabularExplainer as LimeTabularExplainer  # Import LIME library
from Logger import Logger, SAO_PAULO_TIMEZONE_NAME  # For process-safe São Paulo timestamped runtime logging
from pathlib import Path  # For handling file paths
from scipy.io import arff as scipy_arff  # Used to read ARFF files
from sklearn.base import clone  # Clone estimator prototypes before each atomic fit
from zoneinfo import ZoneInfo  # Format ETA finish timestamps in Sao Paulo local time
from sklearn.decomposition import PCA  # For Principal Component Analysis
from sklearn.ensemble import (  # For ensemble models
    ExtraTreesClassifier as ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.inspection import permutation_importance as permutation_importance  # Import permutation importance
from sklearn.linear_model import LogisticRegression as LogisticRegression  # For logistic regression model
from sklearn.manifold import TSNE as TSNE  # For t-SNE dimensionality reduction
from sklearn.metrics import (  # For performance metrics
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split  # For splitting the dataset and CV
from sklearn.neighbors import KNeighborsClassifier as KNeighborsClassifier, NearestCentroid as NearestCentroid  # For k-nearest neighbors model
from sklearn.neural_network import MLPClassifier as MLPClassifier  # For neural network model
from sklearn.preprocessing import LabelEncoder, StandardScaler  # For label encoding and feature scaling
from sklearn.svm import SVC as SVC  # For Support Vector Machine model
from sklearn.tree import DecisionTreeClassifier as DecisionTreeClassifier  # For Decision Tree classifier model
from telegram_bot import TelegramBot, send_exception_via_telegram, send_telegram_message, setup_global_exception_hook  # For sending progress messages to Telegram
from threadpoolctl import threadpool_limits as threadpool_limits  # For narrowly limiting BLAS and OpenMP threads during feature extraction
from tqdm import tqdm  # For progress bars
from typing import (  # For optional and collection typing hints.
    Any, Callable, Dict, Iterator, Optional, List, Set as Set, Tuple, cast,  # Preserve existing annotations.
)
from xgboost import XGBClassifier as XGBClassifier  # For XGBoost classifier
from ft_transformer import FTTransformerClassifier as FTTransformerClassifier  # Import the standalone sklearn-compatible FT-Transformer classifier
from tabular_resnet import TabularResNetClassifier as TabularResNetClassifier  # Import the standalone sklearn-compatible Tabular ResNet classifier
from resnet18 import ResNet18Classifier as ResNet18Classifier  # Import the standalone sklearn-compatible one-dimensional ResNet18 classifier
from autoencoder import AutoencoderClassifier as AutoencoderClassifier  # Import the standalone sklearn-compatible supervised Autoencoder classifier
from lstm import LSTMClassifier as LSTMClassifier  # Import the standalone sklearn-compatible supervised LSTM sequence classifier
from training_progress import DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES, TrainingProgress, XGBoostProgressCallback as XGBoostProgressCallback, format_training_combination_fields, format_training_combination_prefix, format_training_feature_set, interactive_terminal_attached  # Import reusable training progress infrastructure.
from utils.stacking.shap import aggregate_mean_shap_importance as aggregate_mean_shap_importance, build_kernel_explainer, build_shap_progress_description as build_shap_progress_description, compute_shap_values_with_context as compute_shap_values_with_context, create_shap_progress_wrapper, describe_raw_shap_result, get_shap_prediction_function as get_shap_prediction_function, normalize_shap_output as normalize_shap_output, resolve_model_class_count as resolve_model_class_count, resolve_shap_progress_target, sample_shap_test_data as sample_shap_test_data, select_shap_explainer as select_shap_explainer, supports_predict_proba  # Re-export stateless SHAP utilities.
from utils.hpo_stacking import (SCOPED as HPO_SCOPED, DEFAULT_POLICY as HPO_DEFAULT_POLICY,  # noqa: F401 (runtime dependency)
                                SCOPED_POLICIES as HPO_SCOPED_POLICIES, POLICIES as HPO_POLICIES,
                                active_context as hpo_active_context, read_rows as read_hpo_rows,  # noqa: F401 (runtime dependency)
                                select_scoped_rows as select_scoped_rows, audited_pca_count as audited_pca_count, parameter_sources as parameter_sources, result_sources,
                                read_legacy_rows, legacy_context as legacy_context, scope_legacy_models as scope_legacy_models)
from utils.stacking import combined_orchestration
from utils.stacking import dataset_evaluation
from utils.stacking import worker_lifecycle
from utils.stacking import classifier_execution
from utils.stacking import reporting_pipeline
from utils.stacking import explainability_pipeline
from utils.stacking import model_artifacts
from utils.stacking import cache_storage
from utils.stacking import preprocessing_pipeline
from utils.stacking import defaults
from utils.stacking import cli_config
from utils.stacking import dataset_metadata
from utils.stacking import notifications
from utils.stacking import feature_sets
from utils.stacking import augmentation_selection
from utils.stacking import evaluation_metrics
from utils.stacking import result_serialization
from utils.stacking import worker_status
from utils.stacking import runtime_planning
from utils.stacking import artifact_context
from utils.stacking.planning import models_for_feature as models_for_feature, FEATURE_SET_WORKER_KEYS, build_evaluation_plan as build_evaluation_plan, build_feature_process_metadata as build_feature_process_metadata, resolve_feature_set_worker_key, retain_stacking_classifier_plan as retain_stacking_classifier_plan  # Re-export pure evaluation planning utilities.
from utils.stacking.run_metrics import (  # Generate derived cross-run cache statistics outside stacking.py.
    write_run_metrics_summary as write_run_metrics_summary,  # Import the utility-owned summary writer.
)
from utils.execution_identity import assign_execution_id, ensure_execution_id  # For one top-level execution identity shared with workers
from classifiers.lstm import extract_lstm_row_metadata as extract_lstm_row_metadata, prepare_lstm_sequence_evaluation_inputs as prepare_lstm_sequence_evaluation_inputs  # noqa: E402
from utils.lstm_sequences import LSTMSequenceMetadataError, build_lstm_sequence_windows  # Build verified partition-local LSTM windows.
from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV, build_exact_oom_skip_rule, capture_oom_baseline as capture_oom_baseline, oom_kill_delta, recover_launch_command as recover_launch_command, schedule_detached_restart, transform_command_with_skip_rule  # Import focused OOM restart planning utilities.
from utils.process_name import resolve_runtime_process_name, set_runtime_process_name  # Apply optional htop-visible process identities.
from utils.runtime_registry import ACTIVE as REGISTRY_ACTIVE, COMPLETED as REGISTRY_COMPLETED, FAILED as REGISTRY_FAILED, RUNTIME_COMBINATION_REGISTRY, SKIPPED as REGISTRY_SKIPPED, STARTING as REGISTRY_STARTING  # Track runtime combination lifecycle in the coordinator.
from utils.skip_combinations import apply_only_combination_rules as apply_only_combination_rules, apply_skip_combination_rules as apply_skip_combination_rules, build_alias_lookup, compile_only_combination_rules, compile_skip_combination_rules, filter_models_for_plan_group as filter_models_for_plan_group, format_only_rules_for_info as format_only_rules_for_info, format_only_summary_line as format_only_summary_line, format_skip_rule_match_lines as format_skip_rule_match_lines, format_skip_rules_for_info as format_skip_rules_for_info, format_skip_rules_for_telegram as format_skip_rules_for_telegram, format_skip_summary_line as format_skip_summary_line, normalize_plan_augmentation_ratio  # Import reusable combination-rule parsing and plan filtering.
from utils.telegram_control import format_skip_ack, parse_skip_command  # Parse strict Telegram runtime control commands.


# Macros:
class BackgroundColors:  # Colors for the terminal
    CYAN = "\033[96m"  # Cyan
    GREEN = "\033[92m"  # Green
    YELLOW = "\033[93m"  # Yellow
    RED = "\033[91m"  # Red
    BOLD = "\033[1m"  # Bold
    UNDERLINE = "\033[4m"  # Underline
    CLEAR_TERMINAL = "\033[H\033[J"  # Clear the terminal


# Global Configuration Container:
CONFIG = {}  # Will be initialized by initialize_config() - holds all runtime settings

# Telegram Bot Setup:
TELEGRAM_BOT = None  # Global Telegram bot instance (initialized in setup_telegram_bot)
STACKING_FAILURE_TELEGRAM_IDENTITIES: set[str] = set()  # Track failure Telegram identities already emitted in this process
NEW_BEST_RESULTS_BY_DATASET: dict = {}  # Track best known F1 row per result dataset identity during this process
NEW_BEST_RESULTS_LOCK = threading.RLock()  # Serialize best-result updates across local notification paths
OOM_RESTART_SCHEDULED = False  # Track whether this coordinator has already scheduled an OOM restart.
CURRENT_RUNTIME_PROCESS_NAME = None  # Preserve one exact resolved runtime title for child-process reuse.

# Logger Setup:
logger = None  # Will be initialized in initialize_logger()
EXPLAINABILITY_PROCESSES: List[dict] = []  # Tracks process-isolated explainability jobs until finalization.
EXPLAINABILITY_RAM_THRESHOLD_PERCENT = 50.0  # Defines the strict RAM ceiling for asynchronous explainability dispatch.
TRAINING_RAM_SAMPLE_INTERVAL_SECONDS = 1.0  # Defines the classifier training RAM polling interval.
EXPLAINABILITY_PROCESS_START_TIMEOUT_SECONDS = 10.0  # Defines the maximum wait for child initialization status.
EXPLAINABILITY_PROCESS_JOIN_TIMEOUT_SECONDS = 5.0  # Defines bounded join polling for live explainability children.
MEMORY_WATCHER_PROCESS: Optional[subprocess.Popen] = None  # Holds the single watcher sidecar process for this stacking run
MEMORY_WATCHER_RUN_DIR: Optional[str] = None  # Holds the unique watcher output directory for this stacking run
MEMORY_WATCHER_PHASE_STATE_PATH: Optional[str] = None  # Holds the atomic phase-state path shared with the watcher
MEMORY_WATCHER_EVENT_COUNTER = 0  # Counts emitted phase-state events for watcher ordering
MEMORY_WATCHER_TRACEMALLOC_PREVIOUS: Optional[tracemalloc.Snapshot] = None  # Holds previous tracemalloc snapshot for concise diffs
MEMORY_WATCHER_FINALIZED = False  # Prevents duplicate terminal watcher events
FEATURE_SOURCE_TEMP_DIRS: set = set()  # Tracks temporary feature-source directories created by this process
CACHE_THREAD_LOCKS: dict = {}  # Stores process-local cache locks by normalized destination path
CACHE_THREAD_LOCKS_GUARD = threading.Lock()  # Serializes process-local cache lock creation
LSTM_SOURCE_FILE_COLUMN = "__stacking_lstm_source_file"  # Reserved nonnumeric source identity for verified LSTM windows.
LSTM_ROW_ORDER_COLUMN = "__stacking_lstm_row_order"  # Reserved nonnumeric row chronology for verified LSTM windows.
COOPERATIVE_CANCEL_CLASSIFIERS = {"XGBoost", "LightGBM", "Gradient Boosting", "FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder", "LSTM"}  # Classifiers with public training boundaries used for active Telegram skip.
PHASE_RUNTIME_COLUMNS = ["preprocessing_time_s", "feature_selection_time_s", "hyperparameter_optimization_time_s", "training_time_s", "inference_time_s"]  # Define phase runtime result columns in seconds.
HISTORICAL_MODEL_RECOVERY_OUTCOMES: dict = {}  # Memoize successful and rejected historical model recovery outcomes for this process.
HISTORICAL_EVALUATION_SPLITS: dict = {}  # Reuse lightweight historical test indices and encoded labels for this process.
HISTORICAL_MODEL_ARTIFACT_METADATA: dict = {}  # Reuse dataset-local model metadata discovered after relevant cache rows are loaded.
HISTORICAL_MODEL_PROVENANCE_ATTEMPTS: set = set()  # Prevent repeated metadata-only recovery attempts for the same loaded historical result.

# Scoped to one persistent feature-worker process: cache rows are read only, never rewritten for reporting.
ACTIVE_METRIC_COMPARISON_BASELINES = None

class RuntimeSkipRequested(Exception):
    """Raised inside a worker when a Telegram skip wins before persistence."""


# Functions Definitions:


def is_lstm_metadata_column(column_name: Any) -> bool:
    """Return whether a column is reserved for LSTM sequence metadata."""

    return str(column_name) in {LSTM_SOURCE_FILE_COLUMN, LSTM_ROW_ORDER_COLUMN}


def feature_columns_without_lstm_metadata(columns: Any) -> List[Any]:
    """Remove reserved LSTM metadata columns from feature identities."""

    return [column for column in list(columns) if not is_lstm_metadata_column(column)]


def assert_predictive_feature_schema(feature_names: Any, context: str, expected_width: Optional[int] = None) -> List[Any]:
    """Reject sequence-only metadata in predictive schemas instead of silently changing trained-model identity."""

    names = list(feature_names)
    reserved = [str(name) for name in names if is_lstm_metadata_column(name)]
    if reserved:
        raise ValueError(f"{context}: reserved LSTM sequence metadata must not be predictive features: {reserved}")
    if expected_width is not None and len(names) != int(expected_width):
        raise ValueError(f"{context}: feature name count {len(names)} differs from model matrix width {expected_width}")
    return names


def normalize_result_feature_metadata(row: dict) -> dict:
    """Exclude reserved sequence metadata from verified classifier feature descriptions.

    :param row: Existing result or cache row containing feature metadata.
    :return: A normalized copy without modifying historical model measurements.
    """

    normalized = dict(row)  # Keep the input record unchanged.
    for column in ("features_list", "top_features"):  # Normalize both canonical and duplicate feature metadata.
        raw = normalized.get(column)  # Read the existing serialized or materialized feature list.
        if not isinstance(raw, (list, tuple, str)):  # Preserve absent and unsupported legacy values.
            continue  # Leave unrelated metadata unchanged.
        try:  # Decode JSON feature lists without interpreting arbitrary strings as code.
            parsed = json.loads(raw) if isinstance(raw, str) else list(raw)  # Preserve feature order.
        except (TypeError, ValueError):  # Preserve unrecognized legacy serialization.
            continue  # Avoid destructive reconstruction of unfamiliar feature data.
        if not isinstance(parsed, list) or not all(isinstance(name, str) for name in parsed):  # Require a genuine ordered name list.
            continue  # Retain unrelated serialized values unchanged.
        features = feature_columns_without_lstm_metadata(parsed)  # Exclude only the two reserved LSTM metadata names.
        if len(features) == len(parsed):  # Avoid rewriting unaffected historical feature fields.
            continue  # Preserve original field representation.
        reported_count = normalized.get("n_features")  # Read the historical measured feature count.
        try:  # Require a trustworthy count before rewriting an existing completed result.
            numeric_count = int(reported_count)  # Interpret the count without changing it.
        except (ValueError, TypeError, OverflowError):  # Leave ambiguous historical rows unchanged.
            continue  # Do not fabricate a feature count.
        if numeric_count != len(features):  # A model may actually have consumed the metadata columns.
            continue  # Preserve incompatible historical results for explicit investigation.
        normalized[column] = json.dumps(features) if isinstance(raw, str) else features  # Preserve the serialized field type.
    return normalized  # Return safely corrected metadata with metrics and counts unchanged.


def is_lstm_classifier_name(model_name: Any) -> bool:
    """Return whether the active classifier identity is the supervised LSTM."""

    return str(model_name) == "LSTM"


def classifier_feature_count(features: Any, fallback: Optional[Any] = None) -> Optional[int]:
    """Return the model feature axis width for 2D tabular or 3D sequence inputs."""

    if hasattr(features, "shape") and len(features.shape) > 1:
        return int(features.shape[-1])
    return fallback


def get_memory_watcher_config(config: Optional[dict] = None) -> dict:  # Resolve memory watcher configuration
    """
    Resolve the memory watcher configuration with safe defaults.

    :param config: Runtime configuration dictionary.
    :return: Memory watcher configuration dictionary.
    """

    if config is None:  # Use global configuration when none is provided
        config = CONFIG  # Read global configuration
    default_cfg = {"enabled": False, "sample_interval_seconds": 2, "system_memory_threshold_percent": 90, "process_rss_threshold_gb": None, "capture_process_tree": True, "capture_tracemalloc": False, "tracemalloc_frame_depth": 25, "output_directory": "Logs/Memory_Watch", "keep_watcher_after_target_exit_seconds": 5}  # Define watcher defaults
    runtime_cfg = config.get("memory_watcher", {}) if isinstance(config, dict) else {}  # Read configured watcher section
    if isinstance(runtime_cfg, dict):  # Merge configured watcher values
        default_cfg.update(runtime_cfg)  # Apply runtime watcher overrides
    return default_cfg  # Return resolved watcher configuration


def memory_watcher_enabled(config: Optional[dict] = None) -> bool:  # Resolve watcher enabled flag
    """
    Return whether the memory watcher is enabled.

    :param config: Runtime configuration dictionary.
    :return: True when the watcher is enabled.
    """

    cfg = get_memory_watcher_config(config)  # Read resolved watcher configuration
    return bool(cfg.get("enabled", False))  # Return enabled state


def sanitize_memory_watcher_value(value: Any, depth: int = 0) -> Any:  # Normalize compact watcher metadata
    """
    Convert values into compact JSON-safe metadata for the watcher state file.

    :param value: Value to normalize.
    :param depth: Current recursion depth.
    :return: JSON-safe compact value.
    """

    if depth > 4:  # Bound nested metadata depth
        return str(value)  # Return string representation at depth limit
    if value is None or isinstance(value, (str, int, float, bool)):  # Preserve simple JSON scalars
        return value  # Return scalar unchanged
    if isinstance(value, Path):  # Normalize pathlib paths
        return str(value)  # Return path string
    if isinstance(value, np.generic):  # Normalize NumPy scalar values
        return value.item()  # Return Python scalar value
    if isinstance(value, (list, tuple, set)):  # Normalize bounded sequences
        return [sanitize_memory_watcher_value(item, depth + 1) for item in list(value)[:60]]  # Return compact list metadata
    if isinstance(value, dict):  # Normalize bounded mappings
        return {str(k): sanitize_memory_watcher_value(v, depth + 1) for k, v in list(value.items())[:80]}  # Return compact mapping metadata
    return str(value)  # Return safe string representation


def get_classifier_n_jobs(model: Any) -> Optional[Any]:  # Read estimator n_jobs setting when exposed
    """
    Read an estimator n_jobs parameter when it exists.

    :param model: Estimator object.
    :return: n_jobs value or None.
    """

    try:  # Read estimator parameters safely
        if hasattr(model, "get_params"):  # Use sklearn-style parameter access when available
            params = model.get_params(deep=False)  # Read shallow estimator parameters
            if isinstance(params, dict) and "n_jobs" in params:  # Detect exposed n_jobs parameter
                return params.get("n_jobs")  # Return n_jobs parameter
    except Exception:  # Keep metadata best-effort
        return None  # Return unavailable n_jobs value
    return None  # Return unavailable n_jobs value


def get_classifier_params_digest(model: Any) -> dict:  # Build stable classifier parameter digest
    """
    Build a stable digest for estimator parameters without storing models or arrays.

    :param model: Estimator object.
    :return: Digest metadata dictionary.
    """

    try:  # Read and normalize estimator parameters
        params = model.get_params(deep=False) if hasattr(model, "get_params") else {}  # Read shallow parameters when available
        normalized = sanitize_memory_watcher_value(params)  # Normalize parameter values for JSON
        encoded = json.dumps(normalized, sort_keys=True, default=str)  # Serialize normalized parameters
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()  # Compute stable parameter digest
        return {"digest": digest, "parameter_count": len(params) if isinstance(params, dict) else None}  # Return compact digest metadata
    except Exception as exc:  # Keep diagnostics from interrupting training
        digest = hashlib.sha256(str(model).encode("utf-8", errors="replace")).hexdigest()  # Compute fallback digest from model string
        return {"digest": digest, "parameter_count": None, "error": str(exc)}  # Return fallback digest metadata


def read_system_ram_percent() -> float:
    """
    Read current system RAM usage percentage.

    :return: Current system RAM usage percentage.
    """

    return resource_reporting.read_system_ram_percent(psutil)


def sample_training_ram_usage(stop_event: threading.Event, samples: List[float], interval_seconds: float) -> None:
    """
    Sample system RAM usage until classifier training stops.

    :param stop_event: Event used to stop RAM sampling.
    :param samples: Mutable list receiving RAM usage percentages.
    :param interval_seconds: Sampling interval in seconds.
    :return: None.
    """

    resource_reporting.sample_ram(stop_event, samples, interval_seconds, read_system_ram_percent)


def start_training_ram_monitor(interval_seconds: float) -> dict:
    """
    Start low-overhead RAM sampling for one classifier training period.

    :param interval_seconds: Sampling interval in seconds.
    :return: Monitor state dictionary used to stop sampling.
    """

    return resource_reporting.start_ram_monitor(
        interval_seconds, read_system_ram_percent, sample_training_ram_usage, threading,
    )


def stop_training_ram_monitor(monitor: Optional[dict]) -> dict:
    """
    Stop RAM sampling and summarize one classifier training period.

    :param monitor: Monitor state dictionary returned by start_training_ram_monitor.
    :return: Dictionary containing latest, average, sample count, and thread state.
    """

    return resource_reporting.stop_ram_monitor(
        monitor, read_system_ram_percent, TRAINING_RAM_SAMPLE_INTERVAL_SECONDS, threading,
    )


def log_training_phase(feature_set: Optional[str], classifier_name: str, phase: str, status: str, hyperparameters_enabled: Optional[bool] = None, augmentation_ratio: Optional[float] = None) -> None:  # Emit one durable classifier phase record
    """
    Emit one classifier lifecycle phase record to the active logger.

    :param feature_set: Feature-set name or artifact label.
    :param classifier_name: Classifier identity shown in progress output.
    :param phase: Lifecycle phase name.
    :param status: Current phase status.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active, or None outside an evaluation combination.
    :param augmentation_ratio: Authoritative augmentation ratio, or None for original data.
    :return: None.
    """

    try:  # Keep lifecycle reporting failures from affecting classifier execution.
        if hyperparameters_enabled is not None and str(status) == "Started":  # Suppress normal combination-start phase rows in favor of recurring active ETA rows.
            return  # Preserve standalone AutoML phase starts while hiding classifier-combination start chatter.
        feature_label = format_training_feature_set(feature_set)  # Normalize the feature-set label for detached logs.
        combination_fields = format_training_combination_fields(hyperparameters_enabled, augmentation_ratio)  # Format explicit evaluation metadata when supplied.
        resource_suffix = format_training_resource_suffix(worker_instant_snapshot(), allow_worker_cpu=False)  # Resolve already-collected resource suffix.
        print(f"[TRAINING] Feature Set: {feature_label} | Classifier: {classifier_name}{combination_fields} | Phase: {phase} | Status: {status} | PID: {os.getpid()}{resource_suffix}")  # Write one contextual newline-delimited phase record.
        sys.stdout.flush()  # Flush the phase record immediately for detached SSH runs.
    except Exception:  # Ignore an unavailable output stream during lifecycle reporting.
        return  # Preserve the caller's training, prediction, metric, or persistence semantics.


def build_training_progress(feature_set: Optional[str], classifier_name: str, total_units: Optional[int] = None, unit_label: Optional[str] = None, heartbeat: bool = False, config: Optional[dict] = None, hyperparameters_enabled: Optional[bool] = None, augmentation_ratio: Optional[float] = None, eta_callback: Optional[Callable[[str, Optional[float]], None]] = None, estimated_total_seconds: Optional[float] = None, local_combination_index: Optional[int] = None, local_combination_total: Optional[int] = None, active_workers_callback: Optional[Callable[[], str]] = None, previous_run_duration_label: str = "unavailable", eta_pending_run_experiments_label: str = "unavailable") -> TrainingProgress:  # Build one progress scope from experiment context
    """
    Build one reusable training progress scope from experiment configuration.

    :param feature_set: Feature-set name or artifact label.
    :param classifier_name: Classifier identity shown in progress output.
    :param total_units: Exact public training-unit total when available.
    :param unit_label: Public training-unit label when available.
    :param heartbeat: Whether to emit low-frequency active heartbeats.
    :param config: Configuration dictionary using global CONFIG when None.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active, or None outside an evaluation combination.
    :param augmentation_ratio: Authoritative augmentation ratio, or None for original data.
    :param eta_callback: Optional callback receiving the first emitted nonfinal ETA label.
    :param estimated_total_seconds: Optional historical total duration for heartbeat-only ETA.
    :param previous_run_duration_label: Persisted earlier run duration label.
    :param eta_pending_run_experiments_label: Historical duration sum for pending run experiments.
    :return: Configured TrainingProgress instance.
    """

    active_config = config if config is not None else CONFIG  # Resolve experiment configuration without exposing it to the reusable module.
    configured_minutes = active_config.get("evaluation", {}).get("training_progress_interval_minutes", DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES) if isinstance(active_config, dict) else DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES  # Read the single minutes-based progress interval with the built-in fallback.
    interval_minutes = validate_training_progress_interval_minutes(configured_minutes)  # Validate direct and merged runtime configurations at the reporter boundary.
    interval_seconds = interval_minutes * 60.0  # Convert minutes to seconds once before entering the seconds-based timing implementation.
    resource_sampler = WorkerResourceSampler()
    resource_suffix_callback = lambda: f"{active_workers_callback() if active_workers_callback is not None else ''}{format_training_resource_suffix(resource_sampler.sample(), allow_worker_cpu=True)}"  # Read active worker count and already-collected resource data for progress rows.
    return TrainingProgress(feature_set, classifier_name, calculate_execution_time, output_stream=sys.stdout, total_units=total_units, unit_label=unit_label, heartbeat=heartbeat, report_interval_seconds=interval_seconds, hyperparameters_enabled=hyperparameters_enabled, augmentation_ratio=augmentation_ratio, eta_callback=eta_callback, resource_suffix_callback=resource_suffix_callback, estimated_finish_suffix_callback=format_estimated_finish_time_suffix, estimated_total_seconds=estimated_total_seconds, local_combination_index=local_combination_index, local_combination_total=local_combination_total, previous_run_duration_label=previous_run_duration_label, eta_pending_run_experiments_label=eta_pending_run_experiments_label)  # Pass required progress and combination context explicitly.


get_random_forest_tree_memory = random_forest_classifier.get_random_forest_tree_memory


def fit_classifier_with_progress(model: Any, X_train: Any, y_train: Any, feature_set: Optional[str], classifier_name: str, config: Optional[dict] = None, fit_kwargs: Optional[dict] = None, hyperparameters_enabled: Optional[bool] = None, augmentation_ratio: Optional[float] = None, eta_callback: Optional[Callable[[str, Optional[float]], None]] = None, estimated_total_seconds: Optional[float] = None, cancellation_checker: Optional[Callable[[], bool]] = None, local_combination_index: Optional[int] = None, local_combination_total: Optional[int] = None, active_workers_callback: Optional[Callable[[], str]] = None, previous_run_duration_label: str = "unavailable", eta_pending_run_experiments_label: str = "unavailable", forest_dataset_file: Optional[str] = None) -> Any:  # Fit one estimator with safe progress reporting
    """Delegate to :func:`classifier_execution.fit_classifier_with_progress` with the active runtime."""
    return classifier_execution.fit_classifier_with_progress(
        model, X_train, y_train, feature_set, classifier_name, config, fit_kwargs, hyperparameters_enabled,
        augmentation_ratio, eta_callback, estimated_total_seconds, cancellation_checker,
        local_combination_index, local_combination_total, active_workers_callback,
        previous_run_duration_label, eta_pending_run_experiments_label, forest_dataset_file,
        _runtime=sys.modules[__name__],
    )


def store_training_ram_stats(stats_holder: Optional[dict], stats: dict) -> None:
    """
    Store RAM statistics in the caller-owned classifier state holder.

    :param stats_holder: Mutable state holder supplied by the classifier loop.
    :param stats: RAM statistics produced by stop_training_ram_monitor.
    :return: None.
    """

    if stats_holder is not None:  # Preserve optional caller state ownership.
        stats_holder.clear()  # Remove stale classifier RAM values before storing this classifier's values.
        stats_holder.update(stats)  # Store the RAM statistics for the matching classifier.


def resolve_training_ram_percent(stats: Optional[dict], key: str) -> Optional[float]:
    """
    Resolve one RAM percentage value from classifier training statistics.

    :param stats: RAM statistics dictionary for one classifier.
    :param key: Statistic key to read.
    :return: RAM percentage value, or None when unavailable.
    """

    if not isinstance(stats, dict):  # Treat missing or invalid statistics as unavailable.
        return None  # Return unavailable percentage.
    value = stats.get(key)  # Read the requested RAM statistic.
    if value is None:  # Treat missing values as unavailable.
        return None  # Return unavailable percentage.
    return float(value)  # Return the RAM percentage as a float.


def format_ram_percent(value: Optional[float]) -> str:
    """
    Format a RAM percentage value for logs.

    :param value: RAM percentage value.
    :return: Formatted RAM percentage string.
    """

    if value is None:  # Render unavailable values explicitly.
        return "unavailable"  # Return the unavailable marker.
    return f"{float(value):.2f}%"  # Return RAM usage formatted with two decimal places.


def read_latest_training_resource_snapshot(config: Optional[dict] = None) -> dict:  # Read the newest watcher resource row without sampling.
    """
    Read the newest already-collected watcher resource row.

    :param config: Runtime configuration dictionary.
    :return: Latest resource snapshot mapping, or an empty mapping.
    """

    try:  # Keep resource suffix retrieval best-effort.
        cfg = config if isinstance(config, dict) else CONFIG  # Resolve active configuration without requiring callers to pass it.
        watcher_cfg = cfg.get("memory_watcher", {}) if isinstance(cfg, dict) else {}  # Read watcher configuration.
        run_dir = watcher_cfg.get("run_directory") or MEMORY_WATCHER_RUN_DIR  # Resolve existing watcher output directory.
        return resource_reporting.read_latest_snapshot(run_dir)
    except Exception:  # Preserve original messages when resource data is unavailable.
        return {}  # Return empty snapshot.


def format_training_resource_percent(value: Any) -> str:  # Format one resource percentage.
    """
    Format one resource percentage.

    :param value: Raw resource percentage value.
    :return: One-decimal percentage or unavailable.
    """

    return resource_reporting.format_percent(value)


def format_training_resource_gib(value: Any) -> str:  # Format one byte value as GiB.
    """
    Format one byte value as GiB.

    :param value: Raw byte count.
    :return: One-decimal GiB value or unavailable.
    """

    return resource_reporting.format_gib(value)


def format_training_resource_gib_number(value: Any) -> str:  # Format one byte value as a GiB number.
    """
    Format one byte value as a GiB number.

    :param value: Raw byte count.
    :return: One-decimal GiB number or unavailable.
    """

    return resource_reporting.format_gib_number(value, format_training_resource_gib)


def resolve_training_resource_value(snapshot: dict, *keys: str) -> Any:  # Resolve the first present resource value.
    """
    Resolve the first present resource metric.

    :param snapshot: Resource snapshot mapping.
    :param keys: Candidate metric keys.
    :return: First present value, or None.
    """

    return resource_reporting.first_resource_value(snapshot, *keys)


def format_training_resource_suffix(snapshot: Optional[dict] = None, allow_worker_cpu: bool = True) -> str:  # Format compact training resource suffix.
    """
    Format the compact training resource suffix from an existing snapshot.

    :param snapshot: Already-collected resource snapshot.
    :param allow_worker_cpu: Whether worker CPU should be displayed when present.
    :return: Delimiter-prefixed resource suffix.
    """

    return resource_reporting.stacking_suffix(
        snapshot, allow_worker_cpu, resolve=resolve_training_resource_value,
        percent=format_training_resource_percent, gib=format_training_resource_gib,
        gib_number=format_training_resource_gib_number,
    )


def format_active_workers_suffix(active_workers: Optional[Any], runnable_workers: Optional[Any]) -> str:
    """Format active worker count for training progress records."""

    if active_workers is None or runnable_workers is None:
        return ""
    return f" | Active Workers: {int(active_workers)}/{int(runnable_workers)}"


def format_estimated_finish_time_suffix(eta_seconds: Optional[float]) -> str:
    """Format ETA-derived finish timestamp in Sao Paulo time."""

    return runtime_timing.format_estimated_finish_time_suffix(
        eta_seconds, datetime_module=datetime, zone_info=ZoneInfo,
        timezone_name=SAO_PAULO_TIMEZONE_NAME,
    )


def build_memory_phase_metadata(config: Optional[dict] = None, **metadata: Any) -> dict:  # Build compact phase-state metadata
    """
    Build a compact phase-state record for the watcher.

    :param config: Runtime configuration dictionary.
    :param metadata: Phase-specific metadata values.
    :return: Phase-state metadata dictionary.
    """

    cfg = config if isinstance(config, dict) else CONFIG  # Resolve runtime configuration
    watcher_cfg = get_memory_watcher_config(cfg)  # Read watcher configuration
    event = {"run_id": watcher_cfg.get("run_id"), "main_pid": os.getpid(), "execution_mode": cfg.get("execution", {}).get("execution_mode") if isinstance(cfg, dict) else None, "watcher_run_dir": watcher_cfg.get("run_directory")}  # Build shared metadata base
    try:  # Add process/system memory snapshot only when watcher events are already being emitted
        process_info = psutil.Process(os.getpid()).memory_info()  # Read current process memory counters
        virtual_memory = psutil.virtual_memory()  # Read system RAM counters
        swap_memory = psutil.swap_memory()  # Read system swap counters
        event["process_rss_gb"] = round(process_info.rss / (1024 ** 3), 4)  # Store resident set size in GiB
        event["process_vms_gb"] = round(process_info.vms / (1024 ** 3), 4)  # Store virtual memory size in GiB
        event["system_available_gb"] = round(virtual_memory.available / (1024 ** 3), 4)  # Store currently available system RAM
        event["system_memory_percent"] = virtual_memory.percent  # Store system memory pressure percentage
        event["swap_used_gb"] = round(swap_memory.used / (1024 ** 3), 4)  # Store current swap usage in GiB
        event["swap_percent"] = swap_memory.percent  # Store swap pressure percentage
    except Exception:  # Keep watcher metadata best-effort
        pass  # Do not let diagnostics interrupt model execution
    for key, value in metadata.items():  # Merge caller metadata
        event[key] = sanitize_memory_watcher_value(value)  # Store normalized metadata value
    return event  # Return compact phase-state metadata


def write_memory_tracemalloc_report(phase: str, event_id: int, config: Optional[dict] = None) -> None:  # Write optional tracemalloc report
    """
    Write a concise tracemalloc report for selected phase boundaries.

    :param phase: Phase name.
    :param event_id: Phase event sequence number.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    global MEMORY_WATCHER_TRACEMALLOC_PREVIOUS  # Update previous snapshot for diff reports
    try:  # Keep tracemalloc failures diagnostic-only
        cfg = get_memory_watcher_config(config)  # Read watcher configuration
        phases = {"startup", "watcher_started", "before_classifier_fit", "after_classifier_fit", "after_prediction_and_metrics", "before_cache_persist", "after_cache_persist", "before_explainability_schedule", "after_explainability_schedule", "before_memory_cleanup", "after_memory_cleanup", "memory_error", "model_error", "final_export", "normal_completion", "abnormal_completion"}  # Define snapshot phase boundaries
        if not cfg.get("capture_tracemalloc", False):  # Skip when tracemalloc mode is disabled
            return  # Leave without report
        if phase not in phases:  # Limit snapshots to selected phase boundaries
            return  # Leave without report
        if not tracemalloc.is_tracing():  # Skip when tracing was not started
            return  # Leave without report
        run_dir = cfg.get("run_directory") or MEMORY_WATCHER_RUN_DIR  # Resolve watcher run directory
        if not run_dir:  # Skip when no output directory is available
            return  # Leave without report
        snapshot = tracemalloc.take_snapshot()  # Capture Python allocation snapshot
        safe_phase = re.sub(r"[^A-Za-z0-9_.-]+", "_", phase)  # Normalize phase for filename
        report_path = os.path.join(run_dir, f"tracemalloc_{event_id:06d}_{safe_phase}.txt")  # Resolve report path
        previous_snapshot = MEMORY_WATCHER_TRACEMALLOC_PREVIOUS  # Read previous snapshot
        stats = snapshot.compare_to(previous_snapshot, "lineno")[:20] if previous_snapshot is not None else snapshot.statistics("lineno")[:20]  # Build concise allocation stats
        with open(report_path, "w", encoding="utf-8") as file_obj:  # Write report file
            file_obj.write(f"phase={phase}\nevent_id={event_id}\ntimestamp={datetime.datetime.now(datetime.timezone.utc).isoformat()}\n")  # Write report header
            file_obj.write("Limitation: tracemalloc primarily explains Python-level allocations and may not explain native NumPy or scikit-learn allocations.\n")  # Write tracemalloc limitation
            for stat in stats:  # Write top allocation rows
                file_obj.write(f"{stat}\n")  # Write allocation stat row
        MEMORY_WATCHER_TRACEMALLOC_PREVIOUS = snapshot  # Store snapshot for next diff
    except Exception as exc:  # Keep training alive if tracemalloc fails
        try:  # Best-effort warning output
            print(f"{BackgroundColors.YELLOW}[WARNING] Tracemalloc report failed for phase {phase}: {exc}{Style.RESET_ALL}")  # Log tracemalloc failure
        except Exception:  # Ignore logging failure
            pass  # Continue training


def write_memory_phase_event(phase: str, config: Optional[dict] = None, **metadata: Any) -> None:  # Write atomic phase-state event
    """
    Write the latest compact phase-state JSON atomically for the watcher process.

    :param phase: Phase name.
    :param config: Runtime configuration dictionary.
    :param metadata: Compact phase metadata.
    :return: None.
    """

    global MEMORY_WATCHER_EVENT_COUNTER  # Increment shared phase event counter
    try:  # Keep diagnostics from interrupting model execution
        if not memory_watcher_enabled(config):  # Skip phase writes when watcher is disabled
            return  # Leave without diagnostics
        state_path = MEMORY_WATCHER_PHASE_STATE_PATH  # Read shared phase-state path
        if not state_path:  # Skip until watcher startup resolves the state path
            return  # Leave without diagnostics
        MEMORY_WATCHER_EVENT_COUNTER += 1  # Increment monotonic event counter
        event_id = MEMORY_WATCHER_EVENT_COUNTER  # Capture current event id
        event = build_memory_phase_metadata(config, **metadata)  # Build compact metadata payload
        event["event_id"] = event_id  # Store phase event id
        event["timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()  # Store phase timestamp
        event["phase"] = phase  # Store phase name
        tmp_path = f"{state_path}.{os.getpid()}.{event_id}.tmp"  # Build same-directory temporary path
        with open(tmp_path, "w", encoding="utf-8") as file_obj:  # Write temporary phase state
            json.dump(sanitize_memory_watcher_value(event), file_obj, sort_keys=True)  # Serialize compact phase state
            file_obj.write("\n")  # Terminate JSON file
            file_obj.flush()  # Flush Python buffer
            os.fsync(file_obj.fileno())  # Flush phase-state data to disk
        os.replace(tmp_path, state_path)  # Atomically publish latest phase state
        phase_events_path = os.path.join(os.path.dirname(state_path), "phase_events.jsonl")  # Resolve phase events JSONL path
        with open(phase_events_path, "a", encoding="utf-8") as events_file:  # Append an ordered main-process phase event
            events_file.write(json.dumps({"timestamp": event["timestamp"], "event_type": "phase_event", "phase_metadata": sanitize_memory_watcher_value(event)}, sort_keys=True) + "\n")  # Write compact phase event row
            events_file.flush()  # Flush phase event row promptly
        write_memory_tracemalloc_report(phase, event_id, config=config)  # Write optional tracemalloc report
    except Exception as exc:  # Swallow watcher write failures
        try:  # Best-effort warning output
            print(f"{BackgroundColors.YELLOW}[WARNING] Memory watcher phase write failed for phase {phase}: {exc}{Style.RESET_ALL}")  # Log phase write failure
        except Exception:  # Ignore logging failure
            pass  # Continue training


def create_memory_watcher_run_directory(config: Optional[dict] = None) -> Optional[str]:  # Create unique watcher run directory
    """
    Create a unique watcher output directory.

    :param config: Runtime configuration dictionary.
    :return: Absolute run directory path or None.
    """

    try:  # Keep directory creation best-effort
        cfg = get_memory_watcher_config(config)  # Read watcher configuration
        project_root = Path(__file__).resolve().parent  # Resolve repository root for this script
        output_directory = cfg.get("output_directory", "Logs/Memory_Watch")  # Read configured output directory
        base_dir = Path(output_directory) if os.path.isabs(str(output_directory)) else project_root / str(output_directory)  # Resolve project-relative output directory
        base_dir.mkdir(parents=True, exist_ok=True)  # Ensure base output directory exists
        for _ in range(100):  # Try bounded collision-resistant names
            run_id = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.getpid()}_{uuid.uuid4().hex[:8]}"  # Build unique run identifier
            run_dir = base_dir / run_id  # Resolve run directory
            try:  # Attempt exclusive directory creation
                run_dir.mkdir(parents=False, exist_ok=False)  # Create run directory without overwrite
                if isinstance(config, dict):  # Store resolved watcher paths in runtime config
                    config.setdefault("memory_watcher", {})["run_id"] = run_id  # Store watcher run id
                    config.setdefault("memory_watcher", {})["run_directory"] = str(run_dir)  # Store watcher run directory
                    config.setdefault("memory_watcher", {})["phase_state_path"] = str(run_dir / "phase_state.json")  # Store phase-state file path
                return str(run_dir)  # Return unique run directory
            except FileExistsError:  # Retry on rare name collision
                continue  # Generate another run id
        raise RuntimeError("Unable to create a unique memory watcher run directory")  # Raise after bounded attempts
    except Exception as exc:  # Keep pipeline alive when diagnostics cannot start
        print(f"{BackgroundColors.YELLOW}[WARNING] Failed to create memory watcher directory: {exc}{Style.RESET_ALL}")  # Log directory creation failure
        return None  # Signal unavailable watcher directory


def start_memory_watcher(config: Optional[dict] = None) -> Optional[subprocess.Popen]:  # Start one watcher sidecar for this run
    """
    Start exactly one independent memory watcher process for this top-level run.

    :param config: Runtime configuration dictionary.
    :return: Watcher process object or None.
    """

    global MEMORY_WATCHER_PROCESS, MEMORY_WATCHER_RUN_DIR, MEMORY_WATCHER_PHASE_STATE_PATH, MEMORY_WATCHER_FINALIZED, MEMORY_WATCHER_TRACEMALLOC_PREVIOUS  # Update watcher lifecycle globals
    try:  # Keep watcher startup best-effort
        if not memory_watcher_enabled(config):  # Skip startup when watcher is disabled
            return None  # Return without watcher
        if MEMORY_WATCHER_PROCESS is not None:  # Prevent duplicate watcher sidecars
            return MEMORY_WATCHER_PROCESS  # Return existing watcher process
        cfg = get_memory_watcher_config(config)  # Read watcher configuration
        run_dir = create_memory_watcher_run_directory(config)  # Create unique watcher run directory
        if not run_dir:  # Abort watcher startup when directory creation failed
            return None  # Return without watcher
        phase_state_path = get_memory_watcher_config(config).get("phase_state_path") or os.path.join(run_dir, "phase_state.json")  # Resolve phase-state file path
        MEMORY_WATCHER_RUN_DIR = run_dir  # Store watcher run directory globally
        MEMORY_WATCHER_PHASE_STATE_PATH = phase_state_path  # Store phase-state path globally
        MEMORY_WATCHER_FINALIZED = False  # Reset terminal event state for this run
        MEMORY_WATCHER_TRACEMALLOC_PREVIOUS = None  # Reset tracemalloc diff state for this run
        if cfg.get("capture_tracemalloc", False):  # Start tracemalloc only when explicitly enabled
            try:  # Keep tracemalloc startup best-effort
                frame_depth = int(cfg.get("tracemalloc_frame_depth", 25) or 25)  # Resolve frame depth
                if not tracemalloc.is_tracing():  # Start tracing only once
                    tracemalloc.start(frame_depth)  # Start Python allocation tracing
            except Exception as exc:  # Preserve training when tracemalloc cannot start
                print(f"{BackgroundColors.YELLOW}[WARNING] Failed to start tracemalloc: {exc}{Style.RESET_ALL}")  # Log tracemalloc startup failure
        write_memory_phase_event("startup", config=config, event_outcome="started")  # Publish startup phase before watcher launch
        watcher_path = Path(__file__).resolve().parent / "Scripts" / "memory_watcher.py"  # Resolve authoritative watcher script path
        if not watcher_path.exists():  # Abort when watcher script is missing
            print(f"{BackgroundColors.YELLOW}[WARNING] Memory watcher script not found: {watcher_path}{Style.RESET_ALL}")  # Log missing watcher script
            return None  # Return without watcher
        target_process = psutil.Process(os.getpid())  # Resolve current process identity
        target_create_time = float(target_process.create_time())  # Read target creation timestamp
        command = [sys.executable, str(watcher_path), "--target-pid", str(os.getpid()), "--target-create-time", str(target_create_time), "--run-dir", run_dir, "--phase-state-path", phase_state_path, "--sample-interval-seconds", str(cfg.get("sample_interval_seconds", 2)), "--system-memory-threshold-percent", str(cfg.get("system_memory_threshold_percent", 90)), "--keep-after-target-exit-seconds", str(cfg.get("keep_watcher_after_target_exit_seconds", 5))]  # Build watcher command without target script name
        if cfg.get("process_rss_threshold_gb") is not None:  # Add optional process RSS threshold
            command.extend(["--process-rss-threshold-gb", str(cfg.get("process_rss_threshold_gb"))])  # Add process RSS threshold arguments
        if cfg.get("capture_process_tree", True):  # Add process-tree capture flag
            command.append("--capture-process-tree")  # Enable recursive child process rows
        if cfg.get("capture_tracemalloc", False):  # Add tracemalloc mode flag for summary parity
            command.append("--capture-tracemalloc")  # Mark tracemalloc mode in watcher summary
        popen_kwargs = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL, "cwd": str(Path(__file__).resolve().parent), "close_fds": True}  # Build detached process settings
        windows_fallback_creationflags = None  # Track fallback Windows flags when breakaway is rejected
        if platform.system() == "Windows":  # Use Windows process-group flags when available
            windows_base_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)  # Build baseline detached Windows flags
            windows_breakaway_flag = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)  # Read optional job-breakaway flag
            popen_kwargs["creationflags"] = windows_base_flags | windows_breakaway_flag  # Request detached Windows watcher process with job breakaway when available
            windows_fallback_creationflags = windows_base_flags  # Store fallback flags without job breakaway
        else:  # Use POSIX session isolation when available
            popen_kwargs["start_new_session"] = True  # Request separate session for watcher process
        try:  # Launch watcher with preferred detachment settings
            MEMORY_WATCHER_PROCESS = subprocess.Popen(command, **popen_kwargs)  # Launch watcher without waiting
        except OSError:  # Retry Windows launch if job breakaway is unavailable
            if platform.system() == "Windows" and windows_fallback_creationflags is not None:  # Use fallback Windows flags only on Windows
                popen_kwargs["creationflags"] = windows_fallback_creationflags  # Remove job-breakaway flag for fallback launch
                MEMORY_WATCHER_PROCESS = subprocess.Popen(command, **popen_kwargs)  # Launch watcher with baseline detached flags
            else:  # Re-raise non-Windows launch failures
                raise  # Preserve original startup failure behavior
        write_memory_phase_event("watcher_started", config=config, watcher_pid=MEMORY_WATCHER_PROCESS.pid, watcher_command_program=os.path.basename(str(watcher_path)), watcher_arguments_contain_target_script=any("stacking.py" in str(part) for part in command), event_outcome="started")  # Publish watcher-started phase
        print(f"{BackgroundColors.GREEN}[DEBUG] Memory watcher enabled. Output directory: {BackgroundColors.CYAN}{run_dir}{Style.RESET_ALL}")  # Log watcher output path
        return MEMORY_WATCHER_PROCESS  # Return watcher process object
    except Exception as exc:  # Preserve model execution on watcher startup failure
        print(f"{BackgroundColors.YELLOW}[WARNING] Failed to start memory watcher: {exc}{Style.RESET_ALL}")  # Log watcher startup failure
        return None  # Return without watcher


def finalize_memory_watcher(config: Optional[dict] = None, phase: str = "normal_completion", **metadata: Any) -> None:  # Publish terminal watcher phase
    """
    Publish terminal watcher phase metadata without waiting for the watcher sidecar.

    :param config: Runtime configuration dictionary.
    :param phase: Terminal phase name.
    :param metadata: Additional terminal metadata.
    :return: None.
    """

    global MEMORY_WATCHER_FINALIZED  # Prevent duplicate final events
    try:  # Keep final diagnostics best-effort
        if not memory_watcher_enabled(config):  # Skip when watcher is disabled
            return  # Leave without diagnostics
        if MEMORY_WATCHER_FINALIZED:  # Avoid duplicate terminal phase writes
            return  # Leave without duplicate event
        write_memory_phase_event(phase, config=config, **metadata)  # Publish terminal phase state
        MEMORY_WATCHER_FINALIZED = True  # Mark terminal phase written
    except Exception:  # Never fail main cleanup due to watcher finalization
        pass  # Continue process shutdown


def resolve_path_represents_directory(dataset_path: str) -> bool:
    """
    Return whether a dataset path represents a directory.

    :param dataset_path: Dataset path to classify.
    :return: True when the path represents a directory.
    """

    path_text = str(dataset_path).strip()  # Normalize incoming path text.
    normalized_text = path_text.replace("\\", "/")  # Normalize separators for suffix tests.
    if normalized_text.endswith("/"):  # Treat trailing separators as directory intent.
        return True  # Return directory intent.
    path_obj = Path(path_text)  # Build path object for filesystem metadata.
    if path_obj.exists():  # Use filesystem metadata when available.
        return path_obj.is_dir()  # Return directory status from the filesystem.
    return Path(path_text).suffix == ""  # Infer directory intent for extensionless paths.


def resolve_dataset_root_path(dataset_path: str) -> Path:
    """
    Resolve dataset root directory from a file or directory path.

    :param dataset_path: Dataset file or directory path.
    :return: Dataset root directory path.
    """

    path_obj = Path(str(dataset_path).strip())  # Normalize incoming path text into a path object.
    if resolve_path_represents_directory(str(path_obj)):  # Use the directory itself for directory identities.
        return path_obj.resolve()  # Return resolved dataset directory.
    return path_obj.resolve().parent  # Return resolved parent directory for file identities.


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
    identity_path = re.sub(r"/+", "/", identity_path).rstrip("/")  # Collapse duplicate separators and trim trailing separators.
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
    filename_identity = re.sub(r"[^A-Za-z0-9_]+", "_", identity_text)  # Convert path and delimiter characters to underscores.
    filename_identity = re.sub(r"_+", "_", filename_identity).strip("_")  # Collapse duplicate underscores after sanitization.
    if not filename_identity:  # Reject empty filename identity outputs.
        raise ValueError("Dataset filename identity cannot be empty")  # Raise explicit filename identity failure.
    return filename_identity  # Return filename-safe identity.


def resolve_combined_files_dataset_identity(original_files_list: List[str]) -> str:
    """
    Resolve combined-files dataset directory identity.

    :param original_files_list: Source file paths used by combined-files mode.
    :return: Canonical combined dataset directory identity.
    """

    if not original_files_list:  # Require source files to derive a combined directory identity.
        raise ValueError("Combined files dataset identity requires at least one source file")  # Raise explicit combined identity failure.
    source_directories = [os.path.dirname(os.path.abspath(str(file_path))) for file_path in original_files_list]  # Resolve source directories without changing file order.
    combined_directory = os.path.commonpath(source_directories)  # Resolve the shared dataset directory from active source files.
    return resolve_canonical_dataset_identity(combined_directory, True)  # Return canonical directory identity.


def get_stacking_output_dir(dataset_file_path: str, config: dict) -> str:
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

    dataset_root = resolve_dataset_root_path(str(dataset_file_path))  # Resolve dataset root from file or directory input.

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
        raise RuntimeError("Invalid paths provided for validation")
    
    if common != base_dir:
        raise RuntimeError("Unsafe path detected outside stacking output directory")


def parse_cli_args():
    """
    Parse command-line arguments for stacking pipeline.
    
    :return: Namespace object containing parsed arguments
    """

    try:
        parser = argparse.ArgumentParser(
            description="Run stacking classifier evaluation pipeline with optional AutoML and data augmentation testing."
        )  # Create argument parser
        parser.add_argument("--config", type=str, default=None, help="Path to config.yaml file")
        parser.add_argument("--gb-profile-dir", default=None, help="Opt-in Gradient Boosting profile directory outside experiment caches")
        parser.add_argument("--gb-detailed-profile", action="store_true", default=None, help="Enable diagnostic cProfile for GB fits")
        parser.add_argument("--gb-training-workers", type=validate_gradient_training_workers, default=None, help="Exact multiclass GB tree worker cap: auto (default), 0/1 native, 2-4 explicit cap")
        parser.add_argument("--gb-prediction-block-rows", type=validate_gradient_prediction_rows, default=None, help="Serial GB inference: auto (default, eligible cache-sized blocks), positive row count, or 0 (native)")
        parser.add_argument("--rf-prediction-workers", type=validate_rf_prediction_workers, default=None, help="Random Forest inference worker cap: auto (default, up to 4), 0/1 native, 2-8 resource-admitted cap; does not change fitting")
        rf_profile_group = parser.add_mutually_exclusive_group()
        rf_profile_group.add_argument("--rf-profile", dest="rf_profile", action="store_true", help="Log Random Forest inference admission and timing")
        rf_profile_group.add_argument("--no-rf-profile", dest="rf_profile", action="store_false", help="Disable Random Forest inference diagnostics")
        parser.set_defaults(rf_profile=None)
        parser.add_argument("--process-name", type=str, default=None, help="Process title displayed by htop and similar tools")  # Allow concurrent runs to have distinct operating-system identities.
        cli_config.register_pipeline_options(parser, validate_cached_rerun_count, validate_max_cached_experiments)
        
        parsed_args = parser.parse_args()  # Parse CLI arguments before cross-option validation.
        if parsed_args.prune_completed_models and not parsed_args.dataset_path:
            parser.error("--prune-completed-models requires an explicit --dataset-path (one CSV or one combined dataset directory)")
        max_without_rerun = parsed_args.max_cached_experiments is not None  # Track cached-run maximum usage.
        max_without_rerun = max_without_rerun and parsed_args.rerun_cached_experiments is None  # Require rerun mode.
        if max_without_rerun:  # Reject cached-run maximum without rerun mode.
            parser.error("--max-cached-experiments requires --rerun-cached-experiments")  # Reject invalid CLI usage.
        return parsed_args  # Return parsed arguments
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def get_default_stacking_config():
    """
    Return default stacking pipeline configuration section.

    :return: Dictionary containing default stacking configuration values
    """

    try:
        return defaults.get_default_stacking_config(HPO_DEFAULT_POLICY=HPO_DEFAULT_POLICY)
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def get_default_models_config():
    """
    Return default model hyperparameters configuration section.

    :return: Dictionary containing default model configuration values
    """

    try:
        return defaults.get_default_models_config()
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def get_default_explainability_config():
    """
    Return default explainability configuration section.

    :return: Dictionary containing default explainability configuration values
    """

    try:
        return defaults.get_default_explainability_config()
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def get_default_config():
    """
    Return default configuration dictionary for stacking pipeline.
    
    All configurable parameters with their default values matching
    genetic_algorithm.py and wgangp.py configuration architecture.
    
    :return: Dictionary containing default configuration values
    """

    try:
        return defaults.get_default_config(
            DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES=DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES,
            get_default_explainability_config=get_default_explainability_config,
            get_default_models_config=get_default_models_config,
            get_default_stacking_config=get_default_stacking_config,
        )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_config_file(config_path=None):
    """
    Load configuration from YAML file.
    
    :param config_path: Path to config.yaml file (None for default config.yaml)
    :return: Dictionary with loaded configuration or empty dict if not found
    """

    try:
        if config_path is None:  # If no path specified
            config_path = Path(__file__).parent / "config.yaml"  # Use default config.yaml
        else:  # Path was specified
            config_path = Path(config_path)  # Convert to Path object
        
        if not config_path.exists():  # If config file doesn't exist
            return {}  # Return empty dict
        
        try:  # Try to load YAML file
            config = configuration.read_yaml(config_path, yaml.safe_load, empty_mapping=False)
            return config or {}  # Return loaded config or empty dict
        except Exception as e:  # If loading fails
            print(f"{BackgroundColors.YELLOW}Warning: Failed to load config file {config_path}: {e}{Style.RESET_ALL}")
            return {}  # Return empty dict on error
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def deep_merge_dicts(base, override):
    """Recursively merge override dict into base dict.
    
    :param base: Base dictionary
    :param override: Override dictionary
    :return: Merged dictionary
    """

    try:
        return configuration.merge_dicts(base, override, deep_merge_dicts)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def validate_feature_extraction_n_jobs(value: Any, source: str = "evaluation.feature_extraction_n_jobs") -> int:  # Validate the independent feature extraction thread setting.
    """
    Validate a feature extraction thread setting.

    :param value: Configured feature extraction thread value.
    :param source: User-facing setting name used in validation errors.
    :return: Validated integer value.
    """

    return configuration.validate_worker_count(value, f"{source} must be -1 or an integer greater than 0")


def validate_training_progress_interval_minutes(value: Any, source: str = "evaluation.training_progress_interval_minutes") -> float:  # Validate the recurring classifier progress interval.
    """
    Validate a minutes-based training-progress interval.

    :param value: Configured interval in minutes.
    :param source: User-facing setting name used in validation errors.
    :return: Validated finite positive interval in minutes.
    """

    return cli_config.validate_training_progress_interval_minutes(value, source, math=math)


def validate_experiment_runs(value: Any, source: str = "stacking.experiment_runs") -> int:
    """
    Validate repeated stacking experiment run count.

    :param value: Configured repeated-run count.
    :param source: User-facing setting name used in validation errors.
    :return: Validated run count.
    """

    return cli_config.validate_experiment_runs(value, source)


def validate_cached_rerun_count(value: Any, source: str = "--rerun-cached-experiments") -> int:
    """
    Validate the requested cached rerun target run count.

    :param value: Requested cached rerun target run count.
    :param source: User-facing setting name used in validation errors.
    :return: Validated positive target run count.
    """

    try:  # Parse exact integer text supplied by argparse or configuration.
        count_value = parse_persisted_experiment_run_value(value, source)  # Reuse strict integer parsing without silent coercion.
    except ValueError as exc:  # Convert validation failures to argparse-compatible errors.
        raise argparse.ArgumentTypeError(f"{source} must be a positive integer") from exc  # Surface clear CLI validation failure.
    if count_value < 1:  # Reject zero and negative rerun counts.
        raise argparse.ArgumentTypeError(f"{source} must be a positive integer")  # Surface clear CLI validation failure.
    return count_value  # Return validated complete-rerun count.


def validate_max_cached_experiments(value: Any) -> int:
    """
    Validate the maximum cached experiment run count.

    :param value: Requested maximum cached run count.
    :return: Validated positive cached run maximum.
    """

    return validate_cached_rerun_count(value, "--max-cached-experiments")  # Return validated cached-run cap.


def resolve_cached_rerun_count(config: Optional[dict] = None) -> int:
    """
    Resolve the configured cached rerun target run count.

    :param config: Runtime configuration dictionary.
    :return: Zero when disabled, otherwise positive target run count.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established global fallback.
    raw_count = config.get("stacking", {}).get("rerun_cached_experiments", 0)  # Read cached rerun setting from stacking config.
    if raw_count is None or raw_count is False or raw_count == 0:  # Treat absent and disabled values as normal execution.
        return 0  # Return disabled rerun count.
    if raw_count is True:  # Preserve current flag-only semantics from the first implementation.
        return 1  # Return one complete rerun.
    return validate_cached_rerun_count(raw_count, "stacking.rerun_cached_experiments")  # Return validated configured count.


def resolve_max_cached_experiments(config: Optional[dict] = None) -> Optional[int]:
    """
    Resolve the configured maximum cached run count.

    :param config: Runtime configuration dictionary.
    :return: Maximum logical cached run count, or None when unlimited.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established global fallback.
    raw_count = config.get("stacking", {}).get("max_cached_experiments", None)  # Read cached-run cap setting.
    if raw_count is None or raw_count is False:  # Treat absent setting as unlimited.
        return None  # Return unlimited cached-run count.
    return validate_cached_rerun_count(raw_count, "stacking.max_cached_experiments")  # Return validated cap.


def parse_persisted_experiment_run_value(value: Any, source: str = "experiment_run") -> int:
    """
    Parse one persisted experiment run value without lossy conversion.

    :param value: Persisted CSV scalar value.
    :param source: User-facing source label used in validation errors.
    :return: Validated run index.
    """

    if value is None:  # Reject missing persisted run values.
        raise ValueError(f"{source} must be an integer greater than or equal to 1")  # Raise the same run validation contract.
    if isinstance(value, bool) or isinstance(value, np.bool_):  # Reject boolean CSV values explicitly.
        raise ValueError(f"{source} must be an integer greater than or equal to 1")  # Prevent bool from passing as an integer.
    if isinstance(value, (int, np.integer)):  # Accept native and NumPy integer scalars.
        return validate_experiment_runs(int(value), source)  # Validate the parsed integer.
    if isinstance(value, (float, np.floating)):  # Inspect float scalars read by pandas from CSV files.
        if not math.isfinite(float(value)) or not float(value).is_integer():  # Reject NaN, infinity, and fractional values.
            raise ValueError(f"{source} must be an integer greater than or equal to 1")  # Avoid truncating invalid numeric values.
        return validate_experiment_runs(int(value), source)  # Accept only integer-valued floats produced by CSV typing.
    if isinstance(value, str):  # Parse text values that originate from CSV cells.
        text_value = value.strip()  # Normalize surrounding whitespace without altering content.
        if not re.fullmatch(r"[+-]?\d+", text_value):  # Accept only exact integer text.
            raise ValueError(f"{source} must be an integer greater than or equal to 1")  # Reject fractional, boolean, empty, and malformed text.
        return validate_experiment_runs(int(text_value), source)  # Validate the exact integer text.
    try:  # Detect pandas missing scalar sentinels for less common dtypes.
        if pd.isna(value):  # Treat pandas NA and NaT as invalid persisted run metadata.
            raise ValueError(f"{source} must be an integer greater than or equal to 1")  # Reject missing persisted values.
    except TypeError:  # Preserve the generic invalid-type failure for container-like values.
        pass  # Continue to the final validation failure.
    raise ValueError(f"{source} must be an integer greater than or equal to 1")  # Reject unsupported persisted value types.


def get_current_experiment_run(config: Optional[dict] = None) -> int:
    """
    Resolve the current stacking experiment run index.

    :param config: Runtime configuration dictionary.
    :return: Current one-based run index.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established global fallback.
    return validate_experiment_runs(config.get("stacking", {}).get("experiment_run", 1), "stacking.experiment_run")  # Return validated current run.


def derive_experiment_run_seed(base_seed: Any, experiment_run: int) -> int:
    """
    Derive a deterministic seed for one experiment run.

    :param base_seed: Configured base random seed.
    :param experiment_run: One-based experiment run index.
    :return: Run-specific random seed.
    """

    if isinstance(base_seed, bool) or not isinstance(base_seed, int):  # Require the same integer seed shape used by existing configs.
        raise ValueError("random_state must be an integer")  # Reject unsupported seed payloads.
    run_index = validate_experiment_runs(experiment_run, "stacking.experiment_run")  # Validate the one-based run index.
    if run_index == 1:  # Preserve existing run 1 seed behavior exactly.
        return int(base_seed)  # Return the configured base seed unchanged.
    return int((int(base_seed) + run_index - 1) % (2 ** 32 - 1))  # Vary later runs reproducibly.


def build_experiment_run_config(config: dict, experiment_run: int) -> dict:
    """
    Build a runtime configuration for one experiment run.

    :param config: Base runtime configuration dictionary.
    :param experiment_run: One-based experiment run index.
    :return: Isolated runtime configuration for the requested run.
    """

    run_index = validate_experiment_runs(experiment_run, "stacking.experiment_run")  # Validate the requested run index.
    run_config = copy.deepcopy(config)  # Isolate nested seed and run metadata mutations.
    stacking_cfg = run_config.setdefault("stacking", {})  # Resolve stacking configuration section.
    stacking_cfg["experiment_run"] = run_index  # Store current run counter without changing logical experiment identity.
    base_evaluation_seed = int(config.get("evaluation", {}).get("random_state", 42))  # Read configured evaluation seed before per-run derivation.
    run_seed = derive_experiment_run_seed(base_evaluation_seed, run_index)  # Derive deterministic run-specific evaluation seed.
    run_config.setdefault("evaluation", {})["random_state"] = run_seed  # Apply run-specific split and estimator fallback seed.
    dataset_seed = config.get("dataset", {}).get("random_state", base_evaluation_seed)  # Read dataset seed with evaluation fallback.
    automl_seed = config.get("automl", {}).get("random_state", base_evaluation_seed)  # Read AutoML seed with evaluation fallback.
    tsne_seed = config.get("tsne", {}).get("random_state", base_evaluation_seed)  # Read t-SNE seed with evaluation fallback.
    explainability_seed = config.get("explainability", {}).get("random_state", base_evaluation_seed)  # Read explainability seed with evaluation fallback.
    run_config.setdefault("dataset", {})["random_state"] = derive_experiment_run_seed(int(base_evaluation_seed if dataset_seed is None else dataset_seed), run_index)  # Apply run-specific dataset seed.
    run_config.setdefault("automl", {})["random_state"] = derive_experiment_run_seed(int(base_evaluation_seed if automl_seed is None else automl_seed), run_index)  # Apply run-specific AutoML seed.
    run_config.setdefault("tsne", {})["random_state"] = derive_experiment_run_seed(int(base_evaluation_seed if tsne_seed is None else tsne_seed), run_index)  # Apply run-specific t-SNE seed.
    run_config.setdefault("explainability", {})["random_state"] = derive_experiment_run_seed(int(base_evaluation_seed if explainability_seed is None else explainability_seed), run_index)  # Apply run-specific explainability sampling seed.
    for model_config in run_config.get("models", {}).values():  # Update configured estimator seeds that actually expose random_state.
        if isinstance(model_config, dict) and "random_state" in model_config:  # Preserve models without seed support.
            model_config["random_state"] = derive_experiment_run_seed(int(model_config["random_state"]), run_index)  # Apply deterministic per-run estimator seed.
    return run_config  # Return isolated run-specific configuration.


def build_experiment_run_filename(filename: str, experiment_run: int, legacy: bool = False) -> str:
    """
    Build the run-specific CSV filename for experiment result storage.

    :param filename: Base CSV filename.
    :param experiment_run: One-based experiment run index.
    :param legacy: Whether to return the unsuffixed legacy filename.
    :return: Run-specific or legacy filename.
    """

    if legacy:  # Preserve the original unsuffixed filename for migration reads.
        return filename  # Return the legacy filename unchanged.
    run_index = validate_experiment_runs(experiment_run, "stacking.experiment_run")  # Validate the requested run index.
    path = Path(filename)  # Use pathlib suffix parsing for the configured filename.
    base_name = re.sub(r"_Run_\d+$", "", path.stem)  # Avoid stacking run suffixes when a caller supplies one.
    return f"{base_name}_Run_{run_index}{path.suffix}"  # Append the visible run marker before the CSV suffix.


def get_stacking_results_file_path(csv_path: str, config: Optional[dict] = None, experiment_run: Optional[int] = None, legacy: bool = False) -> Path:
    """
    Resolve the final stacking result CSV path for one experiment run.

    :param csv_path: Dataset file or directory identity used for output placement.
    :param config: Runtime configuration dictionary.
    :param experiment_run: Optional one-based experiment run index.
    :param legacy: Whether to resolve the unsuffixed legacy path.
    :return: Final result CSV path.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    run_index = get_current_experiment_run(config) if experiment_run is None else validate_experiment_runs(experiment_run, "stacking.experiment_run")  # Resolve the active run index.
    results_filename = config.get("stacking", {}).get("results_filename", "Stacking_Classifiers_Results.csv")  # Read the configured final result filename.
    dataset_root = resolve_dataset_root_path(str(csv_path))  # Resolve output root from file or directory input.
    stacking_results_dir = config.get("stacking", {}).get("results_dir", "Stacking")  # Read the configured stacking result directory.
    output_filename = build_experiment_run_filename(results_filename, run_index, legacy=legacy)  # Build the final result filename for this run.
    return dataset_root / stacking_results_dir / output_filename  # Return the complete final result path.


def migrate_legacy_final_results_file_for_run(csv_path: str, config: Optional[dict] = None) -> None:
    """
    Copy an unsuffixed final-result CSV into the run 1 filename when needed.

    :param csv_path: Dataset file or directory identity used for output placement.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    if get_current_experiment_run(config) != 1:  # Legacy unsuffixed rows represent run 1 only.
        return  # Leave later run files untouched.
    legacy_path = get_stacking_results_file_path(csv_path, config=config, experiment_run=1, legacy=True)  # Resolve the old unsuffixed final path.
    run_path = get_stacking_results_file_path(csv_path, config=config, experiment_run=1, legacy=False)  # Resolve the new run 1 final path.
    if legacy_path == run_path or not legacy_path.is_file() or run_path.is_file():  # Copy only when the legacy file is the sole final result source.
        return  # Preserve existing run 1 and unrelated files.
    os.makedirs(run_path.parent, exist_ok=True)  # Ensure the target directory exists before staging the copy.
    temporary_path = None  # Track the staged copy path for cleanup on failure.
    try:  # Stage, synchronize, and publish the migrated final CSV atomically.
        temporary_fd, temporary_path = tempfile.mkstemp(dir=str(run_path.parent), prefix=f".{run_path.name}.legacy.", suffix=".tmp")  # Allocate a same-directory migration file.
        with os.fdopen(temporary_fd, "wb") as temporary_file, open(legacy_path, "rb") as legacy_file:  # Open source and target streams.
            shutil.copyfileobj(legacy_file, temporary_file)  # Copy the exact legacy bytes into the staged file.
            sync_cache_file_data(temporary_file)  # Synchronize migrated bytes before publication.
        replace_cache_file_atomically(temporary_path, str(run_path))  # Publish the migrated run 1 final file atomically.
        temporary_path = None  # Mark the staged file as consumed.
        print(f"{BackgroundColors.GREEN}[LEGACY MIGRATION] Copied final results {BackgroundColors.CYAN}{legacy_path}{BackgroundColors.GREEN} -> {BackgroundColors.CYAN}{run_path}{Style.RESET_ALL}")  # Report non-destructive final migration.
    finally:  # Remove any unconsumed migration staging file.
        remove_cache_temporary_file(temporary_path)  # Remove a failed migration temporary file.


def parse_result_storage_run_index(file_path: str, legacy_path: str) -> int:
    """
    Parse the run index encoded by one result-storage filename.

    :param file_path: Cache or final-result CSV path.
    :param legacy_path: Unsuffixed legacy CSV path for the same dataset and storage kind.
    :return: One-based run index encoded by the filename.
    """

    path_name = Path(str(file_path)).name  # Read the current result-storage filename.
    legacy_name = Path(str(legacy_path)).name  # Read the matching unsuffixed filename.
    if path_name == legacy_name:  # Treat the original unsuffixed file as run 1.
        return 1  # Return the legacy run index.
    candidate_name = path_name[:-4] if path_name.endswith(".bak") else path_name  # Remove the existing backup suffix before filename parsing.
    legacy_file = Path(legacy_name)  # Parse the configured legacy filename once.
    pattern = rf"{re.escape(legacy_file.stem)}_Run_(\d+){re.escape(legacy_file.suffix)}"  # Build the exact run-specific filename pattern.
    match = re.fullmatch(pattern, candidate_name)  # Match only files that belong to this dataset and storage kind.
    if match is None:  # Reject unrelated filenames in the relevant output directory.
        raise ValueError(f"Result-storage filename does not match expected run pattern: {path_name}")  # Surface the unexpected filename.
    return validate_experiment_runs(parse_persisted_experiment_run_value(match.group(1), "filename experiment_run"), "filename experiment_run")  # Return the validated filename run.


def discover_result_storage_files(legacy_path: str) -> List[Tuple[Path, int, bool]]:
    """
    Discover legacy and run-specific result-storage CSV files.

    :param legacy_path: Unsuffixed legacy CSV path for one dataset and storage kind.
    :return: Existing matching primary or backup paths with run index and legacy marker.
    """

    legacy_file = Path(str(legacy_path))  # Normalize the configured unsuffixed path.
    discovered = []  # Accumulate matching files only.
    legacy_backup = Path(get_cache_backup_path(str(legacy_file)))  # Resolve the matching legacy backup file.
    if legacy_file.is_file():  # Include the unsuffixed legacy source when present.
        discovered.append((legacy_file, 1, True))  # Record legacy input as run 1.
    if legacy_backup.is_file():  # Include backup-only legacy storage as active run 1 input.
        discovered.append((legacy_backup, 1, True))  # Record legacy backup input as run 1.
    if legacy_file.parent.is_dir():  # Scan only the relevant output directory.
        for candidate in legacy_file.parent.iterdir():  # Inspect sibling files for run-specific names.
            candidate_name = candidate.name[:-4] if candidate.name.endswith(".bak") else candidate.name  # Parse backups by their primary CSV name.
            if not candidate.is_file() or candidate.name in {legacy_file.name, legacy_backup.name} or not candidate_name.endswith(legacy_file.suffix):  # Skip nonfiles, legacy inputs, and nonmatching siblings.
                continue  # Move to the next sibling.
            try:  # Keep discovery restricted to exact matching run-specific filenames.
                run_index = parse_result_storage_run_index(str(candidate), str(legacy_file))  # Parse the run encoded in this filename.
            except ValueError:  # Ignore unrelated CSVs in the same output directory.
                continue  # Move to the next sibling.
            discovered.append((candidate, run_index, False))  # Record one run-specific result-storage file.
    discovered.sort(key=lambda item: (item[1], item[2], item[0].name))  # Keep deterministic migration order.
    return discovered  # Return every relevant existing primary CSV.


def strip_cache_artifact_suffix(filename: str) -> str:
    """
    Strip cache artifact suffixes used by primary, backup, and lock files.

    :param filename: Cache artifact filename.
    :return: Primary CSV filename text.
    """

    candidate_name = str(filename)  # Normalize the filename input to text.
    for suffix in (".bak", ".lock"):  # Remove known cache artifact suffixes only.
        if candidate_name.endswith(suffix):  # Detect one supported artifact suffix.
            candidate_name = candidate_name[: -len(suffix)]  # Remove the matched suffix.
    return candidate_name  # Return the primary CSV-style filename.


def parse_cache_artifact_run_index(file_path: str, legacy_path: str) -> Optional[int]:
    """
    Parse the run index encoded by one cache artifact filename.

    :param file_path: Cache primary, backup, or lock path.
    :param legacy_path: Unsuffixed legacy cache CSV path for the same dataset.
    :return: One-based run index, or None for unrelated artifacts.
    """

    path_name = strip_cache_artifact_suffix(Path(str(file_path)).name)  # Normalize primary, backup, and lock filenames.
    legacy_name = Path(str(legacy_path)).name  # Read the matching unsuffixed cache filename.
    if path_name == legacy_name:  # Treat the unsuffixed legacy artifact as run 1.
        return 1  # Return legacy run index.
    legacy_file = Path(legacy_name)  # Parse the configured legacy filename once.
    pattern = rf"{re.escape(legacy_file.stem)}_Run_(\d+){re.escape(legacy_file.suffix)}"  # Build the exact run-specific filename pattern.
    match = re.fullmatch(pattern, path_name)  # Match only cache artifacts for this dataset identity.
    if match is None:  # Ignore unrelated files in the cache directory.
        return None  # Return no run index for unrelated names.
    return validate_experiment_runs(parse_persisted_experiment_run_value(match.group(1), "filename experiment_run"), "filename experiment_run")  # Return the validated filename run.


def discover_cache_artifact_run_numbers(csv_path: str, config: Optional[dict] = None) -> List[int]:
    """
    Discover cache run numbers from primary, backup, and lock artifacts.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: Sorted run numbers discovered from cache artifacts.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established global fallback.
    legacy_path = Path(get_cache_file_path(csv_path, config=config, experiment_run=1, legacy=True))  # Resolve the unsuffixed cache filename for matching.
    cache_directory = legacy_path.parent  # Resolve the cache artifact directory.
    run_numbers = set()  # Accumulate unique run numbers from all artifact kinds.
    if not cache_directory.is_dir():  # Return no runs when the cache directory does not exist.
        return []  # Return an empty ordered list.
    for candidate in cache_directory.iterdir():  # Inspect every sibling artifact once.
        if not candidate.is_file():  # Ignore directories and other nonfile entries.
            continue  # Move to the next sibling.
        run_index = parse_cache_artifact_run_index(str(candidate), str(legacy_path))  # Parse this cache artifact if it belongs to the dataset.
        if run_index is not None:  # Keep only matching cache artifact names.
            run_numbers.add(run_index)  # Record the discovered run number.
    return sorted(run_numbers)  # Return deterministic ascending run numbers.


def resolve_cached_rerun_target_runs(
    csv_paths: List[str],  # Receive cache family references.
    requested_count: int,  # Receive requested total run count.
    config: Optional[dict] = None,  # Receive runtime configuration.
    max_cached_experiments: Optional[int] = None  # Receive optional logical run cap.
) -> List[int]:  # Return ordered run sequence.
    """
    Resolve target cache run indices for canonical cached experiment coverage.

    :param csv_paths: Dataset file or directory identities used for cache placement.
    :param requested_count: Requested total run count.
    :param config: Runtime configuration dictionary.
    :param max_cached_experiments: Optional maximum logical cached run count.
    :return: Sorted run numbers to reconcile or generate.
    """

    target_run_count = validate_cached_rerun_count(requested_count)  # Resolve requested total run coverage.
    if max_cached_experiments is not None:  # Apply the configured cached-run ceiling.
        target_run_count = min(target_run_count, max_cached_experiments)  # Cap target runs.
    return list(range(1, target_run_count + 1))  # Return every target run index exactly once.


def emit_cached_rerun_limit_message(current_count: int, max_count: int) -> None:
    """
    Emit the cached-rerun maximum completion message.

    :param current_count: Current logical cached run count.
    :param max_count: Configured maximum logical cached run count.
    :return: None.
    """

    message = f"Maximum cached experiment runs reached: {current_count}/{max_count}. No additional cached reruns will be created."  # Build operator-facing completion text.
    print(f"{BackgroundColors.GREEN}[RERUN CACHE] {message}{Style.RESET_ALL}")  # Emit console completion message.
    send_telegram_message(TELEGRAM_BOT, [f"[RERUN CACHE] {message}"])  # Reuse existing Telegram notification path.


def resolve_cached_rerun_runs(csv_path: str, config: Optional[dict] = None) -> Tuple[int, int]:
    """
    Resolve source and destination run numbers for cache-driven rerun mode.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: Tuple of source run and destination run.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established global fallback.
    source_cache, source_runs = load_cached_rerun_source_cache(csv_path, config=config)  # Load all valid historical source rows before allocating a destination.
    source_run = max(source_runs) if source_runs else 0  # Report the newest valid contributing source run.
    if not source_cache or source_run < 1:  # Require recoverable source rows for compatibility callers.
        raise ValueError(f"No recoverable cached results found for rerun mode: {csv_path}")  # Fail before destination writes.
    destination_run = resolve_cached_rerun_destination_run(csv_path, config=config)  # Allocate after the highest existing artifact number.
    return source_run, destination_run  # Return resolved source and destination runs.


def load_cached_rerun_source_cache(csv_path: str, config: Optional[dict] = None) -> Tuple[dict, List[int]]:
    """
    Load latest valid cached rows across all discovered source runs.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: Tuple of latest cached rows by identity and contributing run numbers.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established global fallback.
    run_numbers = discover_cache_artifact_run_numbers(csv_path, config=config)  # Discover every allocated cache run artifact.
    if not run_numbers:  # Require at least one historical source artifact.
        raise FileNotFoundError(f"No cache run artifacts found for rerun mode: {csv_path}")  # Surface missing source cache explicitly.
    source_cache: Dict[tuple, dict] = {}  # Accumulate latest valid rows by persisted rerun identity.
    source_runs: List[int] = []  # Track runs that contributed recoverable rows.
    for run_number in run_numbers:  # Load historical runs from oldest to newest.
        run_config = build_experiment_run_config(config, run_number)  # Build run-specific config for production recovery.
        run_cache = load_cache_results(csv_path, config=run_config, notify_discovery=True)  # Recover primary and backup rows through existing cache logic.
        if not run_cache:  # Ignore allocated runs with no recoverable rows.
            continue  # Move to the next discovered run.
        for result_entry in run_cache.values():  # Apply this run's recovered row order.
            cache_identity = build_cached_rerun_identity_from_row(result_entry)  # Preserve only exact persisted rerun duplicates across runs.
            source_cache.pop(cache_identity, None)  # Remove older duplicate identity before storing newer metadata.
            source_cache[cache_identity] = result_entry  # Let newer valid rows supply ordering metadata for duplicate identities.
        source_runs.append(run_number)  # Record one valid contributing source run.
    if not source_cache:  # Reject rerun mode when artifacts contain no usable experiment rows.
        raise ValueError(f"No recoverable cached results found for rerun mode: {csv_path}")  # Fail before destination writes.
    return source_cache, source_runs  # Return latest rows and contributing run numbers.


def resolve_cached_rerun_destination_run(csv_path: str, config: Optional[dict] = None) -> int:
    """
    Resolve the next destination run number for cache-driven rerun mode.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: Next available destination run number.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established global fallback.
    target_run = config.get("stacking", {}).get("cached_rerun_target_run", None)  # Read fixed rerun target.
    if target_run is not None:  # Preserve partial target runs instead of allocating past them.
        return validate_experiment_runs(target_run, "stacking.cached_rerun_target_run")  # Return validated target run.
    run_numbers = discover_cache_artifact_run_numbers(csv_path, config=config)  # Discover every allocated cache artifact.
    if not run_numbers:  # Require a source cache allocation before rerun mode.
        raise FileNotFoundError(f"No cache run artifacts found for rerun mode: {csv_path}")  # Surface missing source cache explicitly.
    destination_run = max(run_numbers) + 1  # Allocate immediately after the highest existing artifact number.
    destination_path = get_cache_file_path(csv_path, config=config, experiment_run=destination_run, legacy=False)  # Resolve destination primary path.
    destination_conflicts = [destination_path, get_cache_backup_path(destination_path), get_cache_lock_path(destination_path)]  # Include all destination artifact paths.
    existing_conflicts = [path for path in destination_conflicts if os.path.exists(path)]  # Detect unexpected destination collisions.
    if existing_conflicts:  # Prevent overwrite or reuse of an existing destination run.
        raise FileExistsError(f"Rerun destination cache run {destination_run} already has artifacts: {existing_conflicts}")  # Surface collision before execution.
    return destination_run  # Return the safe destination run number.


def resolve_cached_rerun_f1_score(result_entry: dict) -> float:
    """
    Resolve cached F1 score used for cache-driven rerun ordering.

    :param result_entry: Cached result entry loaded through the production cache reader.
    :return: Finite cached F1 score.
    """

    f1_value = resolve_result_metric_float(result_entry, "weighted_f1_score")  # Read canonical weighted F1 with legacy f1_score fallback.
    if f1_value is None:  # Reject missing, malformed, and non-finite F1 values.
        raise ValueError(f"Cached result has invalid weighted_f1_score for rerun ordering: {result_entry.get('model_name')}")  # Surface bad source-cache metrics.
    return f1_value  # Return finite F1 score.


def build_cached_rerun_evaluation_plan(
    evaluation_plan: List[Tuple[str, bool, Optional[float], str]],  # Receive the current runtime plan.
    source_cache: dict,  # Receive canonical source cache rows.
    tasks: List[dict],  # Receive generated task descriptors.
    attack_types_combined: Any,  # Receive combined attack scope.
    require_all: bool = False,  # Require full ordering coverage when true.
    ordering_cache: Optional[dict] = None,  # Receive optional F1 ordering cache.
    destination_cache: Optional[dict] = None  # Receive destination rows already completed.
) -> Tuple[List[Tuple[str, bool, Optional[float], str]], dict]:  # Return ordered plan and skip metadata.
    """
    Build a rerun plan from cached entries ordered by descending cached F1.

    :param evaluation_plan: Current generated runtime combinations.
    :param source_cache: Read-only source cache loaded through production recovery.
    :param tasks: Current generated task descriptors.
    :param attack_types_combined: Combined attack scope, or None.
    :param require_all: Whether every generated combination must exist in the source cache.
    :param ordering_cache: Optional complete prior-run cache used only for F1 scheduling.
    :param destination_cache: Optional destination-run cache used only for completed-identity suppression.
    :return: Tuple of rerun evaluation plan and skip-summary metadata.
    """

    return runtime_planning.build_cached_rerun_evaluation_plan(
        evaluation_plan,
        source_cache,
        tasks,
        attack_types_combined,
        require_all,
        ordering_cache,
        destination_cache,
        build_cached_rerun_identity_from_row=build_cached_rerun_identity_from_row,
        find_cached_rerun_result=find_cached_rerun_result,
        resolve_cached_rerun_f1_score=resolve_cached_rerun_f1_score,
    )


def normalize_experiment_run_column(df: pd.DataFrame, expected_experiment_run: int, source_path: str) -> pd.DataFrame:
    """
    Normalize and validate the experiment_run column for one result file.

    :param df: Result DataFrame loaded from disk.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: DataFrame with a validated experiment_run column.
    """

    run_index = validate_experiment_runs(expected_experiment_run, "filename experiment_run")  # Validate the filename-derived run.
    normalized_df = df.copy()  # Preserve caller-owned DataFrames.
    normalized_df.columns = normalized_df.columns.str.strip()  # Normalize header whitespace before column lookup.
    if "experiment_run" not in normalized_df.columns:  # Add the missing run column from the filename.
        normalized_df["experiment_run"] = run_index  # Assign every row to the file's run.
    else:  # Validate every persisted run value when the column exists.
        normalized_df["experiment_run"] = normalized_df["experiment_run"].map(lambda value: parse_persisted_experiment_run_value(value, f"{source_path} experiment_run"))  # Parse each scalar without truncation.
        conflicts = sorted({int(value) for value in normalized_df["experiment_run"].tolist() if int(value) != run_index})  # Collect filename conflicts.
        if conflicts:  # Reject files containing rows from another run.
            raise ValueError(f"{source_path} contains experiment_run values {conflicts} but filename requires {run_index}")  # Surface the inconsistent persisted data.
    return normalized_df  # Return rows with a validated run column.


def normalize_stacking_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Migrate legacy stacking metric columns into the canonical schema.

    :param df: Stacking result DataFrame using current or legacy metric names.
    :return: DataFrame containing canonical metrics without obsolete aggregate columns.
    """

    return evaluation_metrics.normalize_stacking_metric_columns(df)


def normalize_final_results_dataframe(df: pd.DataFrame, config: Optional[dict], expected_experiment_run: int, source_path: str) -> pd.DataFrame:
    """
    Normalize one final-result CSV to the current run-aware schema.

    :param df: Final-result DataFrame loaded from disk.
    :param config: Runtime configuration dictionary.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Normalized final-result DataFrame.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    normalized_df = normalize_stacking_metric_columns(normalize_experiment_run_column(df, expected_experiment_run, source_path))  # Apply run metadata and legacy weighted-metric aliases in memory.
    cache_like_df = normalize_cache_dataframe(normalized_df, config=config, expected_experiment_run=expected_experiment_run)  # Reuse cache schema migration for identity validation.
    deserialize_cache_dataframe(deduplicate_cache_dataframe(cache_like_df))  # Prove canonical identities are recoverable.
    normalized_df["_cache_identity"] = [build_cache_identity_from_row(row) for _, row in cache_like_df.iterrows()]  # Attach canonical identities for final-file dedupe.
    normalized_df = normalized_df.drop_duplicates(subset=["_cache_identity"], keep="last").drop(columns=["_cache_identity"])  # Keep the newest row per logical experiment.
    final_columns = get_stacking_results_csv_columns(config)  # Resolve configured final column order.
    for column in final_columns:  # Preserve configured schema columns after migration.
        if column not in normalized_df.columns:  # Add absent final columns without deleting historical extras.
            normalized_df[column] = None  # Initialize missing final values.
    normalized_df = reorder_and_annotate_dataframe(normalized_df, config=config)  # Apply final CSV ordering and hardware metadata.
    return normalized_df  # Return normalized final-result rows.


def read_validated_final_results_file(final_path: str, config: Optional[dict] = None, expected_experiment_run: Optional[int] = None) -> pd.DataFrame:
    """
    Read and validate one final-result CSV file.

    :param final_path: Final-result CSV path.
    :param config: Runtime configuration dictionary.
    :param expected_experiment_run: Run index encoded by the filename.
    :return: Normalized final-result DataFrame.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    run_index = get_current_experiment_run(config) if expected_experiment_run is None else validate_experiment_runs(expected_experiment_run, "filename experiment_run")  # Resolve expected row run.
    raw_df = pd.read_csv(final_path)  # Load the CSV source with pandas.
    normalized_df = normalize_final_results_dataframe(raw_df, config, run_index, final_path)  # Normalize and validate final rows.
    if normalized_df.empty:  # Reject empty final result files as unusable migration sources.
        raise ValueError("Final-result file produced no recoverable result entries")  # Surface invalid final-result content.
    return normalized_df  # Return normalized final rows.


def write_final_results_dataframe_temporary(final_path: str, result_df: pd.DataFrame, config: Optional[dict], expected_experiment_run: int, purpose: str) -> str:
    """
    Stage one normalized final-result CSV transaction.

    :param final_path: Destination final-result CSV path.
    :param result_df: Complete final-result snapshot to stage.
    :param config: Runtime configuration dictionary.
    :param expected_experiment_run: Run index encoded by the destination filename.
    :param purpose: Short transaction purpose label.
    :return: Validated temporary file path.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    final_dir = os.path.dirname(os.path.abspath(final_path))  # Resolve the destination directory.
    os.makedirs(final_dir, exist_ok=True)  # Ensure the directory exists before staging.
    prepared_df = normalize_final_results_dataframe(result_df, config, expected_experiment_run, final_path)  # Canonicalize the final snapshot before serialization.
    temporary_fd, temporary_path = tempfile.mkstemp(dir=final_dir, prefix=f".{os.path.basename(final_path)}.{purpose}.", suffix=".tmp")  # Allocate a same-directory transaction file.
    temporary_file = None  # Track descriptor ownership during serialization.
    try:  # Serialize, synchronize, and re-read the staged final CSV.
        temporary_file = os.fdopen(temporary_fd, "w", encoding="utf-8", newline="")  # Transfer the descriptor to a text stream.
        temporary_fd = -1  # Mark the descriptor as owned by the stream.
        with temporary_file:  # Close the temporary stream deterministically.
            temporary_file.write(prepared_df.to_csv(index=False, header=True))  # Serialize the final-result snapshot.
            sync_cache_file_data(temporary_file)  # Synchronize staged bytes before validation.
        validated_df = read_validated_final_results_file(temporary_path, config=config, expected_experiment_run=expected_experiment_run)  # Prove the staged file is readable.
        expected_identities = [build_cache_identity_from_row(row) for _, row in normalize_cache_dataframe(prepared_df, config=config, expected_experiment_run=expected_experiment_run).iterrows()]  # Build identities from the authoritative snapshot.
        validated_identities = [build_cache_identity_from_row(row) for _, row in normalize_cache_dataframe(validated_df, config=config, expected_experiment_run=expected_experiment_run).iterrows()]  # Build identities from the staged file.
        if expected_identities != validated_identities:  # Reject identity loss or reordering across serialization.
            raise ValueError("Temporary final-result validation did not preserve every resume identity")  # Prevent publication of inconsistent final results.
        return temporary_path  # Return the staged file ready for replacement.
    except Exception:  # Preserve the original staging failure.
        if temporary_fd >= 0:  # Close the raw descriptor when the stream did not take ownership.
            try:  # Avoid masking the persistence error.
                os.close(temporary_fd)  # Close the raw temporary descriptor.
            except OSError:  # Ignore already-closed descriptors.
                pass  # Preserve the original failure.
        remove_cache_temporary_file(temporary_path)  # Remove incomplete staged content.
        raise  # Surface the staging or validation error.


def persist_final_results_dataframe_atomically(final_path: str, result_df: pd.DataFrame, primary_df: Optional[pd.DataFrame], backup_df: Optional[pd.DataFrame], config: Optional[dict] = None, expected_experiment_run: Optional[int] = None) -> None:
    """Delegate to :func:`cache_storage.persist_final_results_dataframe_atomically` with the active runtime."""
    return cache_storage.persist_final_results_dataframe_atomically(
        final_path, result_df, primary_df, backup_df, config, expected_experiment_run,
        _runtime=sys.modules[__name__],
    )


def migrate_cache_storage_for_reference(csv_path: str, config: Optional[dict] = None) -> None:
    """
    Normalize cache CSV files for one dataset reference before planning.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    legacy_path = Path(get_cache_file_path(csv_path, config=config, experiment_run=1, legacy=True))  # Resolve the old unsuffixed cache path.
    discovered = discover_result_storage_files(str(legacy_path))  # Discover relevant legacy and run-specific cache files.
    grouped_runs = sorted({run_index for _, run_index, _ in discovered})  # Resolve every run with existing cache storage.
    for run_index in grouped_runs:  # Normalize each run-specific cache independently.
        target_path = Path(get_cache_file_path(csv_path, config=config, experiment_run=run_index, legacy=False))  # Resolve the destination run-specific cache.
        backup_path = Path(get_cache_backup_path(str(target_path)))  # Resolve the destination backup cache.
        source_paths = []  # Accumulate sources in recovery precedence order.
        legacy_backup = Path(get_cache_backup_path(str(legacy_path)))  # Resolve the optional legacy backup source.
        if run_index == 1 and legacy_path.is_file():  # Include the unsuffixed cache only as run 1.
            source_paths.append(legacy_path)  # Read legacy cache before current run storage.
        if run_index == 1 and legacy_backup.is_file():  # Include legacy backup even when the legacy primary is missing.
            source_paths.append(legacy_backup)  # Read legacy backup before run-specific storage.
        if backup_path.is_file():  # Include existing run-specific backup before primary.
            source_paths.append(backup_path)  # Preserve backup recovery semantics.
        if target_path.is_file():  # Include existing run-specific primary last.
            source_paths.append(target_path)  # Let primary rows win duplicate identities.
        source_frames = []  # Accumulate valid normalized sources.
        primary_df = None  # Track the validated target primary.
        backup_df = None  # Track the validated target backup.
        with cache_file_lock(str(target_path), exclusive=True):  # Serialize migration with writers for this run.
            for source_path in source_paths:  # Read every source under the target lock.
                try:  # Validate each source through the production cache reader.
                    source_df, _ = read_validated_cache_file(str(source_path), config=config, expected_experiment_run=run_index)  # Normalize missing run columns from the filename.
                except Exception as exc:  # Exclude unusable or conflicting files from the merge.
                    print(f"{BackgroundColors.YELLOW}Warning: Cache migration skipped unusable source {BackgroundColors.CYAN}{source_path}{BackgroundColors.YELLOW}: {exc}{Style.RESET_ALL}")  # Report the exact source failure.
                    continue  # Continue with remaining recovery sources.
                if source_path == target_path:  # Remember the valid primary for backup preservation.
                    primary_df = source_df  # Store validated primary rows.
                elif source_path == backup_path:  # Remember the valid backup for rollback preservation.
                    backup_df = source_df  # Store validated backup rows.
                source_frames.append(source_df)  # Retain valid rows for merging.
            if not source_frames:  # Leave storage untouched when no valid source exists.
                continue  # Move to the next run.
            merged_df = prepare_cache_dataframe(pd.concat(source_frames, ignore_index=True), config=config, expected_experiment_run=run_index)  # Merge and dedupe by canonical identity.
            recovered_count = 0  # Keep artifact recovery absent when historical model recovery is disabled.
            if config.get("stacking", {}).get("model_recovery", False):  # Gate artifact recovery at its boundary.
                artifact_root = target_path.parent  # Resolve run cache artifact directory.
                merged_df, recovered_count = backfill_saved_evaluation_metrics(  # Recover historical artifacts.
                    merged_df, artifact_root
                )
            if recovered_count:  # Report successful cache-row artifact recovery.
                message = f"[ARTIFACT RECOVERY] Recovered {recovered_count} cache row(s): "  # Build message.
                output = f"{BackgroundColors.GREEN}{message}{BackgroundColors.CYAN}"  # Add colors.
                output += f"{target_path}{Style.RESET_ALL}"  # Add target path.
                print(output)  # Report count.
            storage_is_current = (  # Detect a fully synchronized canonical cache without mutating it.
                primary_df is not None  # Require validated primary content.
                and backup_df is not None  # Require validated backup content.
                and cache_file_schema_is_current(str(target_path), config=config)  # Require canonical primary columns.
                and cache_file_schema_is_current(str(backup_path), config=config)  # Require canonical backup columns.
                and primary_df.reset_index(drop=True).equals(  # Require authoritative primary content.
                    merged_df.reset_index(drop=True)  # Compare normalized authoritative rows.
                )  # Finish primary content comparison.
                and backup_df.reset_index(drop=True).equals(  # Require synchronized backup content.
                    merged_df.reset_index(drop=True)  # Compare normalized authoritative rows.
                )  # Finish backup content comparison.
            )  # Finish canonical cache state comparison.
            if storage_is_current:  # Keep repeated migration byte-stable once primary and backup are canonical mirrors.
                continue  # Skip unnecessary atomic replacement.
            persist_cache_dataframe_atomically(str(target_path), merged_df, primary_df, backup_df, config=config, expected_experiment_run=run_index)  # Publish normalized cache and backup atomically.
            print(f"{BackgroundColors.GREEN}[STARTUP MIGRATION] Normalized cache results for run {run_index}: {BackgroundColors.CYAN}{target_path}{Style.RESET_ALL}")  # Report cache migration.


def migrate_final_storage_for_reference(csv_path: str, config: Optional[dict] = None) -> None:
    """
    Normalize final-result CSV files for one dataset reference before planning.

    :param csv_path: Dataset file or directory identity used for final-result placement.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    legacy_path = get_stacking_results_file_path(csv_path, config=config, experiment_run=1, legacy=True)  # Resolve the old unsuffixed final-result path.
    discovered = discover_result_storage_files(str(legacy_path))  # Discover relevant legacy and run-specific final files.
    grouped_runs = sorted({run_index for _, run_index, _ in discovered})  # Resolve every run with existing final-result storage.
    for run_index in grouped_runs:  # Normalize each run-specific final file independently.
        target_path = get_stacking_results_file_path(csv_path, config=config, experiment_run=run_index, legacy=False)  # Resolve the destination run-specific final file.
        backup_path = Path(get_cache_backup_path(str(target_path)))  # Resolve the final-result backup path.
        source_paths = []  # Accumulate sources in recovery precedence order.
        legacy_backup = Path(get_cache_backup_path(str(legacy_path)))  # Resolve the optional legacy final backup source.
        if run_index == 1 and legacy_path.is_file():  # Include the unsuffixed final only as run 1.
            source_paths.append(legacy_path)  # Read legacy final before current run storage.
        if run_index == 1 and legacy_backup.is_file():  # Include legacy backup even when the legacy primary is missing.
            source_paths.append(legacy_backup)  # Read legacy backup before run-specific storage.
        if backup_path.is_file():  # Include existing run-specific backup before primary.
            source_paths.append(backup_path)  # Preserve backup recovery semantics.
        if target_path.is_file():  # Include existing run-specific primary last.
            source_paths.append(target_path)  # Let primary rows win duplicate identities.
        source_frames = []  # Accumulate valid normalized final sources.
        primary_df = None  # Track the validated target primary.
        backup_df = None  # Track the validated target backup.
        with cache_file_lock(str(target_path), exclusive=True):  # Serialize migration with final writers for this run.
            for source_path in source_paths:  # Read every source under the target lock.
                try:  # Validate each source through the final-result reader.
                    source_df = read_validated_final_results_file(str(source_path), config=config, expected_experiment_run=run_index)  # Normalize missing run columns from the filename.
                except Exception as exc:  # Exclude unusable or conflicting files from the merge.
                    print(f"{BackgroundColors.YELLOW}Warning: Final-result migration skipped unusable source {BackgroundColors.CYAN}{source_path}{BackgroundColors.YELLOW}: {exc}{Style.RESET_ALL}")  # Report the exact source failure.
                    continue  # Continue with remaining recovery sources.
                if source_path == target_path:  # Remember the valid primary for backup preservation.
                    primary_df = source_df  # Store validated primary rows.
                elif source_path == backup_path:  # Remember the valid backup for rollback preservation.
                    backup_df = source_df  # Store validated backup rows.
                source_frames.append(source_df)  # Retain valid rows for merging.
            if not source_frames:  # Leave storage untouched when no valid source exists.
                continue  # Move to the next run.
            merged_df = normalize_final_results_dataframe(pd.concat(source_frames, ignore_index=True), config, run_index, str(target_path))  # Merge and dedupe final rows by canonical identity.
            recovered_count = 0  # Keep artifact recovery absent when historical model recovery is disabled.
            if config.get("stacking", {}).get("model_recovery", False):  # Gate artifact recovery at its boundary.
                cache_path = get_cache_file_path(  # Resolve run-specific cache store.
                    csv_path, config=config, experiment_run=run_index, legacy=False  # Use exact result reference and run.
                )  # Finish cache path resolution.
                artifact_root = Path(cache_path).parent  # Resolve scientific artifact directory.
                merged_df, recovered_count = backfill_saved_evaluation_metrics(  # Recover historical artifacts.
                    merged_df, artifact_root
                )
            if recovered_count:  # Report successful final-row artifact recovery.
                message = f"[ARTIFACT RECOVERY] Recovered {recovered_count} final row(s): "  # Build message.
                output = f"{BackgroundColors.GREEN}{message}{BackgroundColors.CYAN}"  # Add colors.
                output += f"{target_path}{Style.RESET_ALL}"  # Add target path.
                print(output)  # Report count.
            final_columns = get_stacking_results_csv_columns(config)  # Resolve canonical final-result order once.
            primary_is_current = (  # Preserve authoritative canonical primary content when merge adds nothing.
                primary_df is not None  # Require validated primary content.
                and result_file_schema_is_current(  # Require canonical primary columns.
                    str(target_path), final_columns, allow_additional_columns=True  # Inspect the primary header.
                )  # Finish primary schema comparison.
                and primary_df.reset_index(drop=True).equals(  # Require unchanged authoritative content.
                    merged_df.reset_index(drop=True)  # Compare normalized authoritative rows.
                )  # Finish authoritative content comparison.
            )  # Finish primary state comparison.
            backup_schema_is_current = (  # Require migrated backup columns before idempotent skip.
                backup_df is not None  # Require validated backup content.
                and result_file_schema_is_current(  # Require canonical backup columns.
                    str(backup_path), final_columns, allow_additional_columns=True  # Inspect the backup header.
                )  # Finish backup schema comparison.
            )  # Finish backup schema comparison.
            if primary_is_current and backup_schema_is_current:  # Preserve byte-stable rolling final storage.
                continue  # Skip unnecessary atomic replacement.
            persist_final_results_dataframe_atomically(str(target_path), merged_df, primary_df, backup_df, config=config, expected_experiment_run=run_index)  # Publish normalized final and backup atomically.
            print(f"{BackgroundColors.GREEN}[STARTUP MIGRATION] Normalized final results for run {run_index}: {BackgroundColors.CYAN}{target_path}{Style.RESET_ALL}")  # Report final-result migration.


def migrate_result_storage_files_for_reference(csv_path: str, config: Optional[dict] = None) -> None:
    """
    Normalize cache and final-result CSV files for one dataset reference.

    :param csv_path: Dataset file or directory identity used for result placement.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    migrate_cache_storage_for_reference(csv_path, config=config)  # Normalize cache storage before cache lookup.
    migrate_final_storage_for_reference(csv_path, config=config)  # Normalize final-result storage before final publication.


def migrate_experiment_result_files_for_startup(input_path: str, files_to_process: List[str], execution_mode: str, config: Optional[dict] = None) -> None:
    """
    Normalize active experiment result files before scheduling begins.

    :param input_path: Dataset path currently being processed.
    :param files_to_process: Ordered dataset files selected for the active execution.
    :param execution_mode: Resolved execution mode.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    references = []  # Accumulate dataset references relevant to this execution mode.
    if execution_mode in ("both", "separate_files"):  # Include every separate-file result store used by this execution.
        references.extend((str(file_path), config) for file_path in files_to_process)  # Add file-scoped cache and final stores.
    if execution_mode in ("both", "combined_files") and files_to_process:  # Include the combined directory result store used by this execution.
        combined_reference = resolve_combined_files_dataset_identity(files_to_process).rstrip("/")  # Derive the combined result reference before planning.
        combined_config = copy.deepcopy(config)  # Isolate the combined final filename override.
        combined_stacking_config = dict(combined_config.get("stacking", {}))  # Copy stacking settings for the override.
        combined_stacking_config["results_filename"] = combined_stacking_config.get("combined_files_results_filename", "Stacking_Classifiers_CombinedFiles_Results.csv")  # Use the combined final CSV base.
        combined_config["stacking"] = combined_stacking_config  # Store the isolated combined stacking config.
        references.append((combined_reference, combined_config))  # Add combined cache and final stores.
    for reference_path, reference_config in references:  # Normalize every active storage reference once.
        migrate_result_storage_files_for_reference(reference_path, config=reference_config)  # Complete migration before any plan construction.


FEATURE_PROCESS_START_METHOD = "spawn"  # Select clean-interpreter feature workers without inheriting initialized native thread pools
FEATURE_PROCESS_STATUS_FIELDS = ("total", "cached", "pending", "running", "computed", "failed", "skipped", "completed")  # Define synchronized global and feature-local status fields
FEATURE_PROCESS_STATUS_INDEX = {name: index for index, name in enumerate(FEATURE_PROCESS_STATUS_FIELDS)}  # Resolve compact shared-array positions by status name
SKIP_RULE_FEATURE_ALIASES = {"Full Features": ("full", "full_features", "full-features", "Full Features"), "Explicit Features": ("explicit", "explicit_features", "explicit-features", "Explicit Features"), "Extra Trees Features": ("extra_trees", "extratrees", "extra-trees", "Extra Trees", "Extra Trees Features"), "GA Features": ("ga", "genetic_algorithm", "genetic-algorithm", "Genetic Algorithm", "GA Features"), "PCA Components": ("pca", "pca_components", "pca-components", "PCA Components"), "RFE Features": ("rfe", "rfe_features", "rfe-features", "RFE Features")}  # Map feature-set aliases to runtime names.
SKIP_RULE_CLASSIFIER_ALIASES = {"Random Forest": ("random_forest", "randomforest", "random-forest", "Random Forest"), "SVM": ("svm", "support_vector_machine", "support-vector-machine", "Support Vector Machine"), "XGBoost": ("xgboost", "xgb", "XGBoost"), "Logistic Regression": ("logistic_regression", "logistic-regression", "Logistic Regression"), "KNN": ("knn", "k_nearest_neighbors", "k-nearest-neighbors", "K Nearest Neighbors"), "Nearest Centroid": ("nearest_centroid", "nearest-centroid", "Nearest Centroid"), "Gradient Boosting": ("gradient_boosting", "gradient-boosting", "Gradient Boosting"), "LightGBM": ("lightgbm", "lgbm", "LightGBM"), "MLP (Neural Net)": ("mlp", "mlp_neural_net", "mlp-neural-net", "neural_net", "Neural Net", "MLP Neural Net"), "FT-Transformer": ("ft_transformer", "ft-transformer", "FT Transformer"), "Tabular ResNet": ("tabular_resnet", "tabular-resnet", "Tabular ResNet"), "ResNet18": ("resnet18", "resnet_18", "resnet-18", "ResNet18"), "AutoEncoder": ("autoencoder", "auto_encoder", "auto-encoder", "AutoEncoder"), "LSTM": ("lstm", "LSTM"), "Extra Trees": ("extra_trees_classifier", "extra_trees", "extra-trees", "Extra Trees"), "Decision Tree": ("decision_tree", "decision-tree", "Decision Tree"), "StackingClassifier": ("stacking", "stacking_classifier", "stacking-classifier", "StackingClassifier")}  # Map classifier aliases to runtime names.
SKIP_RULE_HYPERPARAMETER_ALIASES = {"Default Hyperparameters": ("default", "default_hyperparameters", "default-hyperparameters", "Default Hyperparameters"), "Optimized Hyperparameters": ("optimized", "optimized_hyperparameters", "optimized-hyperparameters", "Optimized Hyperparameters")}  # Map hyperparameter aliases to runtime labels.


def resolve_skip_combination_rules_source(file_config: dict, cli_args: Any) -> str:  # Resolve skip-rule configuration source.
    """
    Resolve skip-combination precedence source.

    :param file_config: Raw configuration loaded from YAML.
    :param cli_args: Parsed CLI arguments or None.
    :return: Source label for logging.
    """

    if cli_args is not None and getattr(cli_args, "skip_combination", None) is not None:  # Detect explicit repeatable CLI rules.
        return "CLI"  # Report CLI replacement source.
    if isinstance(file_config, dict) and "skip_combinations" in file_config.get("stacking", {}):  # Detect YAML-provided rule list.
        return "YAML"  # Report YAML source.
    return "Default"  # Report internal default source.


def resolve_only_combination_rules_source(file_config: dict, cli_args: Any) -> str:
    """
    Resolve only-combination precedence source.

    :param file_config: Raw configuration loaded from YAML.
    :param cli_args: Parsed CLI arguments or None.
    :return: Source label for logging.
    """

    if cli_args is not None and getattr(cli_args, "only_combination", None) is not None:  # Detect explicit repeatable CLI rules.
        return "CLI"  # Report CLI replacement source.
    if isinstance(file_config, dict) and "only_combinations" in file_config.get("stacking", {}):  # Detect YAML-provided allowlist.
        return "YAML"  # Report YAML source.
    return "Default"  # Report internal default source.


def validate_feature_set_workers(value: Any, source: str = "evaluation.feature_set_workers") -> dict:  # Normalize and validate persistent feature-set process counts
    """
    Normalize persistent feature-set process counts.

    :param value: Mapping or comma-separated feature-set worker specification.
    :param source: User-facing setting name used in validation errors.
    :return: Dictionary containing validated Full, GA, PCA, RFE, and Extra Trees process counts.
    """

    return cli_config.validate_feature_set_workers(value, source, FEATURE_SET_WORKER_KEYS=FEATURE_SET_WORKER_KEYS)


def apply_stacking_only_mode(config):
    """
    Apply the isolated stacking classifier execution settings.

    :param config: Merged stacking pipeline configuration.
    :return: Configuration restricted to stacking classifier evaluation when requested.
    """

    return cli_config.apply_stacking_only_mode(config)


def apply_automl_only_mode(config):
    """
    Apply the isolated AutoML execution settings.

    :param config: Merged stacking pipeline configuration.
    :return: Configuration restricted to the AutoML pipeline when requested.
    """

    return cli_config.apply_automl_only_mode(config)


def merge_configs(defaults, file_config, cli_args):
    """
    Merge configurations with priority: CLI > file > defaults.
    
    :param defaults: Default configuration dictionary
    :param file_config: Configuration from file
    :param cli_args: Parsed CLI arguments
    :return: Merged configuration dictionary
    """

    try:
        config = deep_merge_dicts(defaults, file_config)  # Merge file config into defaults
        config.setdefault("stacking", {})["random_forest_performance"] = resolve_rf_prediction_settings(config, cli_args)
        gb_settings = config["stacking"].setdefault("gradient_boosting_performance", {})
        gb_rows = getattr(cli_args, "gb_prediction_block_rows", None)
        gb_settings["prediction_block_rows"] = validate_gradient_prediction_rows(
            gb_settings.get("prediction_block_rows", "auto") if gb_rows is None else gb_rows)
        gb_train_workers = getattr(cli_args, "gb_training_workers", None)
        gb_settings["training_workers"] = validate_gradient_training_workers(
            gb_settings.get("training_workers", "auto") if gb_train_workers is None else gb_train_workers)
        
        classification_mode = config.get("execution", {}).get("classification_mode", None)  # Read classification_mode from config if present
        if classification_mode is not None:  # If classification_mode was explicitly set in config
            _LEGACY_MODES = {"binary": "separate_files", "multiclass": "combined_files", "multi-class": "combined_files"}  # Backward compatibility map for legacy execution mode names
            config["execution"]["execution_mode"] = _LEGACY_MODES.get(classification_mode, classification_mode)  # Normalize legacy mode name to canonical value before assigning
        
        if not isinstance(config.get("stacking", {}).get("keep_trained_models", False), bool):
            raise ValueError("stacking.keep_trained_models must be a boolean")
        if cli_args is None:  # If no CLI args
            config = apply_stacking_only_mode(config)  # Apply a stacking-only setting supplied by config.yaml.
            config = apply_automl_only_mode(config)  # Apply an AutoML-only setting supplied by config.yaml.
            config.setdefault("stacking", {})["experiment_runs"] = validate_experiment_runs(config.get("stacking", {}).get("experiment_runs", 1))  # Normalize the YAML-over-default run count.
            validate_feature_extraction_n_jobs(config.get("evaluation", {}).get("feature_extraction_n_jobs", 1))  # Validate the effective file or default feature extraction setting.
            config.setdefault("evaluation", {})["feature_set_workers"] = validate_feature_set_workers(config.get("evaluation", {}).get("feature_set_workers", None))  # Normalize the effective persistent process mapping
            config["evaluation"]["training_progress_interval_minutes"] = validate_training_progress_interval_minutes(config["evaluation"].get("training_progress_interval_minutes", DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES))  # Validate the YAML-over-default progress interval.
            skip_source = resolve_skip_combination_rules_source(file_config, cli_args)  # Resolve skip-rule source without CLI overrides.
            only_source = resolve_only_combination_rules_source(file_config, cli_args)  # Resolve only-rule source without CLI overrides.
            skip_alias_lookup = build_alias_lookup(SKIP_RULE_FEATURE_ALIASES, SKIP_RULE_CLASSIFIER_ALIASES, SKIP_RULE_HYPERPARAMETER_ALIASES)  # Build skip-rule aliases from runtime names.
            config.setdefault("stacking", {})["skip_combinations_source"] = skip_source  # Store user-readable skip-rule source.
            config["stacking"]["compiled_skip_combinations"] = compile_skip_combination_rules(config.get("stacking", {}).get("skip_combinations", []), skip_source, skip_alias_lookup)  # Parse skip rules once before datasets load.
            config["stacking"]["only_combinations_source"] = only_source  # Store user-readable only-rule source.
            config["stacking"]["compiled_only_combinations"] = compile_only_combination_rules(config.get("stacking", {}).get("only_combinations", []), only_source, skip_alias_lookup)  # Parse allowlist rules once before datasets load.
            return config  # Return merged config
        
        cli_config.apply_execution_overrides(config, cli_args)

        cli_config.apply_resource_and_cache_overrides(config, cli_args, validate_feature_extraction_n_jobs, validate_feature_set_workers, validate_cached_rerun_count, validate_experiment_runs, validate_training_progress_interval_minutes)

        cli_config.apply_feature_and_memory_overrides(config, cli_args)

        config = apply_stacking_only_mode(config)  # Enforce the isolated pipeline after every CLI override is resolved.
        config = apply_automl_only_mode(config)  # Enforce the isolated AutoML pipeline after every CLI override is resolved.
        validate_feature_extraction_n_jobs(config.get("evaluation", {}).get("feature_extraction_n_jobs", 1))  # Validate the effective feature extraction setting after CLI precedence is applied.
        config.setdefault("stacking", {})["experiment_runs"] = validate_experiment_runs(config.get("stacking", {}).get("experiment_runs", 1))  # Normalize the final repeated-run count after CLI precedence.
        config.setdefault("evaluation", {})["feature_set_workers"] = validate_feature_set_workers(config.get("evaluation", {}).get("feature_set_workers", None))  # Normalize the final persistent process mapping after CLI precedence
        config["evaluation"]["training_progress_interval_minutes"] = validate_training_progress_interval_minutes(config["evaluation"].get("training_progress_interval_minutes", DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES))  # Normalize the final validated progress interval after CLI precedence.
        skip_source = resolve_skip_combination_rules_source(file_config, cli_args)  # Resolve final skip-rule source after CLI precedence.
        only_source = resolve_only_combination_rules_source(file_config, cli_args)  # Resolve final only-rule source after CLI precedence.
        skip_alias_lookup = build_alias_lookup(SKIP_RULE_FEATURE_ALIASES, SKIP_RULE_CLASSIFIER_ALIASES, SKIP_RULE_HYPERPARAMETER_ALIASES)  # Build skip-rule aliases from runtime names.
        config.setdefault("stacking", {})["skip_combinations_source"] = skip_source  # Store final user-readable skip-rule source.
        config["stacking"]["compiled_skip_combinations"] = compile_skip_combination_rules(config.get("stacking", {}).get("skip_combinations", []), skip_source, skip_alias_lookup)  # Parse skip rules once before datasets load.
        config["stacking"]["only_combinations_source"] = only_source  # Store final user-readable only-rule source.
        config["stacking"]["compiled_only_combinations"] = compile_only_combination_rules(config.get("stacking", {}).get("only_combinations", []), only_source, skip_alias_lookup)  # Parse allowlist rules once before datasets load.
        return config  # Return final merged configuration
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def initialize_config(config_path=None, cli_args=None):
    """
    Initialize global CONFIG with merged configuration.
    
    :param config_path: Path to config file (None for default)
    :param cli_args: Parsed CLI arguments (None for no CLI overrides)
    :return: Merged configuration dictionary
    """

    try:
        defaults = get_default_config()  # Get default configuration
        file_config = load_config_file(config_path)  # Load file configuration
        config = merge_configs(defaults, file_config, cli_args)  # Merge all configurations
        assign_execution_id(config)  # Create one unique top-level execution ID before workers receive config copies.
        
        global CONFIG  # Access global CONFIG
        CONFIG = config  # Set global CONFIG
        
        return config  # Return merged configuration
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def initialize_logger(config=None):
    """
    Initialize logger using configuration.
    
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        
        global logger  # Access global logger
        
        logs_dir = config.get("paths", {}).get("logs_dir", "./Logs")  # Get logs directory
        clean = config.get("logging", {}).get("clean", True)  # Get clean flag
        
        os.makedirs(logs_dir, exist_ok=True)  # Ensure logs directory exists
        log_stem = "automl_only" if config.get("stacking", {}).get("automl_only", False) else ("stacking_only" if config.get("stacking", {}).get("stacking_only", False) else Path(__file__).stem)  # Isolate each requested mode from concurrent full-pipeline output.
        log_path = Path(logs_dir) / f"{log_stem}.log"  # Build log file path
        
        logger = Logger(str(log_path), clean=clean, timestamp_timezone=SAO_PAULO_TIMEZONE_NAME)  # Create one São Paulo timestamped Logger instance
        runtime_logging.redirect_streams(logger, sys)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def verbose_output(true_string="", false_string="", config=None):
    """
    Output a message if verbose mode is enabled in configuration.

    :param true_string: The string to be outputted if verbose is enabled.
    :param false_string: The string to be outputted if verbose is disabled.
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None.
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        
        verbose = config.get("execution", {}).get("verbose", False)  # Get verbose flag
        
        runtime_logging.emit_verbose(verbose, true_string, false_string, print)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def verify_dot_env_file(config=None):
    """
    Verify if the .env file exists in the current directory.

    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: True if the .env file exists, False otherwise.
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        
        verify_env = config.get("telegram", {}).get("verify_env", True)  # Get verify_env flag
        
        if not verify_env:  # If verification is disabled
            return True  # Skip verification
        
        return dataset_paths.verify_env_file(__file__, Path, print, BackgroundColors, Style)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def setup_telegram_bot(config=None, start_inbound_listener=False):
    """
    Set up the Telegram bot for progress messages.

    :param config: Configuration dictionary (uses global CONFIG if None)
    :param start_inbound_listener: Whether this process should own inbound Telegram polling
    :return: None.
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        
        telegram_enabled = config.get("telegram", {}).get("enabled", True)  # Get telegram enabled flag
        
        if not telegram_enabled:  # If Telegram is disabled
            return  # Skip setup
        
        verbose_output(
            f"{BackgroundColors.GREEN}Setting up Telegram bot for messages...{Style.RESET_ALL}", config=config
        )  # Output the verbose message

        verify_dot_env_file(config)  # Verify if the .env file exists

        global TELEGRAM_BOT  # Declare the module-global telegram_bot variable

        try:  # Try to initialize the Telegram bot
            TELEGRAM_BOT = TelegramBot()  # Initialize Telegram bot for progress messages
            telegram_module.TELEGRAM_BOT = TELEGRAM_BOT  # Share the initialized bot with the imported exception sender
            notification_context.publish_device_context(telegram_module, __file__, system_name=platform.system, basename=os.path.basename)
            telegram_module.EXECUTION_ID = ensure_execution_id(config)  # Share the stable execution identity with outbound Telegram formatting
            if start_inbound_listener:  # Only the top-level controller should consume Telegram updates
                TELEGRAM_BOT.start_inbound_listener()  # Start non-blocking configured-chat inbound delivery
        except Exception as e:
            print(f"{BackgroundColors.RED}Failed to initialize Telegram bot: {e}{Style.RESET_ALL}")  # Report initialization failure to terminal
            TELEGRAM_BOT = None  # Set to None if initialization fails
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        notification_context.report_exception(e, send_exception_via_telegram)
        raise  # Re-raise to preserve original failure semantics


def set_threads_limit_based_on_ram(config=None):
    """
    Sets threads limit to 1 if system RAM is below threshold to avoid memory issues.

    Also enforces n_jobs=1 in config when RAM is constrained or low_memory is active,
    so all downstream model instantiation respects the safe parallelism ceiling and
    prevents OOM-induced process termination during parallel model fitting.

    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Threads limit value
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Verifying system RAM to set threads_limit...{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        threads_limit = config.get("evaluation", {}).get("threads_limit", 2)  # Get threads limit from config
        ram_threshold = config.get("evaluation", {}).get("ram_threshold_gb", 32)  # Get RAM threshold from config
        ram_gb = psutil.virtual_memory().total / (1024**3)  # Get total system RAM in GB

        if ram_gb <= ram_threshold:  # If RAM is less than or equal to threshold
            threads_limit = 1  # Set threads_limit to 1
            verbose_output(
                f"{BackgroundColors.YELLOW}System RAM is {ram_gb:.1f}GB (<={ram_threshold}GB). Setting threads_limit to 1.{Style.RESET_ALL}",
                config=config
            )

        low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag to determine if model-level parallelism must also be restricted
        current_n_jobs = config.get("evaluation", {}).get("n_jobs", 1)  # Read the currently configured n_jobs value before any override
        effective_n_jobs = 1 if (threads_limit == 1 or low_memory) else current_n_jobs  # Force n_jobs to 1 when RAM-constrained or low_memory is active to prevent OOM during parallel model fitting
        config.setdefault("evaluation", {})["n_jobs"] = effective_n_jobs  # Write effective n_jobs back into config so all downstream model instantiation respects the safe value

        if effective_n_jobs != current_n_jobs:  # Verify if n_jobs was actually changed to issue a visible diagnostic
            reason = "low_memory=True" if low_memory else f"ram_gb={ram_gb:.1f}GB (<={ram_threshold}GB)"  # Determine the specific reason that triggered the n_jobs override
            print(f"{BackgroundColors.YELLOW}[RESOURCE GUARD] n_jobs overridden: {BackgroundColors.CYAN}{current_n_jobs}{BackgroundColors.YELLOW} -> {BackgroundColors.CYAN}{effective_n_jobs}{BackgroundColors.YELLOW} (reason: {reason}). Prevents OOM during parallel model fitting.{Style.RESET_ALL}")  # Inform operator that n_jobs was limited for OOM safety
            send_telegram_message(TELEGRAM_BOT, f"[RESOURCE GUARD] n_jobs overridden: {current_n_jobs} -> {effective_n_jobs} (reason: {reason}). Prevents OOM during parallel model fitting.")  # Notify Telegram about the resource guard activation for remote monitoring

        return threads_limit  # Return the threads limit value
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def resolve_feature_extraction_n_jobs(config=None) -> Tuple[int, int, Optional[str]]:  # Resolve requested and RAM-safe feature extraction thread counts.
    """
    Resolve requested and effective feature extraction thread counts.

    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: Tuple of requested value, effective value, and optional adjustment reason.
    """

    if config is None:  # Use global configuration when no explicit configuration is supplied.
        config = CONFIG  # Assign the global runtime configuration.

    requested_n_jobs = validate_feature_extraction_n_jobs(config.get("evaluation", {}).get("feature_extraction_n_jobs", 1))  # Read and validate the independent feature extraction setting.
    available_cpus = max(1, os.cpu_count() or 1)  # Resolve a safe positive CPU availability value.
    effective_n_jobs = available_cpus if requested_n_jobs == -1 else min(requested_n_jobs, available_cpus)  # Resolve all-CPU mode and prevent CPU oversubscription.
    adjustment_reasons = []  # Accumulate only reasons that reduce the requested feature extraction capacity.
    if requested_n_jobs > available_cpus:  # Detect a fixed request above available CPU capacity.
        adjustment_reasons.append(f"requested value exceeds {available_cpus} available CPUs")  # Record the CPU-capacity reduction reason.

    low_memory = bool(config.get("execution", {}).get("low_memory", False))  # Read the existing low-memory safety setting.
    ram_threshold = float(config.get("evaluation", {}).get("ram_threshold_gb", 32))  # Read the existing classifier RAM threshold without changing it.
    ram_gb = psutil.virtual_memory().total / (1024**3)  # Read total system RAM using the existing project mechanism.
    ram_constrained = ram_gb <= ram_threshold  # Apply the existing RAM threshold comparison to feature extraction.
    if effective_n_jobs != 1 and (low_memory or ram_constrained):  # Force sequential feature extraction under the existing memory safety conditions.
        effective_n_jobs = 1  # Reduce PCA numerical work to one thread for RAM safety.
        adjustment_reasons.append("low_memory=True" if low_memory else f"ram_gb={ram_gb:.1f}GB (<={ram_threshold:g}GB)")  # Record the exact memory safety reason.

    adjustment_reason = "; ".join(adjustment_reasons) if adjustment_reasons else None  # Format an optional concise adjustment reason.
    return requested_n_jobs, effective_n_jobs, adjustment_reason  # Return independent requested and effective feature extraction values.


def resolve_entry_with_trailing_space(current_path: str, entry: str, stripped_part: str) -> str:
    """
    Resolve and optionally rename a directory entry with trailing spaces.

    :param current_path: Current directory path.
    :param entry: Directory entry name.
    :param stripped_part: Normalized target name without surrounding spaces.
    :return: Resolved path after optional rename.
    """

    return dataset_paths.resolve_entry_with_trailing_space(
        current_path, entry, stripped_part, verbose_output=verbose_output,
        colors=BackgroundColors, style=Style,
    )


def resolve_full_trailing_space_path(filepath: str) -> str:
    """
    Resolve trailing space issues across all path components.

    :param filepath: Path to resolve potential trailing space mismatches.
    :return: Corrected full path if matches are found, otherwise original filepath.
    """

    return dataset_paths.resolve_full_trailing_space_path(
        filepath, verbose_output=verbose_output,
        colors=BackgroundColors, style=Style,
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
            filepath, source_file=__file__, verbose_output=verbose_output,
            colors=BackgroundColors, style=Style,
            resolve_full_trailing_space_path=resolve_full_trailing_space_path,
        )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def get_files_to_process(directory_path, file_extension=".csv", config=None):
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
            f"{BackgroundColors.GREEN}Getting all {BackgroundColors.CYAN}{file_extension}{BackgroundColors.GREEN} files in: {BackgroundColors.CYAN}{directory_path}{Style.RESET_ALL}",
            config=config
        )  # Verbose: starting file collection
        verify_filepath_exists(directory_path)  # Validate directory path exists

        if not os.path.isdir(directory_path):  # Verify if path is a valid directory
            verbose_output(
                f"{BackgroundColors.RED}Not a directory: {BackgroundColors.CYAN}{directory_path}{Style.RESET_ALL}",
                config=config
            )  # Verbose: invalid directory
            return []  # Return empty list for invalid paths

        match_filenames = config.get("stacking", {}).get("match_filenames_to_process", [""])  # Get match filenames from config
        ignore_files = config.get("stacking", {}).get("ignore_files", [])  # Get ignore files from config
        
        match_names = (
            set(match_filenames) if match_filenames not in ([], [""], [" "]) else None
        )  # Load match list or None
        if match_names:
            verbose_output(
                f"{BackgroundColors.GREEN}Filtering to filenames: {BackgroundColors.CYAN}{match_names}{Style.RESET_ALL}",
                config=config
            )  # Verbose: applying filename filter

        return file_discovery.discover_files(
            directory_path, file_extension, match_names,
            lambda filename, item_path: any((ignore == filename or ignore == item_path for ignore in ignore_files)),
            lambda filename: verbose_output(f'{BackgroundColors.YELLOW}Ignoring {BackgroundColors.CYAN}{filename}{BackgroundColors.YELLOW} (listed in IGNORE_FILES){Style.RESET_ALL}', config=config),
            lambda filename: verbose_output(f'{BackgroundColors.YELLOW}Skipping {BackgroundColors.CYAN}{filename}{BackgroundColors.YELLOW} (not in MATCH_FILENAMES_TO_PROCESS){Style.RESET_ALL}', config=config), filesystem=os,
        )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def order_files_by_size_descending(files_list: List[str], config: Optional[dict] = None) -> List[str]:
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
                print(f"{BackgroundColors.RED}[ERROR] Failed to read file size for {BackgroundColors.CYAN}{resolved_path}{BackgroundColors.RED}: {e}{Style.RESET_ALL}")  # Log size-read failure before aborting
                raise  # Preserve failure instead of silently dropping files or guessing order

        ordered_files = sorted(files_list, key=lambda file_path: (-file_sizes[file_path], resolved_paths[file_path]))  # Sort by size descending and resolved path ascending for ties
        return ordered_files  # Return ordered paths using the caller-provided path strings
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

    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Extracting dataset name from CSV path: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}"
        )
        return run_metadata.get_dataset_name(input_path)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def detect_label_column(columns):
    """
    Try to guess the label column based on common naming conventions.

    :param columns: List of column names.
    :return: The name of the label column if found, else None.
    """

    try:  # Wrap full function logic to ensure production-safe monitoring
        candidates = ["label", "class", "target", "y", "category"]  # Common label column names to verify for exact matches

        return label_detection.detect_label(columns, candidates)
    except Exception as e:  # Catch any exception for safe logging
        print(str(e))  # Output error for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Notify via Telegram
        raise  # Preserve original failure behavior


def process_single_file(f, config=None):
    """
    Process a single dataset file: load, preprocess, and extract target and features.

    :param f: Path to the dataset CSV file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (df_clean, target_col, feat_cols) or None if invalid
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        
        progress_idx = config.get("execution", {}).get("progress_index", None)  # Get progress index from config when provided
        progress_total = config.get("execution", {}).get("progress_total", None)  # Get progress total from config when provided
        if progress_idx is not None and progress_total is not None:  # If both progress values are present
            verbose_output(f"{BackgroundColors.GREEN}Processing file [{progress_idx}/{progress_total}]: {BackgroundColors.CYAN}{f}{Style.RESET_ALL}", config=config)  # Output the verbose message with index
        else:  # If no progress metadata is available
            verbose_output(f"{BackgroundColors.GREEN}Processing file: {BackgroundColors.CYAN}{f}{Style.RESET_ALL}", config=config)  # Output the verbose message without index

        write_memory_phase_event("before_each_source_file_load", config=config, dataset_source=f, dataset_identity=os.path.basename(str(f)), event_outcome="starting")  # Publish source-file load start
        df = load_dataset(f, config=config)  # Load the dataset from the file
        if df is None:  # If loading failed
            write_memory_phase_event("after_each_source_file_load", config=config, dataset_source=f, dataset_identity=os.path.basename(str(f)), event_outcome="load_failed")  # Publish failed source-file load
            return None  # Return None
        
        df_clean = preprocess_dataframe(df, remove_zero_variance=True, config=config)  # Always remove zero-variance features before stacking evaluation.

        del df  # Release raw dataframe to free memory after preprocessing
        gc.collect()  # Force garbage collection to reclaim memory from deleted raw dataframe

        if df_clean is None or df_clean.empty:  # If preprocessing failed or dataframe is empty
            write_memory_phase_event("after_each_source_file_load", config=config, dataset_source=f, dataset_identity=os.path.basename(str(f)), event_outcome="empty_after_preprocessing")  # Publish empty source-file result
            return None  # Return None

        target_col = detect_label_column(df_clean.columns.tolist())  # Detect label column using naming conventions
        if target_col is None:  # If label column was not detected
            target_col = df_clean.columns[-1]  # Fall back to last column as target
        feat_cols = [c for c in df_clean.columns if c != target_col and pd.api.types.is_numeric_dtype(df_clean[c])]  # Get numeric feature columns excluding label column
        if not feat_cols:  # If no numeric features
            write_memory_phase_event("after_each_source_file_load", config=config, dataset_source=f, dataset_identity=os.path.basename(str(f)), row_count=len(df_clean), feature_count=0, event_outcome="no_numeric_features")  # Publish unusable source-file result
            return None  # Return None

        write_memory_phase_event("after_each_source_file_load", config=config, dataset_source=f, dataset_identity=os.path.basename(str(f)), row_count=len(df_clean), feature_count=len(feat_cols), attack_scope=target_col, event_outcome="loaded")  # Publish successful source-file load
        return (df_clean, target_col, feat_cols)  # Return the processed data
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def handle_target_column_consistency(target_col_name, this_target, f, df_clean, config=None):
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
            f"{BackgroundColors.GREEN}Verifying target column consistency for: {BackgroundColors.CYAN}{f}{Style.RESET_ALL} (target: {BackgroundColors.CYAN}{this_target}{Style.RESET_ALL})...{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        if target_col_name is None:  # If target column not set yet
            target_col_name = this_target  # Set it to this target
        elif this_target != target_col_name:  # If target column name differs
            print(f"{BackgroundColors.YELLOW}Warning: target column name mismatch: {f} uses {this_target} while others use {target_col_name}. Trying to proceed by renaming.{Style.RESET_ALL}")  # Print warning
            df_clean = df_clean.rename(columns={this_target: target_col_name})  # Rename the column

        return (target_col_name, df_clean)  # Return updated values
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def intersect_features(common_features, feat_cols, config=None):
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
            f"{BackgroundColors.GREEN}Intersecting features for current file...{Style.RESET_ALL}",
            config=config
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


def find_common_features_and_target(processed_files, config=None):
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
            f"{BackgroundColors.GREEN}Finding common features and target column among processed files...{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        dfs = []  # Initialize list to store valid dataframes
        common_features = None  # Initialize set for common features
        target_col_name = None  # Initialize target column name

        for f, df_clean, this_target, feat_cols in processed_files:  # Iterate over processed files
            target_col_name, df_clean = handle_target_column_consistency(target_col_name, this_target, f, df_clean, config=config)  # Handle target consistency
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


def create_reduced_dataframes(dfs, common_features, target_col_name, config=None):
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
            config=config
        )  # Output the verbose message

        reduced_dfs = []  # Initialize list for reduced dataframes
        for idx, (f, df_clean) in enumerate(dfs):  # Iterate over valid dataframes with index for memory release
            cols_to_keep = [c for c in common_features if c in df_clean.columns]  # Get common features present in this df
            cols_to_keep.append(target_col_name)  # Add the target column
            reduced = df_clean.loc[:, cols_to_keep].copy()  # Create reduced dataframe with only common features and target
            reduced_dfs.append(reduced)  # Add to list

            dfs[idx] = (f, None)  # Release original full dataframe reference to free memory

        del dfs  # Release the dfs list reference after building all reduced dataframes
        gc.collect()  # Force garbage collection to reclaim memory from released original dataframes

        return reduced_dfs  # Return the reduced dataframes
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def combine_and_clean_dataframes(reduced_dfs, config=None):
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
            f"{BackgroundColors.GREEN}Combining reduced dataframes and cleaning...{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        combined = pd.concat(reduced_dfs, ignore_index=True)  # Concatenate all reduced dataframes

        del reduced_dfs  # Release list of reduced dataframes to free memory after concatenation
        gc.collect()  # Force garbage collection to reclaim memory from deleted reduced dataframes

        combined.replace([np.inf, -np.inf], np.nan, inplace=True)  # Replace infinite values with NaN in-place to save memory
        combined.dropna(inplace=True)  # Drop rows with NaN values in-place to avoid creating a copy

        if combined.empty:  # If combined dataframe is empty
            print(f"{BackgroundColors.RED}Combined dataset is empty after alignment and NaN removal.{Style.RESET_ALL}")  # Print error
            return None  # Return None

        return combined  # Return the combined dataframe
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def combine_dataset_files(files_list, config=None):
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
            config=config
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
            print(f"{BackgroundColors.RED}No compatible files found to combine for dataset: {files_list}.{Style.RESET_ALL}")  # Print error
            return None  # Return None

        common_features, target_col_name, dfs = find_common_features_and_target(processed_files, config=config)  # Find common features and target
        if common_features is None:  # If finding common features failed
            print(f"{BackgroundColors.RED}No valid target column found.{Style.RESET_ALL}")  # Print error
            del processed_files  # Release processed files to free memory on failure path
            gc.collect()  # Force garbage collection on failure path
            return None  # Return None

        del processed_files  # Release processed files list to free memory before creating reduced dataframes
        gc.collect()  # Force garbage collection to reclaim memory from released processed files

        reduced_dfs = create_reduced_dataframes(dfs, common_features, target_col_name, config=config)  # Create reduced dataframes
        combined = combine_and_clean_dataframes(reduced_dfs, config=config)  # Combine and clean the dataframes

        return combined, target_col_name  # Return the combined dataframe and target column name
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def extract_attack_label_from_path(file_path):
    """
    Extract attack type label from file path for combined files evaluation.
    
    :param file_path: Path to the dataset CSV file
    :return: Attack type string extracted from filename or path
    """

    try:
        return dataset_metadata.extract_attack_label_from_path(
            file_path,
            BackgroundColors=BackgroundColors,
            Path=Path,
            Style=Style,
            verbose_output=verbose_output,
        )
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def concat_files_into_combined_files_df(processed_files_with_labels, common_features_list, attack_types_set, config):
    """
    Align each processed file to the common feature set, assign attack type labels, concatenate into a single DataFrame, and clean infinite/NaN values.

    :param processed_files_with_labels: List of tuples (file_path, df_clean, target_col, feat_cols, attack_label).
    :param common_features_list: Sorted list of feature column names shared across all files.
    :param attack_types_set: Set of unique attack type strings used to build the final sorted list.
    :param config: Configuration dictionary passed through for verbose output.
    :return: Tuple of (combined_df, attack_types_list) on success, or None when the result is empty after cleaning.
    """

    combined_parts = []  # Initialize list to accumulate dataframe parts
    
    total_samples = sum(len(df_clean) for _, df_clean, _, _, _ in processed_files_with_labels)  # Calculate total samples across all processed files for percentage reporting

    for idx, (f, df_clean, this_target, feat_cols, attack_label) in enumerate(processed_files_with_labels):  # Iterate over processed files with index
        df_subset = df_clean[common_features_list].copy(deep=False)  # Own the column container without duplicating numeric buffers; only metadata/target columns are assigned below.
        df_subset[LSTM_SOURCE_FILE_COLUMN] = str(f)  # Preserve source-file grouping for later verified LSTM windows.
        df_subset[LSTM_ROW_ORDER_COLUMN] = df_clean.index.to_numpy(copy=False) if pd.api.types.is_integer_dtype(df_clean.index.dtype) else df_clean.index.astype(str)  # Preserve pre-concat row chronology for LSTM only.
        df_subset["attack_type"] = df_clean[this_target].values  # Preserve original label column values to maintain benign and attack class integrity
        combined_parts.append(df_subset)  # Append to combined parts list

        processed_files_with_labels[idx] = (f, None, this_target, feat_cols, attack_label)  # Release original full dataframe reference to free memory

        samples_count = len(df_subset)  # Get sample count contributed by the current attack type
        samples_percentage = (samples_count / total_samples) * 100 if total_samples else 0.0  # Calculate percentage contribution to the final combined dataset
        
        verbose_output(
            f"{BackgroundColors.GREEN}Added {BackgroundColors.CYAN}{samples_count}{BackgroundColors.GREEN} samples from {BackgroundColors.CYAN}{attack_label}{BackgroundColors.GREEN} ({BackgroundColors.CYAN}{samples_percentage:.2f}%{BackgroundColors.GREEN} of total){Style.RESET_ALL}",
            config=config
        )  # Output samples added message including percentage contribution

    if processed_files_with_labels:
        del df_clean, df_subset  # Release the final loop aliases before concatenation.
    gc.collect()  # Force garbage collection to reclaim memory from released original dataframes

    write_memory_phase_event("before_combined_dataframe_creation", config=config, source_file_count=len(processed_files_with_labels), feature_count=len(common_features_list), attack_scope=sorted(list(attack_types_set)), train_sample_count=total_samples, event_outcome="starting")  # Publish combined dataframe creation start
    combined_df = pd.concat(combined_parts, ignore_index=True)  # Concatenate all parts into single dataframe

    del combined_parts  # Release list of dataframe parts to free memory after concatenation
    gc.collect()  # Force garbage collection to reclaim memory from deleted parts list

    combined_df.replace([np.inf, -np.inf], np.nan, inplace=True)  # Replace infinite values with NaN in-place to save memory
    combined_df.dropna(inplace=True)  # Drop rows with NaN values in-place to avoid creating a copy

    if combined_df.empty:  # If combined dataframe is empty after cleaning
        print(f"{BackgroundColors.RED}Combined files evaluation dataset is empty after cleaning.{Style.RESET_ALL}")  # Print error
        write_memory_phase_event("after_combined_dataframe_creation", config=config, source_file_count=len(processed_files_with_labels), feature_count=len(common_features_list), attack_scope=sorted(list(attack_types_set)), event_outcome="empty_after_cleaning")  # Publish failed combined dataframe creation
        return None  # Signal failure to caller

    attack_types_list = sorted(list(attack_types_set))  # Convert attack types set to sorted list
    write_memory_phase_event("after_combined_dataframe_creation", config=config, source_file_count=len(processed_files_with_labels), row_count=len(combined_df), feature_count=len(common_features_list), attack_scope=attack_types_list, event_outcome="created")  # Publish successful combined dataframe creation
    print(
        f"{BackgroundColors.GREEN}Combined files evaluation dataset feature list: {BackgroundColors.CYAN}{json.dumps(common_features_list, ensure_ascii=False)}{Style.RESET_ALL}"
    )  # Print all dataset features excluding target and reserved LSTM metadata
    return combined_df, attack_types_list  # Return combined dataframe and attack types list


def compute_common_features_across_files(processed_files_with_labels, config):
    """
    Compute the intersection of feature columns across all processed files and determine the common target column name.

    :param processed_files_with_labels: List of tuples (file_path, df_clean, target_col, feat_cols, attack_label).
    :param config: Configuration dictionary passed through for verbose output.
    :return: Tuple of (common_features_list, target_col_name) on success, or None when no common features exist.
    """

    common_features = None  # Initialize common features set
    target_col_name = None  # Initialize target column name

    for f, df_clean, this_target, feat_cols, attack_label in processed_files_with_labels:  # Iterate over processed files
        if target_col_name is None:  # If target not yet set
            target_col_name = this_target  # Set target column name

        if common_features is None:  # If common features not yet initialized
            common_features = set(feat_cols)  # Initialize with first file's features
        else:  # If common features already initialized
            common_features = common_features.intersection(set(feat_cols))  # Intersect with current file's features

    if not common_features:  # If no common features found
        print(f"{BackgroundColors.RED}No common features found across files for combined files evaluation.{Style.RESET_ALL}")  # Print error
        return None  # Signal failure to caller

    common_features_list = sorted(list(common_features))  # Convert to sorted list
    verbose_output(
        f"{BackgroundColors.GREEN}Common features list for combined files evaluation - {len(common_features_list)} features: {BackgroundColors.CYAN}{json.dumps(common_features_list, ensure_ascii=False)}{Style.RESET_ALL}",
        config=config
    )  # Output the complete sorted list of common dataset features
    return common_features_list, target_col_name  # Return common features and target column name


def process_files_and_extract_labels(files_list, config):
    """
    Process each dataset file, extract its attack type label, and accumulate results into a list suitable for combined files evaluation.

    :param files_list: List of dataset CSV file paths to process.
    :param config: Configuration dictionary passed through to processing helpers.
    :return: Tuple of (processed_files_with_labels, attack_types_set) on success, or None when no files could be processed.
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
            processed_files_with_labels.append((f, df_clean, target_col, feat_cols, attack_label))  # Add to processed list with label
        else:  # If processing failed
            verbose_output(
                f"{BackgroundColors.YELLOW}Skipping file due to processing failure: {BackgroundColors.CYAN}{f}{Style.RESET_ALL}",
                config=cfg
            )  # Output warning message including progress when available

    if not processed_files_with_labels:  # If no files were processed successfully
        print(f"{BackgroundColors.RED}No compatible files found to combine for combined files evaluation dataset.{Style.RESET_ALL}")  # Print error message
        return None  # Signal failure to caller

    print(
        f"{BackgroundColors.GREEN}Found {BackgroundColors.CYAN}{len(attack_types_set)}{BackgroundColors.GREEN} unique attack types for combined files evaluation: {BackgroundColors.CYAN}{sorted(attack_types_set)}{Style.RESET_ALL}"
    )  # Print attack types summary
    return processed_files_with_labels, attack_types_set  # Return processed data and attack types set


def combine_files_for_combined_evaluation(files_list, config=None):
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
            f"{BackgroundColors.GREEN}Combining files for combined files evaluation: {BackgroundColors.CYAN}{len(files_list)} files{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message
        
        if not files_list:  # If files list is empty
            print(f"{BackgroundColors.RED}No files provided for combined files evaluation combination.{Style.RESET_ALL}")  # Print error message
            return (None, None, None)  # Return None tuple
        
        process_result = process_files_and_extract_labels(files_list, config)  # Process files with mandatory zero-variance removal before combination.
        if process_result is None:  # If processing failed
            return (None, None, None)  # Return failure tuple
        processed_files_with_labels, attack_types_set = process_result  # Unpack processed data and attack types set
        
        feature_result = compute_common_features_across_files(processed_files_with_labels, config)  # Compute common features across all files
        if feature_result is None:  # If no common features found
            del processed_files_with_labels  # Release processed files to free memory on failure path
            gc.collect()  # Force garbage collection on failure path
            return (None, None, None)  # Return failure tuple
        common_features_list, target_col_name = feature_result  # Unpack common features and target column name
        
        concat_result = concat_files_into_combined_files_df(processed_files_with_labels, common_features_list, attack_types_set, config)  # Concatenate files into combined files evaluation dataframe

        del processed_files_with_labels  # Release individual dataframes to free memory after concatenation
        gc.collect()  # Force garbage collection to reclaim memory from released individual dataframes

        if concat_result is None:  # If concatenation failed
            return (None, None, None)  # Return failure tuple
        
        if not isinstance(concat_result, (list, tuple)) or len(concat_result) != 2:  # Verify concat_result is iterable and has exactly two items
            print(f"{BackgroundColors.RED}Unexpected return from concat_files_into_combined_files_df: {type(concat_result)}{Style.RESET_ALL}")  # Log unexpected return type for diagnosis
            err_val = ValueError("concat_files_into_combined_files_df returned unexpected format")  # Create ValueError to describe unexpected format
            send_exception_via_telegram(type(err_val), err_val, err_val.__traceback__)  # Notify via Telegram about unexpected format
            return (None, None, None)  # Return failure tuple due to unexpected format
        
        result = tuple(concat_result)  # Convert verified concat_result into tuple for safe unpacking
        combined_df, attack_types_list = result  # Unpack combined dataframe and attack types list after casting
        return (combined_df, attack_types_list, 'attack_type')  # Return combined dataframe, attack types list, and target column name
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def find_data_augmentation_file(original_file_path, config=None):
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
            f"{BackgroundColors.GREEN}Looking for data augmentation file for: {BackgroundColors.CYAN}{original_file_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        data_augmentation_suffix = config.get("stacking", {}).get("data_augmentation_suffix", "_data_augmented")  # Read the augmentation-specific suffix without using generic result artifact naming
        original_path = Path(original_file_path)  # Create Path object from the original file path
        data_aug_dir = config.get("paths", {}).get("data_augmentation_dir", "Data_Augmentation")  # Use configured data augmentation base directory name
        data_aug_sample_dir = config.get("paths", {}).get("data_augmentation_sample_dir", "Samples")  # Use configured augmented samples subdirectory name
        augmented_dir = original_path.parent / data_aug_dir / data_aug_sample_dir  # Build data augmentation samples subdirectory path using config
        augmentation_format = config.get("stacking", {}).get("augmentation_file_format", "csv")  # Read configured augmentation file format
        augmentation_extension = resolve_format_extension(augmentation_format)  # Resolve format string to file extension
        augmented_filename = f"{original_path.stem}{data_augmentation_suffix}{augmentation_extension}"  # Build augmented filename with configured extension
        augmented_file = augmented_dir / augmented_filename  # Construct the full augmented file path

        if augmented_file.is_file():  # Verify the configured augmented artifact is a regular file
            verbose_output(
                f"{BackgroundColors.GREEN}Found augmented file: {BackgroundColors.CYAN}{augmented_file}{Style.RESET_ALL}",
                config=config
            )  # Output success message with the found path
            return str(augmented_file)  # Return the augmented file path as a string

        verbose_output(
            f"{BackgroundColors.YELLOW}No augmented file found for: {BackgroundColors.CYAN}{original_file_path}{BackgroundColors.YELLOW}. Expected: {BackgroundColors.CYAN}{augmented_file}{Style.RESET_ALL}",
            config=config
        )  # Output warning with expected path for debugging
        return None  # Return None when no augmented file is found
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_augmented_files_for_combined_evaluation(original_files_list, config=None):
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
            f"{BackgroundColors.GREEN}Loading augmented files for combined files evaluation mode: {BackgroundColors.CYAN}{len(original_files_list)} files{Style.RESET_ALL}",
            config=config,
        )

        augmented_files = []  # Prepare list to preserve alignment with originals (None = missing)
        found_count = 0  # Counter for how many augmented files were found
        total_originals = len(original_files_list)  # Compute total count for progress

        for idx, original_file in enumerate(original_files_list, start=1):  # Iterate originals with index for progress
            augmented_file = find_data_augmentation_file(original_file, config=config)  # Locate augmented file path or None
            if augmented_file is not None:  # If an augmented file exists for this original
                augmented_files.append(augmented_file)  # Append the found augmented file path
                found_count += 1  # Increment found counter
            else:  # If no augmented file exists for this original
                verbose_output(  # Emit a per-file informative warning to verbose output including progress
                    f"{BackgroundColors.YELLOW}No augmented file found for: {BackgroundColors.CYAN}[{idx}/{total_originals}] {original_file}{Style.RESET_ALL}",
                    config=config,
                )  # Output missing-augmented-file warning with progress indicator
                augmented_files.append(None)  # Preserve index alignment with None placeholder

        if found_count == 0:  # If none were found across all originals
            print(  # Print a consolidated warning about missing augmented files
                f"{BackgroundColors.YELLOW}No augmented files found for any original files in combined files evaluation mode.{Style.RESET_ALL}"
            )
        else:  # If at least one augmented file was found
            print(  # Print a consolidated summary of found augmented files
                f"{BackgroundColors.GREEN}Found {BackgroundColors.CYAN}{found_count}/{len(original_files_list)}{BackgroundColors.GREEN} augmented files for combined files evaluation mode.{Style.RESET_ALL}"
            )

        return augmented_files  # Return the list preserving None placeholders for missing entries
    except Exception as e:  # On any exception, ensure logging and notification then re-raise
        print(str(e))  # Print the exception string to terminal logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send the exception via Telegram with traceback
        raise  # Re-raise the original exception to preserve semantics


def merge_original_and_augmented(original_df, augmented_df, config=None):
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
            f"{BackgroundColors.GREEN}Merging original ({len(original_df)} rows) and augmented ({len(augmented_df)} rows) data{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        merged_df = pd.concat([original_df, augmented_df], ignore_index=True)  # Concatenate dataframes
        
        verbose_output(
            f"{BackgroundColors.GREEN}Merged dataset has {BackgroundColors.CYAN}{len(merged_df)}{BackgroundColors.GREEN} rows{Style.RESET_ALL}",
            config=config
        )  # Output the result

        return merged_df  # Return merged dataframe
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_class_metrics(y_true, y_pred):
    """
    Extract per-class and global classification metrics without recomputing predictions.

    :param y_true: True labels (array-like)
    :param y_pred: Predicted labels (array-like)
    :return: dict with structure specified by requirements
    """
    
    try:
        return evaluation_metrics.extract_class_metrics(
            y_true,
            y_pred,
            accuracy_score=accuracy_score,
            classification_report=classification_report,
            f1_score=f1_score,
            precision_score=precision_score,
            recall_score=recall_score,
        )
    except Exception as e:  # On exception, log and notify then re-raise
        print(str(e))  # Print exception to terminal
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception details via Telegram
        raise  # Re-raise the exception to preserve original control flow
        return {"per_class": {}, "global": {}}


def ensure_figure_min_4k_and_save(fig=None, path=None, dpi=None, **kwargs):
    """
    Ensure a Matplotlib figure meets 4k minimum pixel dimensions and save it.

    :param fig: Matplotlib Figure instance or None to use current figure.
    :param path: Path where the image will be saved.
    :param dpi: DPI to use for saving; preserved if provided.
    :return: None
    """

    return figure_export.ensure_figure_min_4k_and_save(
        plt, fig, path, dpi, **kwargs
    )


def plot_per_class_metric(metric_dict: dict, metric_name: str, output_path: str, dpi: int, fmt: str) -> None:
    """Delegate to :func:`reporting_pipeline.plot_per_class_metric` with the active runtime."""
    return reporting_pipeline.plot_per_class_metric(
        metric_dict, metric_name, output_path, dpi, fmt, _runtime=sys.modules[__name__],
    )


def plot_global_metrics(global_metrics: dict, output_path: str, dpi: int, fmt: str) -> None:
    """Delegate to :func:`reporting_pipeline.plot_global_metrics` with the active runtime."""
    return reporting_pipeline.plot_global_metrics(
        global_metrics, output_path, dpi, fmt, _runtime=sys.modules[__name__],
    )


def generate_and_save_metric_plots(y_true, y_pred, stacking_config: dict, resolved_results_dir: str) -> None:
    """Delegate to :func:`reporting_pipeline.generate_and_save_metric_plots` with the active runtime."""
    return reporting_pipeline.generate_and_save_metric_plots(
        y_true, y_pred, stacking_config, resolved_results_dir, _runtime=sys.modules[__name__],
    )


def calculate_metric_improvement(original_value, augmented_value):
    """
    Calculate percentage improvement of a metric.

    :param original_value: Original metric value
    :param augmented_value: Augmented metric value
    :return: Percentage improvement (positive = better, negative = worse)
    """

    try:
        if original_value == 0:  # Avoid division by zero
            return 0.0 if augmented_value == 0 else float('inf')  # Return 0 if both are 0, inf if only original is 0
        
        improvement = ((augmented_value - original_value) / original_value) * 100  # Calculate percentage improvement
        return improvement  # Return improvement
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def generate_experiment_id(file_path, experiment_mode, augmentation_ratio=None):
    """
    Generates a unique experiment identifier for traceability in CSV results.

    :param file_path: Path to the dataset file being processed
    :param experiment_mode: Experiment mode string (e.g., 'original_only' or 'original_training_augmented_testing')
    :param augmentation_ratio: Augmentation ratio float (e.g., 0.25) or None for original-only mode
    :return: String experiment identifier combining timestamp, filename, mode and ratio
    """

    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")  # Create a timestamp string for uniqueness
        path_is_directory = resolve_path_represents_directory(str(file_path))  # Resolve whether experiment identity comes from a directory.
        file_stem = build_filename_safe_dataset_identity(resolve_canonical_dataset_identity(str(file_path), True)) if path_is_directory else Path(file_path).stem  # Resolve experiment filename identity by path scope.
        ratio_tag = f"_ratio{int(augmentation_ratio * 100)}" if augmentation_ratio is not None else ""  # Build ratio tag string or empty
        experiment_id = f"{timestamp}_{file_stem}_{experiment_mode}{ratio_tag}"  # Concatenate all parts into unique identifier

        return experiment_id  # Return the generated experiment identifier
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def validate_augmented_dataframe(original_df, augmented_df, file_path):
    """
    Validates that the augmented DataFrame is compatible with the original for merging.

    :param original_df: Original cleaned DataFrame to compare against
    :param augmented_df: Augmented DataFrame to validate
    :param file_path: File path string for error message context
    :return: True if augmented data is valid and compatible, False otherwise
    """

    try:
        if augmented_df is None or augmented_df.empty:  # Verify if augmented DataFrame is None or contains no rows
            print(
                f"{BackgroundColors.YELLOW}Warning: Augmented DataFrame is empty for {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW}. Skipping.{Style.RESET_ALL}"
            )  # Print warning about empty augmented data
            return False  # Return False for empty augmented data

        original_cols = set(original_df.columns)  # Get the set of column names from the original DataFrame
        augmented_cols = set(augmented_df.columns)  # Get the set of column names from the augmented DataFrame
        missing_cols = original_cols - augmented_cols  # Compute columns present in original but missing in augmented

        if missing_cols:  # If there are columns missing from the augmented DataFrame
            print(
                f"{BackgroundColors.YELLOW}Warning: Augmented data for {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW} is missing columns: {BackgroundColors.CYAN}{missing_cols}{BackgroundColors.YELLOW}. Skipping.{Style.RESET_ALL}"
            )  # Print warning listing the missing column names
            return False  # Return False due to column mismatch

        original_dtypes = original_df.select_dtypes(include=np.number).columns.tolist()  # Get list of numeric columns in original
        augmented_dtypes = augmented_df.select_dtypes(include=np.number).columns.tolist()  # Get list of numeric columns in augmented
        numeric_overlap = set(original_dtypes) & set(augmented_dtypes)  # Compute intersection of numeric columns

        if len(numeric_overlap) < 2:  # Verify if there are at least 2 overlapping numeric columns (features + target)
            print(
                f"{BackgroundColors.YELLOW}Warning: Augmented data for {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW} has insufficient numeric column overlap ({len(numeric_overlap)}). Skipping.{Style.RESET_ALL}"
            )  # Print warning about insufficient numeric overlap
            return False  # Return False due to insufficient numeric columns

        verbose_output(
            f"{BackgroundColors.GREEN}Augmented data validation passed for {BackgroundColors.CYAN}{file_path}{BackgroundColors.GREEN}: {len(augmented_df)} rows, {len(augmented_cols)} columns{Style.RESET_ALL}"
        )  # Output verbose message confirming validation success

        return True  # Return True indicating augmented data is valid and compatible
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def sample_augmented_by_ratio(augmented_df, original_df, ratio, config=None):
    """
    Samples rows from the augmented DataFrame proportional to the original dataset size.

    :param augmented_df: Full augmented DataFrame to sample from
    :param original_df: Original DataFrame used to determine sample count
    :param ratio: Float ratio (e.g., 0.25 means 25% of original size)
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Sampled DataFrame with at most ratio * len(original_df) rows, or None on failure
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        n_original = int(original_df) if isinstance(original_df, (int, np.integer)) else len(original_df)  # Resolve original row count from dataframe or precomputed count.
        n_requested = max(1, int(round(ratio * n_original)))  # Calculate requested sample size capped at minimum 1 row
        n_available = len(augmented_df)  # Get the total number of rows available in augmented data

        if n_available == 0:  # Verify if augmented DataFrame has zero rows
            print(
                f"{BackgroundColors.YELLOW}Warning: Augmented DataFrame is empty. Cannot sample at ratio {ratio}.{Style.RESET_ALL}"
            )  # Print warning about empty augmented source
            return None  # Return None for empty augmented data

        n_sample = min(n_requested, n_available)  # Cap the sample size at the available number of augmented rows

        if n_sample < n_requested:  # Log a warning if capping occurred (fewer augmented rows than requested)
            verbose_output(
                f"{BackgroundColors.YELLOW}Augmented data has only {n_available} rows; requested {n_requested} (ratio={ratio}). Using all {n_available}.{Style.RESET_ALL}"
            )  # Warn that fewer rows than requested are available

        sampled_df = augmented_df.sample(n=n_sample, random_state=config.get("evaluation", {}).get("random_state", 42), replace=False)  # Randomly sample n_sample rows with the active run seed.

        verbose_output(
            f"{BackgroundColors.GREEN}Sampled {BackgroundColors.CYAN}{n_sample}{BackgroundColors.GREEN} augmented rows at ratio {BackgroundColors.CYAN}{ratio}{BackgroundColors.GREEN} (original has {n_original} rows){Style.RESET_ALL}"
        )  # Output verbose message confirming sampling details

        return sampled_df  # Return the sampled augmented DataFrame
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def encode_known_synthetic_labels(labels: Any, class_labels: Any) -> np.ndarray:
    """Encode synthetic labels in original-training class order and mark classes absent from training.

    :param labels: Raw synthetic label values aligned with candidate rows.
    :param class_labels: Original-training LabelEncoder classes in encoded order.
    :return: Encoded synthetic labels, with -1 for labels absent from the original training classes.
    """

    return augmentation_selection.encode_known_synthetic_labels(labels, class_labels, np=np, pd=pd)


def allocate_synthetic_class_quotas(original_counts: Dict[int, int], available_counts: Dict[int, int], ratio: float) -> Tuple[Dict[int, int], Fraction]:
    """Allocate class-proportional synthetic quotas with exact largest-remainder rounding.

    :param original_counts: Original training rows per encoded class.
    :param available_counts: Usable synthetic rows per encoded class.
    :param ratio: Requested synthetic-to-original-training ratio.
    :return: Per-class synthetic quotas and the common ratio actually applied to every class.
    """

    return augmentation_selection.allocate_synthetic_class_quotas(
        original_counts,
        available_counts,
        ratio,
        Fraction=Fraction,
        math=math,
    )


def report_synthetic_class_allocation(original_counts: Dict[int, int], available_counts: Dict[int, int], quotas: Dict[int, int], ratio: float, effective_ratio: Fraction, class_labels: Optional[Any] = None) -> None:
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
    requested_total = int(round(Fraction(float(ratio)) * original_total))  # Count the synthetic rows requested by the configured ratio.
    names = list(np.asarray(class_labels).tolist()) if class_labels is not None else None  # Resolve readable class names when available.
    deviation = 0.0  # Track the largest absolute class-share change.

    print(f"{BackgroundColors.YELLOW}[AUGMENTATION] Requested ratio {float(ratio):.4f} cannot be met for every class; applying common ratio {float(effective_ratio):.6f} to preserve class proportions | Requested synthetic rows={requested_total} | Selected synthetic rows={selected_total}{Style.RESET_ALL}")  # Report the unmet request explicitly.

    for class_index in sorted(original_counts):  # Report every original training class in encoded order.
        original_count = int(original_counts[class_index])  # Resolve original training rows for this class.
        selected_count = int(quotas.get(class_index, 0))  # Resolve selected synthetic rows for this class.
        original_share = original_count / original_total if original_total else 0.0  # Original training class proportion.
        combined_share = (original_count + selected_count) / combined_total if combined_total else 0.0  # Final augmented training class proportion.
        deviation = max(deviation, abs(combined_share - original_share))  # Update the largest class-share deviation.
        label = names[class_index] if names is not None and 0 <= class_index < len(names) else class_index  # Resolve the displayed class identity.
        print(f"{BackgroundColors.YELLOW}[AUGMENTATION] Class {label}: original={original_count} ({original_share:.6f}) | ideal={float(ratio) * original_count:.2f} | available={int(available_counts.get(class_index, 0))} | selected={selected_count} | combined={original_count + selected_count} ({combined_share:.6f}){Style.RESET_ALL}")  # Report one class allocation row.

    print(f"{BackgroundColors.YELLOW}[AUGMENTATION] Maximum absolute class-share deviation after augmentation: {deviation:.6f}{Style.RESET_ALL}")  # Report the resulting distribution deviation.


def select_synthetic_training_samples(augmented_df: pd.DataFrame, original_train_labels: np.ndarray, label_encoder: LabelEncoder, ratio: float, config: Optional[dict] = None) -> pd.DataFrame:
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
    synthetic_labels = encode_known_synthetic_labels(augmented_df[target_column].to_numpy(copy=False), label_encoder.classes_)  # Encode candidates with the original-training class identities.
    selected_positions = select_synthetic_training_indices(synthetic_labels, original_train_labels, ratio, config=config, class_labels=label_encoder.classes_)  # Reuse the exact class-proportional selection shared by every execution path.

    return augmented_df.iloc[selected_positions].reset_index(drop=True)  # Return selected synthetic rows in deterministic class and source order.


def select_synthetic_training_indices(synthetic_labels: Any, original_train_labels: Any, ratio: float, config: Optional[dict] = None, class_labels: Optional[Any] = None) -> np.ndarray:
    """Select deterministic synthetic row positions that preserve the original training class proportions.

    :param synthetic_labels: Encoded synthetic labels aligned with candidate rows, with -1 for unusable classes.
    :param original_train_labels: Encoded labels from the fixed original training partition.
    :param ratio: Requested synthetic-to-original-training ratio per class.
    :param config: Runtime configuration dictionary.
    :param class_labels: Optional original labels in encoded order for allocation reports.
    :return: Ordered synthetic row positions selected without replacement.
    """

    if config is None:  # Use the established global configuration fallback.
        config = CONFIG  # Preserve configured deterministic seeds.
    if ratio not in (0.25, 0.50, 0.75, 1.00):  # Restrict experiments to configured scientific ratios.
        raise ValueError(f"Unsupported training augmentation ratio: {ratio}")  # Preserve unambiguous ratio identities.

    original_labels = np.asarray(original_train_labels, dtype=np.int64).reshape(-1)  # Normalize fixed training labels without copying feature data.
    candidate_labels = np.asarray(synthetic_labels, dtype=np.int64).reshape(-1)  # Normalize synthetic labels without copying feature data.
    seed = int(config.get("evaluation", {}).get("random_state", 42))  # Resolve active reproducible experiment seed.
    classes = [int(class_index) for class_index in np.unique(original_labels)]  # Use every original training class as the reference distribution.
    original_counts = {class_index: int(np.count_nonzero(original_labels == class_index)) for class_index in classes}  # Count fixed original training rows per class.
    candidate_positions = {class_index: np.flatnonzero(candidate_labels == class_index) for class_index in classes}  # Locate synthetic candidates for each exact class.
    available_counts = {class_index: int(len(positions)) for class_index, positions in candidate_positions.items()}  # Count usable synthetic rows per class.
    quotas, effective_ratio = allocate_synthetic_class_quotas(original_counts, available_counts, ratio)  # Allocate proportional quotas within the available synthetic supply.

    if effective_ratio < Fraction(float(ratio)):  # Report every allocation that cannot meet the requested ratio.
        report_synthetic_class_allocation(original_counts, available_counts, quotas, ratio, effective_ratio, class_labels)  # Disclose requested, available, selected, and combined distributions.
    if effective_ratio == 0:  # Refuse a run that would contain no synthetic training rows.
        raise ValueError(f"No synthetic rows can be selected at ratio {ratio} without distorting the original class distribution: available={available_counts}")  # Surface the exact missing class supply.

    selected_positions = []  # Retain only bounded per-class index vectors.
    for class_index in classes:  # Select every original training class independently.
        generator = np.random.default_rng(seed + class_index + int(round(float(ratio) * 1000)))  # Derive deterministic independent class generator.
        selected_positions.append(np.sort(generator.choice(candidate_positions[class_index], size=quotas[class_index], replace=False)))  # Select and order class rows without replacement.

    return np.concatenate(selected_positions).astype(np.int64, copy=False)  # Return deterministic class-grouped source positions.


def sample_combined_files_by_ratio(files_list, original_sample_count, ratio, config=None, return_provenance=False, full_population=False):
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
        source_config = dict(config)  # Isolate per-file progress metadata
        source_config["execution"] = dict(source_config.get("execution", {}), progress_index=index, progress_total=total_files)  # Preserve established source progress reporting
        processed = process_single_file(file_path, config=source_config)  # Apply the unchanged complete-file preprocessing semantics
        if processed is None:  # Skip sources rejected by the established combined-file loader
            continue  # Continue with the next compatible source
        source_df, target_column, feature_columns = processed  # Resolve only the current source frame and compact metadata
        common_features = set(feature_columns) if common_features is None else common_features.intersection(feature_columns)  # Match established common-feature intersection semantics
        source_metadata.append((file_path, len(source_df), target_column))  # Retain no source rows after this pass
        del source_df  # Release the current complete source before loading another
        gc.collect()  # Return current-source objects before the next file load
    if not source_metadata or not common_features:  # Reject an empty or schema-incompatible augmented source set
        return None  # Preserve the existing failed-load signal
    total_rows = sum(row_count for _, row_count, _ in source_metadata)  # Compute the exact preprocessed global population
    requested_rows = max(1, int(round(float(ratio) * int(original_sample_count))))  # Preserve established ratio cardinality
    sample_rows = total_rows if full_population else min(requested_rows, total_rows)  # Retain every row for class-proportional selection or cap sampling at the available population.
    random_state = np.random.RandomState(config.get("evaluation", {}).get("random_state", 42))  # Use the active run seed for deterministic uniform sampling.
    remaining_rows = total_rows  # Track the unvisited global population for exact hypergeometric allocation
    remaining_sample = sample_rows  # Track rows still required from later sources
    sampled_parts = []  # Retain only requested rows rather than every complete source
    provenance_parts = []  # Retain source identity and pre-concatenation row order for sequence inference.
    common_feature_list = sorted(common_features)  # Preserve established combined-file feature ordering
    for index, (file_path, row_count, target_column) in enumerate(source_metadata, start=1):  # Reload and sample one compatible source at a time
        source_sample_count = remaining_sample if index == len(source_metadata) else int(random_state.hypergeometric(row_count, remaining_rows - row_count, remaining_sample))  # Allocate an exact uniform global sample without global row storage
        remaining_rows -= row_count  # Remove the current source population from later allocation
        remaining_sample -= source_sample_count  # Remove the current source contribution from later allocation
        if source_sample_count == 0:  # Avoid reloading a source that contributes no selected rows
            continue  # Proceed directly to the next allocated source
        source_config = dict(config)  # Isolate second-pass progress metadata
        source_config["execution"] = dict(source_config.get("execution", {}), progress_index=index, progress_total=total_files)  # Preserve established source progress reporting
        processed = process_single_file(file_path, config=source_config)  # Rebuild only the current source under bounded ownership
        if processed is None:  # Refuse silent sample corruption when a first-pass source disappears
            raise RuntimeError(f"Augmented source became unavailable during sampling: {file_path}")  # Surface the unstable source explicitly
        source_df, current_target_column, _ = processed  # Resolve the current source and its authoritative target
        if len(source_df) != row_count or current_target_column != target_column:  # Require stable row count and target identity across both passes
            raise RuntimeError(f"Augmented source changed during sampling: {file_path}")  # Prevent a non-reproducible mixed snapshot
        sampled_source = source_df.sample(n=source_sample_count, random_state=random_state, replace=False) if source_sample_count < row_count else source_df  # Select only this source's allocated uniform rows
        sampled_part = sampled_source[common_feature_list].copy()  # Retain only the established common numeric schema
        sampled_part["attack_type"] = sampled_source[current_target_column].to_numpy(copy=False)  # Preserve original label values in the established final target position
        sampled_parts.append(sampled_part)  # Retain only bounded sampled rows for final assembly
        if return_provenance:  # Keep source-local row chronology outside predictive features.
            provenance_parts.append((np.full(len(sampled_part), index - 1, dtype=np.int64), sampled_source.index.to_numpy(dtype=np.int64, copy=True)))  # Preserve sampled order and original cleaned-row indices.
        del source_df, sampled_source, sampled_part  # Release current complete-source references before the next load
        gc.collect()  # Reclaim current-source memory while sampled parts remain
    if not sampled_parts:  # Reject an unusable ratio sample
        return None  # Preserve the existing empty-source signal
    sampled_df = pd.concat(sampled_parts, ignore_index=True)  # Combine only the requested rows instead of the complete augmented population
    del sampled_parts  # Release sampled part containers after final assembly
    gc.collect()  # Reclaim intermediate sampled blocks before model artifact loading
    verbose_output(f"{BackgroundColors.GREEN}Sampled {BackgroundColors.CYAN}{len(sampled_df)}{BackgroundColors.GREEN} augmented rows at ratio {BackgroundColors.CYAN}{ratio}{BackgroundColors.GREEN} from {BackgroundColors.CYAN}{len(source_metadata)}{BackgroundColors.GREEN} sequential sources{Style.RESET_ALL}", config=config)  # Report bounded global sampling completion
    if return_provenance:  # Return aligned provenance without changing the legacy sampler response.
        return sampled_df, np.concatenate([part[0] for part in provenance_parts]), np.concatenate([part[1] for part in provenance_parts])  # Keep file identity and sampled row order aligned.
    return sampled_df  # Return the deterministic combined ratio sample


def build_tsne_output_directory(original_file_path, augmented_file_path):
    """
    Build output directory path for t-SNE plots preserving nested dataset structure.

    :param original_file_path: Path to original dataset file
    :param augmented_file_path: Path to augmented dataset file
    :return: Path object for t-SNE output directory
    """

    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Building t-SNE output directory for: {BackgroundColors.CYAN}{original_file_path}{Style.RESET_ALL}"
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


def combine_and_label_augmentation_data(original_df, augmented_df=None, label_col=None):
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


def prepare_numeric_features_for_tsne(df, exclude_col='tsne_label'):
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
            print(
                f"{BackgroundColors.YELLOW}Warning: Feature scaling failed: {e}. Using unscaled data.{Style.RESET_ALL}"
            )  # Print warning message
            X_scaled = X  # Use unscaled data as fallback

        return (X_scaled, labels, True)  # Return scaled features, labels, and success flag
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def compute_and_save_tsne_plot(X_scaled, labels, output_path, title, perplexity=30, random_state=42):
    """Delegate to :func:`reporting_pipeline.compute_and_save_tsne_plot` with the active runtime."""
    return reporting_pipeline.compute_and_save_tsne_plot(
        X_scaled, labels, output_path, title, perplexity, random_state, _runtime=sys.modules[__name__],
    )


def generate_augmentation_tsne_visualization(original_file, original_df, augmented_df=None, augmentation_ratio=None, experiment_mode="original_only", config=None):
    """Delegate to :func:`reporting_pipeline.generate_augmentation_tsne_visualization` with the active runtime."""
    return reporting_pipeline.generate_augmentation_tsne_visualization(
        original_file, original_df, augmented_df, augmentation_ratio, experiment_mode, config,
        _runtime=sys.modules[__name__],
    )


def zebra(row):
    """
    Apply zebra-striping style to a DataFrame row for visual clarity in exported images.
    
    :param row: pandas Series representing a DataFrame row
    :return: List of CSS styles for each column in the row, alternating background colors
    """
    
    return dataframe_reporting.column_stripes(row)


def apply_zebra_style(df):
    """
    Apply zebra-striping style to a pandas DataFrame using Styler.

    :param df: pandas DataFrame to style
    :return: pandas.io.formats.style.Styler styled object ready for export
    """

    try:

        return dataframe_reporting.style_frame(df, zebra)
    except Exception as e:  # If styling fails
        raise  # Propagate exception without swallowing


def export_dataframe_image(styled_df, output_path):
    """
    Export a pandas Styler object to a PNG file using the shared table-image renderer.

    :param styled_df: pandas Styler object to export
    :param output_path: Path to PNG file to write
    :return: None
    """

    try:
        out_path = dataframe_reporting.prepare_output_path(output_path, check_writable=True, filesystem=os)
        render_table_image(styled_df, out_path)
        return
    except Exception:
        raise  # Propagate any exception (do not swallow)


def generate_table_image_from_dataframe(df, csv_path):
    """
    Generate a zebra-striped PNG table image for a DataFrame, saved beside the CSV.

    :param df: pandas DataFrame in memory to render
    :param csv_path: Path to the CSV file (image will be same base name with .png)
    :return: Path to generated PNG image
    """
    try:
        return dataframe_reporting.render_frame(df, csv_path, apply_zebra_style, export_dataframe_image, beside_csv=True)
    except Exception:
        raise  # Propagate exceptions to caller


def generate_csv_and_image(df, csv_path, is_visualizable=True, config=None, **to_csv_kwargs):
    """
    Save DataFrame to CSV and optionally generate a zebra-striped PNG image beside it.

    :param df: pandas DataFrame to save
    :param csv_path: Destination CSV file path
    :param is_visualizable: Whether to generate the PNG image (default True)
    :param to_csv_kwargs: Additional keyword args forwarded to pandas.DataFrame.to_csv
    :return: Path to saved CSV file
    """
    
    try:
        out_path = Path(csv_path).resolve()  # Resolve to absolute path to normalize any traversal sequences
        base = str(out_path.parent)  # Derive safe base from the resolved output file's own parent directory
        validate_output_path(base, str(out_path))  # Validate target is within its own resolved parent directory

        df.to_csv(csv_path, **to_csv_kwargs)  # Save DataFrame to CSV with original kwargs
        dataframe_reporting.maybe_render(
            df, is_visualizable,
            lambda: generate_table_image_from_dataframe(df, csv_path),
            lambda error: print(f"{BackgroundColors.YELLOW}Warning: PNG generation failed for {Path(csv_path).name}: {error}{Style.RESET_ALL}"),
        )
        return csv_path  # Return CSV path
    except Exception:
        raise  # Propagate exceptions (no silent failures)


def aggregate_feature_usage(results_df, top_n=None):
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

        counts = {}  # Dictionary to accumulate counts per model per feature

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

        df_counts = pd.DataFrame(matrix, index=pd.Index(feature_index), columns=pd.Index(model_names))  # Build counts DataFrame
        df_counts["total"] = df_counts.sum(axis=1)  # Compute total occurrences across models
        df_counts = df_counts.sort_values("total", ascending=False)  # Sort by total descending for top-N selection

        top_n_effective = min(n, len(df_counts))  # Cap top-N to available features
        return df_counts.head(top_n_effective)  # Return top-N slice
    except Exception:
        raise  # Propagate exceptions to caller (no silent failures)


def export_top_features_csv(feature_counts_df, csv_path, dataset_file=None):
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


def generate_feature_usage_heatmap(feature_counts_df, output_path, dataset_file=None):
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

        data = feature_counts_df.drop(columns=[c for c in feature_counts_df.columns if c == "total"], errors="ignore")  # Drop total for heatmap columns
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


def save_augmentation_comparison_results(file_path, comparison_results, config=None):
    """Delegate to :func:`reporting_pipeline.save_augmentation_comparison_results` with the active runtime."""
    return reporting_pipeline.save_augmentation_comparison_results(
        file_path, comparison_results, config, _runtime=sys.modules[__name__],
    )


def find_local_feature_file(file_dir, filename, config=None):
    """
    Attempt to locate <file_dir>/Feature_Analysis/<filename>.

    :param file_dir: Directory to search within
    :param filename: Filename to search for
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: The matching path or None
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Verifying local Feature_Analysis/ in directory: {BackgroundColors.CYAN}{file_dir}{BackgroundColors.GREEN} for file: {BackgroundColors.CYAN}{filename}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        candidate = os.path.join(file_dir, "Feature_Analysis", filename)  # Construct candidate path

        if verify_filepath_exists(candidate):  # If the candidate file exists
            return candidate  # Return the candidate path

        return None  # Not found
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def find_parent_feature_file(file_dir, filename, config=None):
    """
    Ascend parent directories searching for <parent>/Feature_Analysis/<filename>.

    :param file_dir: Directory to search within
    :param filename: Filename to search for
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: The matching path or None
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Ascending parent directories from: {BackgroundColors.CYAN}{file_dir}{BackgroundColors.GREEN} searching for file: {BackgroundColors.CYAN}{filename}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        path = file_dir  # Start from the file's directory
        while True:  # Loop until break
            candidate = os.path.join(path, "Feature_Analysis", filename)  # Construct candidate path
            if verify_filepath_exists(candidate):  # If the candidate file exists
                return candidate  # Return the candidate path

            parent = os.path.dirname(path)  # Get the parent directory
            if parent == path:  # If reached the root directory
                break  # Break the loop

            path = parent  # Move up to the parent directory

        return None  # Not found
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def find_dataset_level_feature_file(file_path, filename, config=None):
    """
    Try dataset-level search:

    - /.../Datasets/<dataset_name>/Feature_Analysis/<filename>
    - recursive search under dataset directory

    :param file_path: Path to the file
    :param filename: Filename to search for
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: The matching path or None
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Searching dataset-level Feature_Analysis for file: {BackgroundColors.CYAN}{filename}{BackgroundColors.GREEN} related to file: {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        abs_path = os.path.abspath(file_path)  # Get absolute path of the input file
        parts = abs_path.split(os.sep)  # Split the path into parts

        if "Datasets" not in parts:  # If "Datasets" is not in the path parts
            return None  # Nothing to do

        idx = parts.index("Datasets")  # Get the index of "Datasets"
        if idx + 1 >= len(parts):  # If there is no dataset name after "Datasets"
            return None  # Nothing to do

        dataset_dir = os.sep.join(parts[: idx + 2])  # Construct the dataset directory path

        candidate = os.path.join(dataset_dir, "Feature_Analysis", filename)  # Construct candidate path for the direct path
        if verify_filepath_exists(candidate):  # If the candidate file exists
            return candidate  # Return the candidate path

        matches = glob.glob(
            os.path.join(dataset_dir, "**", "Feature_Analysis", filename), recursive=True
        )  # Search recursively
        if matches:  # If matches are found
            return matches[0]  # Return the first match

        return None  # Not found
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def find_feature_file(file_path, filename, config=None):
    """
    Locate a feature-analysis CSV file related to `file_path`.

    Search order:
    - <file_dir>/Feature_Analysis/<filename>
    - ascend parent directories verifying <parent>/Feature_Analysis/<filename>
    - dataset-level folder under `.../Datasets/<dataset_name>/Feature_Analysis/<filename>`
    - fallback: search under workspace ./Datasets/**/Feature_Analysis/<filename>

    :param file_path: Path to the file
    :param filename: Filename to search for
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: The matching path or None
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Searching for feature analysis file: {BackgroundColors.CYAN}{filename}{BackgroundColors.GREEN} related to file: {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        file_dir = os.path.dirname(os.path.abspath(file_path))  # Get the directory of the input file

        result = find_local_feature_file(file_dir, filename, config=config)  # 1. Local Feature_Analysis in the same directory
        if result is not None:  # If found
            return result  # Return the result

        result = find_parent_feature_file(file_dir, filename, config=config)  # 2. Ascend parents verifying for Feature_Analysis
        if result is not None:  # If found
            return result  # Return the result

        result = find_dataset_level_feature_file(file_path, filename, config=config)  # 3. Dataset-level Feature_Analysis
        if result is not None:  # If found
            return result  # Return the result

        print(
            f"{BackgroundColors.YELLOW}Warning: Feature analysis file {BackgroundColors.CYAN}{filename}{BackgroundColors.YELLOW} not found for dataset containing {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW}.{Style.RESET_ALL}"
        )  # Output the warning message

        return None  # Return None if not found
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_genetic_algorithm_features(file_path, config=None):
    """
    Extracts the features selected by the Genetic Algorithm from the corresponding
    "Genetic_Algorithm_Results.csv" file located in the "Feature_Analysis"
    subdirectory relative to the input file's directory.

    It specifically retrieves the 'best_features' (a JSON string) from the row
    where the 'run_index' is 'best', and returns it as a Python list.

    :param file_path: Full path to the current CSV file being processed (e.g., "./Datasets/.../DrDoS_DNS.csv").
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of features selected by the GA, or None if the file is not found or fails to load/parse.
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Extracting GA features for file: {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        ga_results_path = find_feature_file(file_path, "Genetic_Algorithm/Genetic_Algorithm_Results.csv", config=config)  # Find the GA results file
        if ga_results_path is None:  # If the GA results file does not exist
            print(
                f"{BackgroundColors.YELLOW}Warning: GA results file not found for dataset containing {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW}. Skipping GA feature extraction for this file.{Style.RESET_ALL}"
            )
            return None  # Return None if the file does not exist

        print(f"{BackgroundColors.GREEN}[INFO] GA feature file found: {BackgroundColors.CYAN}{ga_results_path}{Style.RESET_ALL}")  # Log the resolved GA results file path

        try:  # Try to load the GA results
            low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag from config
            df = pd.read_csv(ga_results_path, low_memory=low_memory)  # Load the full GA results schema to support robust fallback selection
            df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names

            if "best_features" not in df.columns:  # Validate required feature payload column presence before row selection
                print(
                    f"{BackgroundColors.RED}Error: 'best_features' column not found in GA results file at {BackgroundColors.CYAN}{ga_results_path}{Style.RESET_ALL}"
                )  # Report schema mismatch when mandatory best_features column is missing
                return None  # Return None when GA results schema cannot provide selected features

            selected_row = None  # Initialize selected row as None before applying selection rules
            selected_source = ""  # Track selected-row strategy for diagnostic logging

            if "run_index" in df.columns:  # Prefer explicit best-run marker when run_index column exists
                run_index_norm = df["run_index"].fillna("").astype(str).str.strip().str.lower()  # Normalize run_index values for resilient matching
                best_rows = df[run_index_norm == "best"]  # Select rows explicitly marked as best run
                if not best_rows.empty:  # Continue only when at least one explicit best row exists
                    selected_row = best_rows.iloc[0]  # Select the first explicit best row preserving legacy behavior
                    selected_source = "run_index=best"  # Record legacy selection source for diagnostics

            if selected_row is None:  # Apply fallback logic only when explicit best run marker is unavailable
                best_features_norm = df["best_features"].fillna("").astype(str).str.strip()  # Normalize best_features payload for emptiness filtering
                candidate_rows = df[best_features_norm != ""]  # Keep only rows that contain a non-empty best_features payload

                metric_column = None  # Initialize metric column name used for fallback ranking
                for candidate_metric in ["cv_f1_score", "test_f1_score", "f1_score", "cv_fnr", "test_fnr", "cv_fpr", "test_fpr"]:  # Try known GA metric fields in priority order
                    if candidate_metric in candidate_rows.columns:  # Use first metric field present in the candidate rows
                        metric_column = candidate_metric  # Store detected metric field for row ranking
                        break  # Stop scanning once a valid ranking metric is found

                if metric_column is not None and not candidate_rows.empty:  # Rank fallback candidates when at least one metric column exists
                    ranked_rows = candidate_rows.copy()  # Copy candidate rows before numeric conversion and sorting
                    ranked_rows[metric_column] = pd.to_numeric(ranked_rows[metric_column], errors="coerce")  # Convert ranking metric to numeric values for deterministic ordering
                    ascending_order = metric_column.lower().endswith("fpr") or metric_column.lower().endswith("fnr")  # Use ascending order for error-rate metrics and descending for score metrics
                    ranked_rows = cast(Any, ranked_rows).sort_values(by=metric_column, ascending=ascending_order, na_position="last")  # Sort rows by the resolved metric with NaN values placed last
                    if not ranked_rows.empty:  # Continue only when ranking produced at least one usable row
                        selected_row = ranked_rows.iloc[0]  # Select the top-ranked fallback row
                        selected_source = f"fallback_metric={metric_column}"  # Record metric-based fallback source for diagnostics

                if selected_row is None and not candidate_rows.empty:  # Fallback to first valid payload row when no ranking metric was available
                    selected_row = candidate_rows.iloc[0]  # Select first non-empty best_features row as final fallback
                    selected_source = "fallback_first_non_empty_best_features"  # Record positional fallback source for diagnostics

            if selected_row is None:  # Abort when no row can provide a valid best_features payload
                print(
                    f"{BackgroundColors.RED}Error: 'best' run_index not found in GA results file at {BackgroundColors.CYAN}{ga_results_path}{BackgroundColors.RED}, and no fallback row with non-empty 'best_features' was found.{Style.RESET_ALL}"
                )  # Report final selection failure with explicit fallback outcome
                return None  # Return None when no usable GA feature row is available

            ga_runtime_seconds = selected_row_runtime_seconds(selected_row, ["elapsed_run_time", "feature_extraction_time_s"])  # Resolve GA runtime from the exact selected artifact row.
            if ga_runtime_seconds is None:  # Warn when selected GA row has no trusted timing field.
                print(f"{BackgroundColors.YELLOW}Warning: GA feature-selection time unavailable in {BackgroundColors.CYAN}{ga_results_path}{BackgroundColors.YELLOW}; leaving stacking timing empty.{Style.RESET_ALL}")  # Report unavailable GA timing without fabricating a value.
            else:  # Persist exact selected-row GA timing for result construction.
                record_feature_selection_runtime(config, "GA Features", ga_runtime_seconds)  # Store GA timing for this dataset context.

            best_features_raw = selected_row["best_features"]  # Read serialized best_features payload from the selected row
            parsed_features = best_features_raw  # Initialize parsed payload with raw value before decoding
            if isinstance(parsed_features, str):  # Decode serialized payload when best_features is stored as string
                decoded_value = parsed_features.strip()  # Normalize serialized payload whitespace before decoding
                for _ in range(2):  # Decode at most twice to support nested serialized payloads
                    if not isinstance(decoded_value, str):  # Stop decoding when payload is no longer a string
                        break  # Exit decode loop once payload becomes structured data
                    if decoded_value == "":  # Convert empty payload string into an empty list container
                        decoded_value = []  # Map empty payload to empty list for downstream normalization
                        break  # Stop decode loop after empty payload normalization
                    try:  # Prefer JSON decoding because GA writer exports JSON strings
                        decoded_value = json.loads(decoded_value)  # Decode JSON payload into Python structure
                        continue  # Continue decode loop for possible nested serialization
                    except Exception:
                        pass  # Fall through to Python-literal decode when JSON parsing fails
                    try:  # Support legacy literal string payloads from older exports
                        decoded_value = ast.literal_eval(decoded_value)  # Decode Python literal payload safely into Python structure
                        continue  # Continue decode loop for possible nested serialization
                    except Exception:
                        break  # Stop decode loop when no decoder can parse the remaining string
                parsed_features = decoded_value  # Store decoded payload for final normalization

            if isinstance(parsed_features, (tuple, set)):  # Normalize tuple/set payloads into ordered list container
                parsed_features = list(parsed_features)  # Convert tuple/set payload into list for downstream compatibility
            elif isinstance(parsed_features, np.ndarray):  # Normalize numpy array payloads into Python list container
                parsed_features = parsed_features.tolist()  # Convert numpy payload into list for downstream compatibility
            elif isinstance(parsed_features, str):  # Normalize single feature string payload into one-item list
                parsed_features = [parsed_features]  # Wrap single feature name string into list container

            if not isinstance(parsed_features, list):  # Validate final decoded payload type before returning features
                print(
                    f"{BackgroundColors.RED}Error: Invalid GA 'best_features' payload type ({type(parsed_features).__name__}) in {BackgroundColors.CYAN}{ga_results_path}{Style.RESET_ALL}"
                )  # Report unsupported payload type to preserve explicit diagnostics
                return None  # Return None when decoded payload is not a feature list

            ga_features = [str(f) for f in parsed_features]  # Normalize all feature names to strings for downstream consumers

            verbose_output(
                f"{BackgroundColors.GREEN}Successfully extracted {BackgroundColors.CYAN}{len(ga_features)}{BackgroundColors.GREEN} GA features using {BackgroundColors.CYAN}{selected_source}{BackgroundColors.GREEN}.{Style.RESET_ALL}",
                config=config
            )  # Output the verbose message

            return ga_features  # Return the list of GA features
        except Exception as e:  # If there is an error loading or parsing the file
            print(
                f"{BackgroundColors.RED}Error loading/parsing GA features from {BackgroundColors.CYAN}{ga_results_path}{BackgroundColors.RED}: {e}{Style.RESET_ALL}"
            )
            return None  # Return None if there was an error
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_principal_component_analysis_features(file_path, config=None):
    """
    Extracts the optimal number of Principal Components (n_components)
    from the "PCA_Results.csv" file located in the "Feature_Analysis"
    subdirectory relative to the input file's directory.

    Selection is based on the safest available PCA ranking logic:
      1. Highest test_f1_score
      2. Lowest test_fnr
      3. Lowest test_fpr
      4. Highest explained_variance
      5. Lowest n_components

    If the PCA results file does not contain the full metric set, the
    function falls back to choosing the row with the highest cv_f1_score.

    :param file_path: Full path to the current CSV file being processed (e.g., "./Datasets/.../DrDoS_DNS.csv").
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Integer representing the optimal number of components (n_components), or None if the file is not found or fails to load/parse.
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Extracting PCA features for file: {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        pca_results_path = find_feature_file(file_path, "PCA/PCA_Results.csv", config=config)  # Find the PCA results file
        if pca_results_path is None:  # If the PCA results file does not exist
            print(
                f"{BackgroundColors.YELLOW}Warning: PCA results file not found for dataset containing {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW}. Skipping PCA feature extraction for this file.{Style.RESET_ALL}"
            )
            return None  # Return None if the file does not exist

        print(f"{BackgroundColors.GREEN}[INFO] PCA_Results.csv found at: {BackgroundColors.CYAN}{pca_results_path}{Style.RESET_ALL}")  # Identify the analysis CSV resolved for component selection.

        try:  # Try to load the PCA results
            low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag from config
            df = pd.read_csv(pca_results_path, low_memory=low_memory)  # Load the PCA results file
            df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names
            print(f"{BackgroundColors.GREEN}[INFO] PCA analysis results loaded from: {BackgroundColors.CYAN}{pca_results_path}{Style.RESET_ALL}")  # Confirm successful CSV parsing before ranking configurations.

            if df.empty:  # Verify if the DataFrame is empty
                print(
                    f"{BackgroundColors.RED}Error: PCA results file at {BackgroundColors.CYAN}{pca_results_path}{BackgroundColors.RED} is empty.{Style.RESET_ALL}"
                )
                return None  # Return None if the DataFrame is empty

            required_columns = ["n_components", "cv_f1_score"]  # Required columns for PCA selection
            for col in required_columns:  # Ensure the required columns are present
                if col not in df.columns:
                    raise KeyError(col)  # Raise if a required column is missing

            metric_columns = ["test_f1_score", "test_fnr", "test_fpr", "explained_variance"]  # Metrics for safe ranking
            if all(col in df.columns for col in metric_columns):  # Use the full ranking only if all metrics exist
                df = df.copy()  # Make a copy before numeric conversion
                df["n_components"] = pd.to_numeric(df["n_components"], errors="raise")  # Normalize component counts
                df["test_f1_score"] = pd.to_numeric(df["test_f1_score"], errors="raise")  # Normalize test F1 scores
                df["test_fnr"] = pd.to_numeric(df["test_fnr"], errors="raise")  # Normalize test FNR
                df["test_fpr"] = pd.to_numeric(df["test_fpr"], errors="raise")  # Normalize test FPR
                df["explained_variance"] = pd.to_numeric(df["explained_variance"], errors="raise")  # Normalize explained variance

                sorted_df = df.sort_values(
                    by=["test_f1_score", "test_fnr", "test_fpr", "explained_variance", "n_components"],
                    ascending=[False, True, True, False, True],
                    kind="mergesort",
                )  # Rank candidates with stable sorting and explicit tie-breakers
                selected_row = sorted_df.iloc[0]  # Select the best row after ranking.
                best_n_components = selected_row["n_components"]  # Select n_components from the best row.
            else:  # Fallback to CV F1 when the full metric set is unavailable
                best_row_index = df["cv_f1_score"].idxmax()  # Find the highest CV F1-Score row
                selected_row = df.loc[best_row_index]  # Select the same CV-ranked PCA row.
                best_n_components = selected_row["n_components"]  # Select n_components from the best CV F1 row

            verbose_output(
                f"{BackgroundColors.GREEN}Successfully extracted best PCA configuration. Optimal components: {BackgroundColors.CYAN}{best_n_components}{Style.RESET_ALL}"
            )  # Output the verbose message

            best_n_components_int = int(cast(Any, pd.to_numeric(best_n_components, errors="raise")))  # Ensure it's an integer
            pca_runtime_seconds = selected_row_runtime_seconds(selected_row, ["feature_extraction_time_s"])  # Resolve PCA timing from the exact selected component row.
            if pca_runtime_seconds is None:  # Warn when selected PCA row has no trusted timing field.
                print(f"{BackgroundColors.YELLOW}Warning: PCA feature-selection time unavailable for {BackgroundColors.CYAN}{best_n_components_int}{BackgroundColors.YELLOW} components in {BackgroundColors.CYAN}{pca_results_path}{BackgroundColors.YELLOW}; leaving stacking timing empty.{Style.RESET_ALL}")  # Report unavailable PCA timing without fabricating a value.
            else:  # Persist exact selected-row PCA timing for result construction.
                record_feature_selection_runtime(config, "PCA Components", pca_runtime_seconds)  # Store PCA timing for this dataset context.
            print(f"{BackgroundColors.GREEN}[INFO] PCA optimal component count selected from PCA_Results.csv: {BackgroundColors.CYAN}{best_n_components_int}{Style.RESET_ALL}")  # Report the selected component count separately from transformer loading.

            return best_n_components_int  # Return the optimal number of components

        except KeyError as e:  # Handle missing columns
            print(
                f"{BackgroundColors.RED}Error: Required column {e} not found in PCA results file at {BackgroundColors.CYAN}{pca_results_path}{Style.RESET_ALL}"
            )
            return None  # Return None if required column is missing
        except Exception as e:  # Handle other errors (loading, parsing, etc.)
            print(
                f"{BackgroundColors.RED}Error loading/parsing PCA features from {BackgroundColors.CYAN}{pca_results_path}{BackgroundColors.RED}: {e}{Style.RESET_ALL}"
            )
            return None  # Return None if there was an error
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_recursive_feature_elimination_features(file_path, config=None):
    """
    Extracts the "top_features" list (Python literal string) from the first row of the
    "RFE_Run_Results.csv" file located in the "Feature_Analysis" subdirectory
    relative to the input file's directory.

    :param file_path: Full path to the current CSV file being processed (e.g., "./Datasets/.../DrDoS_DNS.csv").
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of top features selected by RFE from the first run, or None if the file is not found or fails to load/parse.
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Extracting RFE features for file: {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        rfe_runs_path = find_feature_file(file_path, "RFE/RFE_Run_Results.csv", config=config)  # Find the RFE runs file
        if rfe_runs_path is None:  # If the RFE runs file does not exist
            print(
                f"{BackgroundColors.YELLOW}Warning: RFE runs file not found for dataset containing {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW}. Skipping RFE feature extraction for this file.{Style.RESET_ALL}"
            )
            return None  # Return None if the file does not exist

        print(f"{BackgroundColors.GREEN}[INFO] RFE feature file found: {BackgroundColors.CYAN}{rfe_runs_path}{Style.RESET_ALL}")  # Log the resolved RFE runs file path

        try:  # Try to load the RFE runs results
            low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag from config
            df = pd.read_csv(rfe_runs_path, low_memory=low_memory)  # Load full RFE schema so selected-row timing can be preserved when present.
            df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names

            if not df.empty:  # Verify if the DataFrame is not empty
                selected_row = df.loc[0]  # Preserve current first-row RFE feature selection behavior.
                rfe_runtime_seconds = selected_row_runtime_seconds(selected_row, ["feature_extraction_time_s"])  # Resolve RFE selector timing only from trusted selector field.
                if rfe_runtime_seconds is None:  # Warn when selected RFE row has no trusted feature-selection timing field.
                    print(f"{BackgroundColors.YELLOW}Warning: RFE feature-selection time unavailable in {BackgroundColors.CYAN}{rfe_runs_path}{BackgroundColors.YELLOW}; leaving stacking timing empty.{Style.RESET_ALL}")  # Report unavailable RFE timing without fabricating a value.
                else:  # Persist exact selected-row RFE timing for result construction.
                    record_feature_selection_runtime(config, "RFE Features", rfe_runtime_seconds)  # Store RFE timing for this dataset context.
                top_features_raw = selected_row["top_features"]  # Get the "top_features" from the selected row

                rfe_features = top_features_raw  # Keep raw value and normalize below to avoid string/char splitting
                if isinstance(rfe_features, str):  # If serialized, decode safely and support double-encoded payloads
                    decoded_value = rfe_features.strip()  # Normalize whitespace around serialized payload
                    for _ in range(2):  # Decode at most twice to support nested JSON string payloads
                        if not isinstance(decoded_value, str):  # Stop when payload is no longer a string
                            break
                        if decoded_value == "":  # Empty serialized payload maps to an empty feature list
                            decoded_value = []
                            break
                        try:  # Prefer JSON decoding because RFE exports JSON strings
                            decoded_value = json.loads(decoded_value)
                            continue
                        except Exception:
                            pass
                        try:  # Fallback for legacy Python-literal serialized payloads
                            decoded_value = ast.literal_eval(decoded_value)
                            continue
                        except Exception:
                            break
                    rfe_features = decoded_value  # Store decoded payload for type normalization

                if isinstance(rfe_features, (tuple, set)):  # Normalize tuple/set payloads to list for downstream compatibility
                    rfe_features = list(rfe_features)
                elif isinstance(rfe_features, np.ndarray):  # Normalize numpy array payloads to list for downstream compatibility
                    rfe_features = rfe_features.tolist()
                elif isinstance(rfe_features, str):  # Defensive fallback: treat single feature name as one-item list
                    rfe_features = [rfe_features]

                if not isinstance(rfe_features, list):  # Validate normalized payload type before returning
                    raise ValueError(f"Invalid RFE top_features payload type: {type(rfe_features).__name__}")

                rfe_features = [str(f) for f in rfe_features]  # Ensure all feature names are strings

                verbose_output(
                    f"{BackgroundColors.GREEN}Successfully extracted RFE top features from Run 1. Total features: {BackgroundColors.CYAN}{len(rfe_features)}{Style.RESET_ALL}",
                    config=config
                )  # Output the verbose message

                return rfe_features  # Return the list of RFE features
            else:  # If the DataFrame is empty
                print(
                    f"{BackgroundColors.RED}Error: RFE runs file at {BackgroundColors.CYAN}{rfe_runs_path}{BackgroundColors.RED} is empty.{Style.RESET_ALL}"
                )
                return None  # Return None if the file is empty

        except Exception as e:  # If there is an error loading or parsing the file
            print(
                f"{BackgroundColors.RED}Error loading/parsing RFE features from {BackgroundColors.CYAN}{rfe_runs_path}{BackgroundColors.RED}: {e}{Style.RESET_ALL}"
            )
            return None  # Return None if there was an error
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_extra_trees_features(file_path: str, config: Optional[dict] = None) -> Optional[List[str]]:
    """
    Extract selected Extra Trees features from the ranked results CSV.

    :param file_path: Full path to the current CSV file or dataset directory being processed.
    :param config: Configuration dictionary, using CONFIG when omitted.
    :return: Ranked selected Extra Trees feature names, or None when disabled.
    """

    try:  # Preserve repository error-reporting contract
        if config is None:  # Use global configuration when omitted
            config = CONFIG  # Assign global config fallback

        feature_sets_config = config.get("stacking", {}).get("feature_sets_config", {})  # Read feature-set toggles
        if not feature_sets_config.get("use_extra_trees", True):  # Skip extraction when Extra Trees is disabled
            return None  # Return absent feature list for disabled mode

        extra_trees_config = config.get("extra_trees", {})  # Read Extra Trees configuration
        selection_config = extra_trees_config.get("selection", {})  # Read selected-count configuration
        export_config = extra_trees_config.get("export", {})  # Read Extra Trees export configuration
        expected_count = int(selection_config.get("n_features_to_select", 20))  # Resolve expected Extra-Trees-20 count
        if expected_count < 1:  # Reject invalid selected-feature counts before artifact loading
            raise ValueError("extra_trees.selection.n_features_to_select must be greater than or equal to 1")  # Raise selected-count validation error
        results_filename = str(export_config.get("results_filename", "Extra_Trees_Results.csv"))  # Resolve configured results filename
        extra_trees_results_path = find_feature_file(file_path, f"Extra_Trees/{results_filename}", config=config)  # Resolve Extra Trees feature-ranking CSV

        if extra_trees_results_path is None:  # Fail clearly when enabled but artifact is absent
            raise FileNotFoundError(f"Extra Trees results file not found for dataset containing {file_path}")  # Raise explicit missing-artifact error

        low_memory = config.get("execution", {}).get("low_memory", False)  # Read low-memory CSV mode
        df = pd.read_csv(extra_trees_results_path, low_memory=low_memory)  # Load the ranked Extra Trees result file
        df.columns = df.columns.str.strip()  # Normalize result column names

        required_columns = ["feature_name", "extra_trees_importance", "importance_rank", "selected"]  # Define required named schema
        missing_columns = [column for column in required_columns if column not in df.columns]  # Identify missing schema columns
        if missing_columns:  # Reject malformed results instead of positional fallback
            raise ValueError(f"Extra Trees results file missing required columns: {missing_columns}")  # Raise schema error
        if df.empty:  # Reject empty ranked result files
            raise ValueError(f"Extra Trees results file is empty: {extra_trees_results_path}")  # Raise empty-file error

        if df["feature_name"].isna().any():  # Reject missing selected-feature names
            raise ValueError("Extra Trees results contain missing feature_name values")  # Raise feature-name error
        if df["extra_trees_importance"].isna().any():  # Reject missing importance values
            raise ValueError("Extra Trees results contain missing extra_trees_importance values")  # Raise importance error
        if df["importance_rank"].isna().any():  # Reject missing rank values
            raise ValueError("Extra Trees results contain missing importance_rank values")  # Raise rank error
        if df["selected"].isna().any():  # Reject missing selected-state values
            raise ValueError("Extra Trees results contain missing selected values")  # Raise selected-mask error

        df = df.copy()  # Copy ranked rows before normalization
        df["feature_name"] = df["feature_name"].astype(str).str.strip()  # Normalize feature-name strings
        if (df["feature_name"] == "").any():  # Reject empty feature names
            raise ValueError("Extra Trees results contain empty feature_name values")  # Raise empty-name error
        df["extra_trees_importance"] = pd.to_numeric(df["extra_trees_importance"], errors="raise")  # Normalize importance values
        df["importance_rank"] = pd.to_numeric(df["importance_rank"], errors="raise").astype(int)  # Normalize integer ranks
        selected_text = df["selected"].astype(str).str.strip().str.lower()  # Normalize selected-state strings
        valid_selected_values = {"true", "false", "1", "0", "yes", "no", "selected", "not selected"}  # Define supported selected-state values
        invalid_selected_values = set(selected_text.unique()) - valid_selected_values  # Identify unsupported selected-state values
        if invalid_selected_values:  # Reject ambiguous selected-state encoding
            raise ValueError(f"Extra Trees results contain invalid selected values: {sorted(invalid_selected_values)}")  # Raise selected-mask schema error
        df["selected"] = selected_text.isin({"true", "1", "yes", "selected"})  # Convert selected-state values to boolean mask

        if "dataset_path" in df.columns:  # Verify dataset-path ownership when available
            stored_paths = [str(value).strip() for value in df["dataset_path"].dropna().unique() if str(value).strip()]  # Collect stored dataset paths
            if stored_paths:  # Apply ownership validation only when metadata exists
                file_resolved = Path(file_path).expanduser().resolve()  # Resolve active dataset path
                ownership_valid = False  # Track whether any stored path matches the active dataset scope
                for stored_path in stored_paths:  # Compare every stored dataset path
                    stored_resolved = Path(stored_path).expanduser().resolve()  # Resolve stored dataset path relative to cwd
                    if stored_resolved == file_resolved or stored_resolved.is_relative_to(file_resolved if file_resolved.is_dir() else file_resolved.parent):  # Accept same file or file under active directory
                        ownership_valid = True  # Mark metadata ownership as valid
                        break  # Stop after first valid ownership match
                if not ownership_valid:  # Reject results from another dataset scope
                    raise ValueError(f"Extra Trees results belong to {stored_paths}, not {file_path}")  # Raise ownership mismatch
        elif "dataset" in df.columns:  # Fall back to dataset stem validation when path metadata is absent
            expected_names = {Path(file_path).stem, Path(file_path).name, Path(file_path).parent.name}  # Resolve accepted dataset identity tokens
            dataset_names = {str(value).strip() for value in df["dataset"].dropna().unique() if str(value).strip()}  # Collect stored dataset identifiers
            if dataset_names and dataset_names.isdisjoint(expected_names):  # Reject mismatched dataset identities
                raise ValueError(f"Extra Trees results dataset values {sorted(dataset_names)} do not match {sorted(expected_names)}")  # Raise ownership mismatch

        selected_rows = df[df["selected"]].sort_values(["importance_rank", "extra_trees_importance"], ascending=[True, False], kind="mergesort")  # Preserve ranked selected-feature order
        actual_count = int(len(selected_rows))  # Count selected rows
        if actual_count != expected_count:  # Enforce exact configured selection size
            raise ValueError(f"Extra Trees selected {actual_count} features but expected {expected_count}")  # Raise selection-count mismatch
        if "actual_selected_feature_count" in df.columns and int(pd.to_numeric(df["actual_selected_feature_count"].dropna().iloc[0], errors="raise")) != actual_count:  # Validate recorded actual count when present
            raise ValueError("Extra Trees actual_selected_feature_count does not match selected rows")  # Raise recorded-count mismatch
        if "configured_selected_feature_count" in df.columns and int(pd.to_numeric(df["configured_selected_feature_count"].dropna().iloc[0], errors="raise")) != expected_count:  # Validate recorded configured count when present
            raise ValueError("Extra Trees configured_selected_feature_count does not match configuration")  # Raise configured-count mismatch

        selected_features = selected_rows["feature_name"].tolist()  # Convert selected names to ordered list
        extra_trees_runtime_seconds = selected_row_runtime_seconds(selected_rows.iloc[0], ["elapsed_run_time", "feature_extraction_time_s"])  # Resolve timing from one selected row without summing duplicated ranked rows.
        if extra_trees_runtime_seconds is None:  # Warn when selected Extra Trees rows have no trusted timing field.
            print(f"{BackgroundColors.YELLOW}Warning: Extra Trees feature-selection time unavailable in {BackgroundColors.CYAN}{extra_trees_results_path}{BackgroundColors.YELLOW}; leaving stacking timing empty.{Style.RESET_ALL}")  # Report unavailable Extra Trees timing without fabricating a value.
        else:  # Persist exact selected-row Extra Trees timing for result construction.
            record_feature_selection_runtime(config, "Extra Trees Features", extra_trees_runtime_seconds)  # Store Extra Trees timing for this dataset context.
        if len(selected_features) != len(set(selected_features)):  # Reject duplicate selected features
            raise ValueError("Extra Trees selected features contain duplicates")  # Raise duplicate-feature error
        excluded_names = {"unnamed 0", "unnamed_0", "flow id", "flow_id", "source ip", "source_ip", "destination ip", "destination_ip", "timestamp"}  # Define leakage-prone selected-name identities
        blocked_features = [feature for feature in selected_features if sanitize_feature_name(feature) in excluded_names]  # Identify selected metadata columns
        if blocked_features:  # Reject leakage-prone selected columns
            raise ValueError(f"Extra Trees selected excluded metadata columns: {blocked_features}")  # Raise leakage-column error

        verbose_output(f"{BackgroundColors.GREEN}Extra Trees Features successfully loaded for {BackgroundColors.CYAN}{os.path.basename(str(file_path))}{BackgroundColors.GREEN}. Total features: {BackgroundColors.CYAN}{len(selected_features)}{Style.RESET_ALL}", config=config)  # Log successful Extra Trees load
        verbose_output(f"{BackgroundColors.GREEN}Extra Trees Selected Features: {BackgroundColors.CYAN}{selected_features}{Style.RESET_ALL}", config=config)  # Log selected Extra Trees features
        return selected_features  # Return ranked selected names
    except Exception as e:  # Preserve repository exception reporting
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to prevent silent Full Features fallback


def load_feature_selection_results(file_path, config=None):
    """
    Load GA, RFE, PCA, and Extra Trees feature selection artifacts for a given dataset file and
    print concise status messages.

    :param file_path: Path to the dataset CSV being processed.
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features)
    """
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        config.setdefault("stacking", {})["feature_selection_runtime_s_by_feature_set"] = {"full": 0.0}  # Reset selected artifact timings for this dataset context.

        ga_selected_features = extract_genetic_algorithm_features(file_path, config=config)  # Extract GA features
        if ga_selected_features:  # If GA features were successfully extracted
            verbose_output(
                f"{BackgroundColors.GREEN}Genetic Algorithm Features successfully loaded for {BackgroundColors.CYAN}{os.path.basename(file_path)}{BackgroundColors.GREEN}. Total features: {BackgroundColors.CYAN}{len(ga_selected_features)}{Style.RESET_ALL}",
                config=config
            )
            verbose_output(
                f"{BackgroundColors.GREEN}Genetic Algorithm Selected Features - {len(ga_selected_features)} features: {BackgroundColors.CYAN}{ga_selected_features}{Style.RESET_ALL}",
                config=config
            )
        else:  # If GA features were not extracted
            print(
                f"{BackgroundColors.YELLOW}Proceeding without GA features for {BackgroundColors.CYAN}{os.path.basename(file_path)}{Style.RESET_ALL}"
            )

        pca_n_components = extract_principal_component_analysis_features(file_path, config=config)  # Extract PCA components
        if pca_n_components:  # If PCA components were successfully extracted
            verbose_output(
                f"{BackgroundColors.GREEN}PCA optimal components successfully loaded for {BackgroundColors.CYAN}{os.path.basename(file_path)}{BackgroundColors.GREEN}: {BackgroundColors.CYAN}{pca_n_components}{Style.RESET_ALL}",
                config=config
            )
            verbose_output(
                f"{BackgroundColors.GREEN}PCA Number of Components - {pca_n_components} components: {BackgroundColors.CYAN}{pca_n_components}{Style.RESET_ALL}",
                config=config
            )
        else:  # If PCA components were not extracted
            print(
                f"{BackgroundColors.YELLOW}Proceeding without PCA components for {BackgroundColors.CYAN}{os.path.basename(file_path)}{Style.RESET_ALL}"
            )

        rfe_selected_features = extract_recursive_feature_elimination_features(file_path, config=config)  # Extract RFE features
        if rfe_selected_features:  # If RFE features were successfully extracted
            verbose_output(
                f"{BackgroundColors.GREEN}RFE Features successfully loaded for {BackgroundColors.CYAN}{os.path.basename(file_path)}{BackgroundColors.GREEN}. Total features: {BackgroundColors.CYAN}{len(rfe_selected_features)}{Style.RESET_ALL}",
                config=config
            )
            verbose_output(
                f"{BackgroundColors.GREEN}RFE Selected Features - {len(rfe_selected_features)} features: {BackgroundColors.CYAN}{rfe_selected_features}{Style.RESET_ALL}",
                config=config
            )
        else:  # If RFE features were not extracted
            print(
                f"{BackgroundColors.YELLOW}Proceeding without RFE features for {BackgroundColors.CYAN}{os.path.basename(file_path)}{Style.RESET_ALL}"
            )

        extra_trees_selected_features = extract_extra_trees_features(file_path, config=config)  # Extract Extra Trees features
        if extra_trees_selected_features:  # If Extra Trees features were successfully extracted
            verbose_output(
                f"{BackgroundColors.GREEN}Extra Trees Selected Features - {len(extra_trees_selected_features)} features: {BackgroundColors.CYAN}{extra_trees_selected_features}{Style.RESET_ALL}",
                config=config
            )
        else:  # Report disabled or absent Extra Trees feature mode
            print(f"{BackgroundColors.YELLOW}Proceeding without Extra Trees features for {BackgroundColors.CYAN}{os.path.basename(str(file_path))}{Style.RESET_ALL}")  # Log Extra Trees absence

        return ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features  # Return the extracted features
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def resolve_format_extension(file_format: str) -> str:
    """
    Resolve a file format string to its dot-prefixed file extension.

    :param file_format: File format string (arff, csv, parquet, txt).
    :return: Dot-prefixed file extension string.
    """

    try:
        return dataset_metadata.resolve_format_extension(file_format)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_arff_with_scipy(input_path: str, config=None) -> pd.DataFrame:
    """
    Load an ARFF file using scipy, decoding byte strings when necessary.

    :param input_path: Path to the ARFF file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the ARFF file.
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Loading ARFF file with scipy: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        return dataset_readers.read_scipy_arff(input_path, scipy_arff.loadarff, pd.DataFrame)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_arff_with_liac(input_path: str, config=None) -> pd.DataFrame:
    """
    Load an ARFF file using the liac-arff library.

    :param input_path: Path to the ARFF file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the ARFF file.
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Loading ARFF file with liac-arff: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        return dataset_readers.read_liac_arff(input_path, arff.load, pd.DataFrame, pd.Index)
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_arff_file(input_path: str, config=None) -> pd.DataFrame:
    """
    Load an ARFF file, trying scipy first and falling back to liac-arff if needed.

    :param input_path: Path to the ARFF file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the ARFF file.
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        try:  # Attempt to load using scipy
            return load_arff_with_scipy(input_path, config=config)  # Return DataFrame from scipy loader
        except Exception as e:  # If scipy fails, warn and try liac-arff
            verbose_output(
                f"{BackgroundColors.YELLOW}Warning: Failed to load ARFF with scipy ({e}). Trying liac-arff...{Style.RESET_ALL}",
                config=config
            )  # Output fallback warning message

            try:  # Attempt to load using liac-arff
                return load_arff_with_liac(input_path, config=config)  # Return DataFrame from liac loader
            except Exception as e2:  # If both loaders fail
                raise RuntimeError(f"Failed to load ARFF file with both scipy and liac-arff: {e2}")  # Raise combined error
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_parquet_file(input_path: str, config=None) -> pd.DataFrame:
    """
    Load a Parquet file into a pandas DataFrame.

    :param input_path: Path to the Parquet file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the Parquet file.
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Loading Parquet file: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        return pd.read_parquet(input_path)  # Load and return the Parquet file as a DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_txt_file(input_path: str, config=None) -> pd.DataFrame:
    """
    Load a TXT file into a pandas DataFrame, assuming tab-separated values.

    :param input_path: Path to the TXT file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame containing the loaded dataset.
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Loading TXT file: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag from config
        df = pd.read_csv(input_path, sep="\t", low_memory=low_memory)  # Load TXT file using tab separator

        return df  # Return the DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def dispatch_format_loader(file_path: str, file_format: str, config=None) -> pd.DataFrame:
    """
    Dispatch dataset loading to the appropriate loader based on the given file format.

    :param file_path: Path to the dataset file to load.
    :param file_format: File format string: arff, csv, parquet, or txt.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: pandas DataFrame loaded from the file.
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        supported_formats = {"arff", "csv", "parquet", "txt"}  # Set of supported file formats
        if file_format not in supported_formats:  # If the format is not supported
            raise ValueError(f"Unsupported file format: '{file_format}'. Supported: {sorted(supported_formats)}")  # Raise error for unsupported format

        low_memory = config.get("execution", {}).get("low_memory", False)  # Read low memory flag from config

        if file_format == "arff":  # If the file format is ARFF
            return load_arff_file(file_path, config=config)  # Load and return ARFF file
        elif file_format == "csv":  # If the file format is CSV
            df = pd.read_csv(file_path, low_memory=low_memory)  # Load CSV file with configured memory mode
            return df  # Return the loaded CSV DataFrame
        elif file_format == "parquet":  # If the file format is Parquet
            return load_parquet_file(file_path, config=config)  # Load and return Parquet file
        elif file_format == "txt":  # If the file format is TXT
            return load_txt_file(file_path, config=config)  # Load and return TXT file
        return pd.DataFrame()  # Return empty DataFrame to satisfy return contract
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics

def load_augmented_dataset(file_path: str, config=None) -> Optional[pd.DataFrame]:
    """
    Load an augmented dataset file and return a DataFrame.
    Supports csv, txt, parquet, and arff formats via stacking.augmentation_file_format.

    :param file_path: Path to the augmented dataset file.
    :param config: Configuration dictionary (uses global CONFIG if None).
    :return: DataFrame or None if file not found or invalid.
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"\n{BackgroundColors.GREEN}Loading augmented dataset from: {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config
        )  # Output the loading augmented dataset message

        if not verify_filepath_exists(file_path):  # If the augmented dataset file does not exist
            print(f"{BackgroundColors.RED}Augmented dataset file not found: {file_path}{Style.RESET_ALL}")
            return None  # Return None

        file_format = config.get("stacking", {}).get("augmentation_file_format", "csv")  # Read configured augmentation file format

        verbose_output(
            f"{BackgroundColors.GREEN}Loading augmented dataset with format: {BackgroundColors.CYAN}{file_format}{Style.RESET_ALL}",
            config=config
        )  # Output the selected format message

        df = dispatch_format_loader(file_path, file_format, config=config)  # Dispatch to the appropriate loader

        df = dataset_readers.validate_tabular_columns(df, f"{BackgroundColors.RED}Augmented dataset must have at least 1 feature and 1 target.{Style.RESET_ALL}")
        if df is None:
            return None

        return df  # Return the loaded DataFrame
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def load_dataset(file_path: str, config=None) -> Optional[pd.DataFrame]:
    """
    Load a dataset file and return a DataFrame.
    Supports csv, txt, parquet, and arff formats via stacking.dataset_file_format.

    :param file_path: Path to the dataset file.
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: DataFrame
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Loading dataset from: {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config
        )  # Output the loading dataset message

        if not verify_filepath_exists(file_path):  # If the dataset file does not exist
            print(f"{BackgroundColors.RED}Dataset file not found: {file_path}{Style.RESET_ALL}")
            return None  # Return None

        file_format = config.get("stacking", {}).get("dataset_file_format", "csv")  # Read configured dataset file format

        verbose_output(
            f"{BackgroundColors.GREEN}Loading dataset with format: {BackgroundColors.CYAN}{file_format}{Style.RESET_ALL}",
            config=config
        )  # Output the selected format message

        df = dispatch_format_loader(file_path, file_format, config=config)  # Dispatch to the appropriate loader

        df = dataset_readers.validate_tabular_columns(df, f"{BackgroundColors.RED}Dataset must have at least 1 feature and 1 target.{Style.RESET_ALL}")
        if df is None:
            return None

        return df  # Return the loaded DataFrame
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def sanitize_feature_name(name: str) -> str:
    """
    Normalize a single feature name for whitespace-agnostic, case-insensitive comparison only.

    :param name: Raw feature name string to normalize for comparison.
    :return: Normalized lowercase feature name string suitable for comparison only.
    """

    try:
        if not isinstance(name, str):  # Verify the input is a string before processing
            name = str(name)  # Convert non-string input to string for safe normalization
        name = re.sub(r"[\u200b\u200c\u200d\ufeff\u00a0\u2060\u2028\u2029]", "", name)  # Remove invisible and zero-width unicode characters
        name = name.strip()  # Strip leading and trailing whitespace from the name
        name = re.sub(r" +", " ", name)  # Collapse multiple consecutive spaces into a single space
        return name.lower()  # Return lowercase form for case-insensitive comparison only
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
    
    try:
        return feature_names.sanitize_feature_names(columns, scalar_string=True)
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def verify_selected_features_exist(selected_features: list, dataset_columns: list, method_name: str) -> list:
    """
    Verify that features selected by a feature-selection method exist in the dataset columns.

    :param selected_features: list of selected feature names (strings)
    :param dataset_columns: list of dataset column names (strings)
    :param method_name: human-friendly method name (e.g., 'GA', 'RFE', 'PCA')
    :return: filtered list of valid feature names mapped to original dataset column names
    """

    return feature_sets.verify_selected_features_exist(
        selected_features,
        dataset_columns,
        method_name,
        BackgroundColors=BackgroundColors,
        Style=Style,
        sanitize_feature_name=sanitize_feature_name,
    )


def preprocess_dataframe(df, remove_zero_variance=True, config=None):
    """Delegate to :func:`preprocessing_pipeline.preprocess_dataframe` with the active runtime."""
    _owned_df = [df]
    del df
    return preprocessing_pipeline.preprocess_dataframe(
        _owned_df, remove_zero_variance, config, _runtime=sys.modules[__name__],
    )


def scale_and_split(X, y, test_size=0.2, random_state=42, config=None, row_metadata: Optional[pd.DataFrame] = None):
    """Delegate to :func:`preprocessing_pipeline.scale_and_split` with the active runtime."""
    _owned_X = [X]
    del X
    return preprocessing_pipeline.scale_and_split(
        _owned_X, y, test_size, random_state, config, row_metadata, _runtime=sys.modules[__name__],
    )


def get_models(config=None):
    """
    Initializes and returns a dictionary of models to train.

    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary of model name and instance
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        models = classifier_catalog.stacking_prototypes(config)

        classifiers_list = config.get("stacking", {}).get("enabled_classifiers", None)  # Read optional classifier filter list from config

        if classifiers_list is None:  # If no classifier filter key is present, preserve original behavior
            return {name: model for name, model in models.items() if name not in ("FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder", "LSTM")}  # Preserve the original nine-classifier default without enabling expensive neural models

        unique_classifiers = list(dict.fromkeys(classifiers_list))  # Deduplicate classifiers list while preserving insertion order
        filtered_models = {k: v for k, v in models.items() if k in unique_classifiers}  # Retain only classifiers whose names appear in the filter list

        enabled_names = list(filtered_models.keys())  # Collect names of enabled classifiers for logging
        disabled_names = [k for k in models if k not in filtered_models]  # Collect names of disabled classifiers for logging

        return filtered_models  # Return filtered models dictionary, may be empty if all names were invalid or list was empty
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def filter_matching_hyperparams(df: pd.DataFrame, csv_path: str, config: dict) -> pd.DataFrame:
    """
    Filter hyperparameter optimization rows by normalized dataset path for combined files evaluation mode.

    :param df: DataFrame loaded from the hyperparameter optimization CSV file.
    :param csv_path: Full path to the dataset CSV file being processed.
    :param config: Configuration dictionary for verbose output.
    :return: Filtered DataFrame of matching rows, or empty DataFrame if no match found.
    """

    try:
        if "dataset_path" not in df.columns:  # Combined-files matching requires an explicit dataset directory identity.
            return pd.DataFrame()  # Return no matches when the artifact cannot identify its dataset path.

        repository_root = Path(__file__).resolve().parent  # Resolve relative artifact paths from the repository root used by the application.
        runtime_path = Path(str(csv_path).strip()).expanduser()  # Normalize the representative runtime path without changing the raw input.
        if not runtime_path.is_absolute():  # Resolve relative runtime inputs using the same repository-root convention.
            runtime_path = repository_root / runtime_path  # Build the complete runtime path before directory normalization.
        normalized_runtime_path = os.path.normcase(str(resolve_dataset_root_path(str(runtime_path))))  # Normalize the representative file to its complete dataset-directory path.

        normalized_artifact_paths = []  # Store comparison-only paths without modifying the dataframe's raw dataset_path values.
        for raw_dataset_path in df["dataset_path"]:  # Normalize each artifact dataset directory deterministically.
            if pd.isna(raw_dataset_path) or not str(raw_dataset_path).strip():  # Ignore missing dataset identities.
                normalized_artifact_paths.append(None)  # Preserve row alignment for non-matching missing values.
                continue  # Continue with the next artifact row.
            artifact_path = Path(str(raw_dataset_path).strip()).expanduser()  # Normalize user-home syntax and redundant path text.
            if not artifact_path.is_absolute():  # Resolve relative artifact paths from the verified repository root.
                artifact_path = repository_root / artifact_path  # Build the complete artifact dataset path.
            normalized_artifact_paths.append(os.path.normcase(str(resolve_dataset_root_path(str(artifact_path)))))  # Normalize directory intent, dot components, and trailing separators.

        normalized_dataset_paths = pd.Series(normalized_artifact_paths, index=df.index, dtype="object")  # Align comparison-only normalized paths with the original rows.
        path_match = cast(pd.DataFrame, df.loc[normalized_dataset_paths == normalized_runtime_path, :])  # Compare complete normalized dataset paths for equality.
        verbose_output(
            f"[DEBUG] filter_matching_hyperparams: matched {len(path_match)} row(s) by normalized dataset_path",
            config=config
        )  # Log the deterministic combined-files match count.
        return path_match  # Return only exact normalized dataset-path matches.
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_hyperparameter_optimization_results(csv_path, config=None):
    """
    Extract hyperparameter optimization results for a specific dataset file.

    Looks for the HYPERPARAMETERS_FILENAME file in the "Classifiers_Hyperparameters"
    subdirectory relative to the dataset CSV file. Matches the normalized dataset
    path in combined mode and the current base_csv filename in separate mode.

    This function extracts **only the best hyperparameters** for each classifier
    that corresponds to the current file being processed.

    :param csv_path: Path to the dataset CSV file being processed.
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary mapping model names to their best hyperparameters, or None if not found.
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        config.setdefault("stacking", {})["hyperparameter_optimization_runtime_s_by_model"] = {}  # Reset HP timings for this dataset context.
        stack_cfg = config.get("stacking", {})
        policy = stack_cfg.get("hpo_artifact_policy", HPO_DEFAULT_POLICY)
        if policy not in HPO_POLICIES:
            raise ValueError("stacking.hpo_artifact_policy must be exact_or_single, exact or legacy_single")
        if policy in HPO_SCOPED_POLICIES:
            # The unscoped API cannot select a modern row without actual features and split.
            if stack_cfg.get("combined_files_evaluation", True) and read_hpo_rows(csv_path, config):
                print("HPO: per-file optimized parameters are unavailable for combined-scope stacking; skipping optimized mode")
            return None
        if stack_cfg.get("combined_files_evaluation", True):
            print("Legacy HPO: combined scope cannot be proven; skipping optimized mode")
            return None
        hyperparams_path, matching_rows, source_method = read_legacy_rows(csv_path, config, filter_matching_hyperparams)
        if not matching_rows:
            return None
        print(f"WARNING: explicitly opted-in legacy HPO from {hyperparams_path}; source={source_method}; ordered features, split and provenance are unverified")
        base_filename = os.path.basename(csv_path)

        results = {}  # Initialize dictionary to hold parsed results per model
        for row in matching_rows:  # Iterate over each matching legacy row
            try:  # Try to parse each row
                model = row.get("model") or row.get("Model")  # Try common column names for model identifier
                if not model:  # If model identifier is missing
                    continue  # Skip invalid rows

                best_params_raw = (
                    row.get("best_params") or row.get("best_params_json") or row.get("best_params_str")
                )  # Try common column names for best_params
                best_params = None  # Default if parsing fails or value missing
                if isinstance(best_params_raw, str) and best_params_raw.strip():  # If best_params_raw is a non-empty string
                    try:  # Try to parse best_params as JSON first
                        best_params = json.loads(best_params_raw)  # Parse JSON string if possible
                    except Exception:  # If JSON parsing fails, try ast.literal_eval as a fallback
                        try:  # Try to parse using ast.literal_eval
                            best_params = ast.literal_eval(best_params_raw)  # Safely evaluate string to Python literal
                        except Exception:  # If both parsing attempts fail
                            best_params = None  # Leave as None if parsing fails

                optimization_runtime_seconds = selected_row_runtime_seconds(pd.Series(row), ["elapsed_time_s"])  # Resolve HP optimization timing from the same matched row.
                if optimization_runtime_seconds is None:  # Warn when the matched HP row has no trusted timing field.
                    print(f"{BackgroundColors.YELLOW}Warning: Hyperparameter optimization time unavailable for {BackgroundColors.CYAN}{model}{BackgroundColors.YELLOW} in {BackgroundColors.CYAN}{hyperparams_path}{BackgroundColors.YELLOW}; leaving stacking timing empty.{Style.RESET_ALL}")  # Report unavailable HP timing without fabricating a value.
                else:  # Persist exact matched-row HP timing for result construction.
                    store_runtime_phase_value(config, "hyperparameter_optimization_runtime_s_by_model", str(model), optimization_runtime_seconds)  # Store HP timing under artifact model name.

                results[str(model)] = {"best_params": best_params, "elapsed_time_s": optimization_runtime_seconds,
                                       "source_feature_set": source_method,
                                       "source_row_sha256": hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
                                       "experiment_id": None, "source_artifact": str(hyperparams_path)}
            except Exception:  # Catch any unexpected errors during row parsing
                continue  # Skip problematic rows silently

        verbose_output(
            f"{BackgroundColors.GREEN}Loaded {BackgroundColors.CYAN}{len(results)}{BackgroundColors.GREEN} hyperparameter optimization results for {BackgroundColors.CYAN}{base_filename}{BackgroundColors.GREEN} from: {BackgroundColors.CYAN}{hyperparams_path}{Style.RESET_ALL}",
            config=config
        )
        return results  # Return the normalized results mapping
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def normalize(name):
    """
    Normalize a model name by removing non-alphanumeric characters and converting to lowercase.
    
    :param name: The model name to normalize.
    :return: Normalized model name string.
    """
    
    return "".join(
        [c.lower() for c in str(name) if c.isalnum()]
    )  # Normalize model name by removing non-alphanumeric characters and converting to lowercase


def apply_hyperparameters_to_models(hyperparams_map, models_map, config=None):
    """
    Apply hyperparameter mappings to instantiated models.

    This function attempts to match keys from the hyperparameter mapping
    to the model names in the provided models dictionary. Matching is
    attempted in the following order: exact match, case-insensitive
    match, and normalized (alphanumeric-only) match. When a matching
    entry is found and the corresponding value is a valid dictionary of
    hyperparameters, they are applied to the estimator using set_params.
    Errors during matching or parameter application are handled
    gracefully and reported via verbose_output.

    :param hyperparams_map: Mapping of model name -> hyperparameter dict
    :param models_map: Mapping of model name -> instantiated estimator
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Updated models_map with applied hyperparameters where possible
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Starting to apply hyperparameters to models...{Style.RESET_ALL}",
            config=config
        )  # Inform user that application is starting

        if not hyperparams_map:  # Nothing to apply
            return models_map  # Return models unchanged

        hp_keys = list(hyperparams_map.keys())  # List of provided model names
        hp_normalized = {k: normalize(k) for k in hp_keys}  # Normalized lookup for matching

        for model_name, model in models_map.items():  # Iterate over each instantiated model
            try:  # Try to match hyperparameters to this model
                params = None  # Default if not found

                if model_name in hyperparams_map:  # Attempt exact match
                    params = hyperparams_map[model_name]  # Exact match found
                else:  # Try case-insensitive and normalized matches
                    lower_matches = [k for k in hp_keys if k.lower() == model_name.lower()]  # Case-insensitive match
                    if lower_matches:  # If case-insensitive match found
                        params = hyperparams_map[lower_matches[0]]  # Use the matched parameters
                    else:  # Try normalized match
                        norm = normalize(model_name)  # Compute normalized name
                        norm_matches = [k for k, nk in hp_normalized.items() if nk == norm]  # Normalized match
                        if norm_matches:  # If normalized match found
                            params = hyperparams_map[norm_matches[0]]  # Use the matched parameters

                if params is None:  # No parameters for this model
                    continue  # Skip to next model

                if isinstance(params, str):  # Parameters stored as string
                    try:  # Try JSON decode
                        params = json.loads(params)  # Parse JSON if possible
                    except Exception:  # Fallback to literal evaluation
                        try:  # Try to parse using ast.literal_eval
                            params = ast.literal_eval(params)  # Safely evaluate string to Python literal
                        except Exception:  # If both parsing attempts fail
                            params = None  # Leave as None if parsing fails

                if not isinstance(params, dict):  # Ensure parameters are valid dictionary
                    verbose_output(
                        f"{BackgroundColors.YELLOW}Warning: Parsed hyperparameters for {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW} are not a dict. Skipping.{Style.RESET_ALL}",
                        config=config
                    )
                    continue  # Skip invalid parameter entries

                try:  # Try applying parameters
                    guarded_n_jobs = config.get("evaluation", {}).get("n_jobs", 1)  # Read the currently effective n_jobs to preserve any resource guard overrides
                    if guarded_n_jobs == 1 and "n_jobs" in params:  # Prevent hyperparameter CSV from overriding the resource guard n_jobs=1 setting
                        params = {k: v for k, v in params.items() if k != "n_jobs"}  # Strip n_jobs from params to preserve the RAM-based safety limit
                        verbose_output(
                            f"{BackgroundColors.YELLOW}[RESOURCE GUARD] Stripped n_jobs from hyperparameters for {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW} to preserve n_jobs=1 safety limit.{Style.RESET_ALL}",
                            config=config
                        )  # Inform operator that n_jobs was removed from hyperparameters for OOM safety
                    model.set_params(**params)  # Apply parameters to estimator
                    verbose_output(
                        f"{BackgroundColors.GREEN}Applied hyperparameters to {BackgroundColors.CYAN}{model_name}{Style.RESET_ALL}",
                        config=config
                    )  # Inform success
                except Exception as e:  # If applying fails
                    print(
                        f"{BackgroundColors.YELLOW}Failed to apply hyperparameters to {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW}: {e}{Style.RESET_ALL}"
                    )  # Warn user
            except Exception:  # Catch any unexpected errors for this model
                continue  # Skip problematic entries silently

        return models_map  # Return updated model mapping
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def resolve_hyperparameters_for_model(model_name: str, hyperparams_map: dict) -> Optional[dict]:
    """
    Resolve optimized parameters for one classifier.

    :param model_name: Configured classifier name.
    :param hyperparams_map: Mapping of artifact classifier names to parameter dictionaries.
    :return: Parameter dictionary for the classifier, or None when unavailable.
    """

    if not hyperparams_map:  # Return no optimized parameters when the artifact mapping is empty.
        return None  # Return no optimized parameters.

    params = hyperparams_map.get(model_name, None)  # Prefer exact classifier-name matches from the artifact.
    if params is None:  # Try case-insensitive matching when an exact key is unavailable.
        lower_matches = [key for key in hyperparams_map.keys() if str(key).lower() == model_name.lower()]  # Build case-insensitive candidate keys.
        params = hyperparams_map[lower_matches[0]] if lower_matches else None  # Use the first case-insensitive match when present.

    if params is None:  # Try normalized matching when case-insensitive matching is unavailable.
        normalized_model_name = normalize(model_name)  # Normalize the configured classifier name.
        normalized_matches = [key for key in hyperparams_map.keys() if normalize(key) == normalized_model_name]  # Build normalized candidate keys.
        params = hyperparams_map[normalized_matches[0]] if normalized_matches else None  # Use the first normalized match when present.

    if isinstance(params, str):  # Decode serialized parameter dictionaries from CSV artifacts.
        try:  # Prefer JSON for exported artifact payloads.
            params = json.loads(params)  # Decode JSON parameters.
        except Exception:  # Fall back to Python literal parsing for legacy payloads.
            try:  # Parse legacy literal dictionaries safely.
                params = ast.literal_eval(params)  # Decode Python-literal parameters.
            except Exception:  # Treat undecodable payloads as unavailable.
                params = None  # Normalize invalid serialized parameters.

    if not isinstance(params, dict):  # Reject missing or invalid parameter payloads.
        return None  # Return no optimized parameters for this classifier.

    return dict(params)  # Return a defensive copy of the optimized parameters.


def build_optimized_hyperparameter_models(file_path: str, config: Optional[dict]) -> Tuple[dict, dict]:
    """
    Build optimized models for classifiers with valid artifacts.

    :param file_path: Dataset file path used to locate the hyperparameter artifact.
    :param config: Configuration dictionary, or None to use the global configuration.
    :return: Tuple of optimized model mapping and applied parameter mapping.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = CONFIG  # Assign the global configuration reference.

    optimized_models = {}  # Accumulate classifiers with valid optimized parameters.
    config.setdefault("stacking", {})["legacy_hpo_sources"] = {}
    optimized_params = {}  # Accumulate applied parameter dictionaries by classifier.
    active_models = get_models(config=config)  # Resolve enabled classifiers through the existing filtering logic.
    hp_results_raw = extract_hyperparameter_optimization_results(file_path, config=config)  # Load matching hyperparameter artifact rows for this context.

    if not hp_results_raw:  # Warn when no artifact data exists for the requested optimized branch.
        print(f"{BackgroundColors.YELLOW}[WARNING] Optimized hyperparameter branch skipped for {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW}: no matching artifact rows were found.{Style.RESET_ALL}")  # Report missing optimized artifact rows.
        return optimized_models, optimized_params  # Return empty optimized mappings.

    hp_params_map = {key: (value.get("best_params") if isinstance(value, dict) else value) for key, value in hp_results_raw.items()}  # Extract best parameter payloads by artifact classifier name.

    for model_name, model in active_models.items():  # Iterate active classifiers in configured order.
        params = resolve_hyperparameters_for_model(model_name, hp_params_map)  # Resolve valid parameters for this exact classifier.
        if params is None:  # Skip optimized mode for classifiers without valid parameters.
            print(f"{BackgroundColors.YELLOW}[WARNING] Optimized hyperparameter branch skipped for {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW}: no valid matching optimized-parameter artifact exists for {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}")  # Report classifier-specific skip reason.
            continue  # Continue with the next classifier.

        guarded_n_jobs = config.get("evaluation", {}).get("n_jobs", 1)  # Read the effective n_jobs resource setting.
        if guarded_n_jobs == 1 and "n_jobs" in params:  # Preserve resource guard when optimized artifacts include n_jobs.
            params = {key: value for key, value in params.items() if key != "n_jobs"}  # Remove n_jobs from optimized parameters.
            print(f"{BackgroundColors.YELLOW}[RESOURCE GUARD] Stripped n_jobs from optimized hyperparameters for {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW} to preserve n_jobs=1 safety limit.{Style.RESET_ALL}")  # Report resource-guard parameter removal.
        if "random_state" in params:  # Vary only optimized estimators that already expose random_state.
            params["random_state"] = derive_experiment_run_seed(int(params["random_state"]), get_current_experiment_run(config))  # Apply the deterministic run-specific seed.

        try:  # Apply the optimized parameters to the classifier instance.
            model.set_params(**params)  # Apply optimized parameters.
        except Exception as e:  # Skip this optimized classifier when parameters are incompatible.
            print(f"{BackgroundColors.YELLOW}[WARNING] Optimized hyperparameter branch skipped for {BackgroundColors.CYAN}{model_name}{BackgroundColors.YELLOW}: parameters could not be applied ({e}).{Style.RESET_ALL}")  # Report incompatible optimized parameters.
            continue  # Continue with the next classifier.

        optimized_models[model_name] = model  # Store the optimized classifier instance.
        optimized_params[model_name] = params  # Store the applied optimized parameters.
        raw = next((value for key, value in hp_results_raw.items() if normalize(key) == normalize(model_name)), None)
        if isinstance(raw, dict) and raw.get("source_feature_set"):
            config["stacking"]["legacy_hpo_sources"][model_name] = {key: value for key, value in raw.items() if key != "best_params"}

    if not optimized_models:  # Warn when every optimized classifier branch was rejected.
        print(f"{BackgroundColors.YELLOW}[WARNING] Optimized hyperparameter branch skipped for {BackgroundColors.CYAN}{file_path}{BackgroundColors.YELLOW}: no enabled classifier had valid applicable optimized parameters.{Style.RESET_ALL}")  # Report that optimized mode is unavailable.

    return optimized_models, optimized_params  # Return only classifiers with verified optimized parameters.


def hpo_compatible_pca(n_components, config=None):
    if (config or {}).get("stacking", {}).get("hpo_context"):
        return PCA(n_components=n_components, svd_solver="full", random_state=42)
    return PCA(n_components=n_components)


def build_stacking_pca_cache_context(file_path: str, source_files: List[str], feature_names: List[Any], X_train_scaled: Any, X_test_scaled: Any, scaler: Any, n_components: int, evaluation_identity: dict, config: Optional[dict] = None) -> dict:  # Build deterministic provenance for one fitted stacking PCA transformer.
    """
    Build deterministic provenance for one fitted stacking PCA transformer.

    :param file_path: Dataset file or directory identity used by stacking.
    :param source_files: Ordered source file paths used to build the evaluated dataset.
    :param feature_names: Ordered numeric input feature names before PCA.
    :param X_train_scaled: Scaled training matrix used to fit PCA.
    :param X_test_scaled: Scaled testing matrix transformed by PCA.
    :param scaler: Fitted scaler that produced the scaled matrices.
    :param n_components: Effective PCA component count.
    :param evaluation_identity: Split and experiment identity metadata.
    :return: JSON-compatible provenance dictionary used for cache identity and validation.
    """

    if not source_files:  # Require exact source-file provenance before cache reuse can be enabled.
        raise ValueError("PCA cache provenance requires an ordered non-empty source file list")  # Reject incomplete dataset provenance.
    normalized_features = [str(feature) for feature in feature_names]  # Normalize ordered feature names for deterministic comparison.
    if len(normalized_features) != int(X_train_scaled.shape[1]):  # Require feature metadata to describe every PCA input column.
        raise ValueError(f"PCA cache feature metadata has {len(normalized_features)} names for {X_train_scaled.shape[1]} columns")  # Reject ambiguous feature order.

    source_metadata = []  # Accumulate ordered source-file filesystem metadata.
    for source_index, source_file in enumerate(source_files):  # Preserve source order because combined row order affects the split and fitted PCA state.
        source_path = Path(str(source_file)).expanduser().resolve()  # Resolve one source path without changing its identity.
        if not source_path.is_file():  # Require every provenance source to exist as a regular file.
            raise FileNotFoundError(f"PCA cache source file is unavailable: {source_path}")  # Reject incomplete source provenance.
        source_stat = source_path.stat()  # Read stable filesystem metadata for compatibility validation.
        source_metadata.append({"index": source_index, "path": str(source_path), "size": int(source_stat.st_size), "mtime_ns": int(source_stat.st_mtime_ns)})  # Store ordered path, size, and nanosecond modification time.

    scaler_state = {  # Capture fitted scaling state without serializing a duplicate scaler artifact.
        "mean_": getattr(scaler, "mean_", None),  # Store the fitted per-feature means.
        "scale_": getattr(scaler, "scale_", None),  # Store the fitted per-feature scaling factors.
        "var_": getattr(scaler, "var_", None),  # Store the fitted per-feature variances.
        "n_samples_seen_": getattr(scaler, "n_samples_seen_", None),  # Store the scaler fitting sample count.
    }  # Complete the fitted scaler-state payload.
    normalized_scaler_state = normalize_metadata_for_json(scaler_state)  # Normalize fitted scaler arrays for deterministic hashing.
    scaler_state_digest = hashlib.sha256(json.dumps(normalized_scaler_state, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()  # Fingerprint the fitted scaler state used before PCA.
    expected_pca = hpo_compatible_pca(int(n_components), config)  # Build the exact unfitted PCA configuration expected by this flow.
    sklearn_module = sys.modules.get("sklearn")  # Resolve the already imported scikit-learn package metadata.
    dataset_path = str(Path(str(file_path)).expanduser().resolve())  # Resolve the evaluated dataset identity to an absolute path.

    cache_context = {  # Assemble the complete compatibility identity without creation-time fields.
        "artifact_type": "stacking_fitted_pca_transformer",  # Identify the artifact as a stacking-fitted PCA transformer.
        "schema_version": 1,  # Identify the supported metadata schema.
        "dataset_path": dataset_path,  # Store the resolved stacking dataset identity.
        "source_files": source_metadata,  # Store ordered source-file provenance.
        "feature_names": normalized_features,  # Store exact pre-PCA feature order.
        "feature_count": int(X_train_scaled.shape[1]),  # Store pre-PCA input dimensionality.
        "n_components": int(n_components),  # Store effective PCA output dimensionality.
        "train_sample_count": int(X_train_scaled.shape[0]),  # Store the PCA fitting sample count.
        "test_sample_count": int(X_test_scaled.shape[0]),  # Store the transformed test sample count.
        "train_dtype": str(np.asarray(X_train_scaled).dtype),  # Store training matrix numeric representation.
        "test_dtype": str(np.asarray(X_test_scaled).dtype),  # Store testing matrix numeric representation.
        "scaling_method": f"{scaler.__class__.__module__}.{scaler.__class__.__name__}",  # Store the fitted scaler class identity.
        "scaler_params": normalize_metadata_for_json(scaler.get_params(deep=False) if hasattr(scaler, "get_params") else {}),  # Store scaler constructor semantics.
        "scaler_state_digest": scaler_state_digest,  # Store the fitted scaler-state fingerprint.
        "split_identity": normalize_metadata_for_json(evaluation_identity),  # Store split and data-variant semantics.
        "random_state": int(evaluation_identity.get("random_state", 42)),  # Store the split random seed explicitly.
        "pca_class": f"{PCA.__module__}.{PCA.__name__}",  # Store the expected transformer class identity.
        "pca_params": normalize_metadata_for_json(expected_pca.get_params(deep=False)),  # Store exact PCA constructor semantics.
        "sklearn_version": str(getattr(sklearn_module, "__version__", "unknown")),  # Store the scikit-learn compatibility version.
        "numpy_version": str(np.__version__),  # Store the NumPy compatibility version.
    }  # Complete the deterministic PCA cache context.

    return cache_context  # Return the complete deterministic compatibility context.


def resolve_stacking_pca_artifact_paths(file_path: str, cache_context: dict, config: dict) -> dict:  # Resolve dataset-local fitted PCA artifact paths using the stacking model convention.
    """
    Resolve dataset-local fitted PCA artifact paths using the stacking model convention.

    :param file_path: Dataset file or directory identity used by stacking.
    :param cache_context: Deterministic PCA compatibility context.
    :param config: Runtime configuration dictionary.
    :return: Dictionary containing stacking, model, metadata, transformer, and legacy paths.
    """

    dataset_root = resolve_dataset_root_path(str(file_path))  # Resolve the dataset-local root that owns the Stacking directory.
    dataset_identity = resolve_canonical_dataset_identity(str(dataset_root), True)  # Build the same canonical directory identity used by stacking artifacts.
    dataset_slug = build_filename_safe_dataset_identity(dataset_identity)  # Generate the existing dataset slug convention.
    stacking_directory = Path(get_stacking_output_dir(str(file_path), config)).resolve()  # Resolve the dataset-local Stacking directory.
    models_directory = (stacking_directory / "Models" / dataset_slug).resolve()  # Resolve the dataset-specific fitted model directory.
    cache_identity = hashlib.sha256(json.dumps(cache_context, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()  # Derive a stable identity that separates data variants and split contexts.
    artifact_slug = f"{int(cache_context['n_components'])}_components_{cache_identity[:12]}"  # Build a short stable PCA feature slug for coexistence across compatible variants.
    artifact_base = f"PCA Transformer__PCA Components__{artifact_slug}__"  # Match the existing model, feature-set, and feature-slug delimiter convention.
    metadata_path = (models_directory / f"{artifact_base}_meta.json").resolve()  # Build the companion provenance metadata path.
    transformer_path = (models_directory / f"{artifact_base}_transformer.joblib").resolve()  # Build the fitted PCA transformer joblib path.
    legacy_path = (dataset_root / "Cache" / f"PCA_{int(cache_context['n_components'])}_components.pkl").resolve()  # Resolve the rejected legacy bare pickle path for explicit diagnostics.
    shared_legacy_path = (dataset_root.parent / "Cache" / f"PCA_{int(cache_context['n_components'])}_components.pkl").resolve()  # Resolve the historical parent-shared bare pickle path for rejection diagnostics.
    legacy_paths = [str(legacy_path)]  # Start with the corrected dataset-local legacy location.
    if shared_legacy_path != legacy_path:  # Avoid duplicate diagnostics when both legacy path forms resolve identically.
        legacy_paths.append(str(shared_legacy_path))  # Include the historical shared-parent location without treating it as reusable.
    validate_output_path(str(stacking_directory), str(models_directory))  # Verify the model directory remains inside the dataset-local Stacking root.
    validate_output_path(str(stacking_directory), str(metadata_path))  # Verify the metadata path remains inside the dataset-local Stacking root.
    validate_output_path(str(stacking_directory), str(transformer_path))  # Verify the transformer path remains inside the dataset-local Stacking root.

    artifact_paths = {  # Assemble resolved dataset-local artifact paths and identities.
        "stacking_directory": str(stacking_directory),  # Store the dataset-specific Stacking directory.
        "models_directory": str(models_directory),  # Store the dataset-slug model directory.
        "dataset_slug": dataset_slug,  # Store the existing filename-safe dataset identity.
        "cache_identity": cache_identity,  # Store the complete deterministic cache fingerprint.
        "metadata_path": str(metadata_path),  # Store the companion metadata path.
        "transformer_path": str(transformer_path),  # Store the fitted transformer joblib path.
        "legacy_path": str(legacy_path),  # Store the rejected bare pickle path for diagnostics.
        "legacy_paths": legacy_paths,  # Store every known bare pickle location for explicit rejection diagnostics.
    }  # Complete the artifact-path payload.

    return artifact_paths  # Return all resolved artifact paths and identity fields.


def calculate_file_sha256(file_path: str) -> str:  # Calculate a streaming SHA-256 digest for one artifact file.
    """
    Calculate a streaming SHA-256 digest for one artifact file.

    :param file_path: Artifact file path to digest.
    :return: Lowercase SHA-256 hexadecimal digest.
    """

    digest = hashlib.sha256()  # Initialize the artifact integrity digest.
    with open(file_path, "rb") as file_obj:  # Open the artifact for bounded streaming reads.
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):  # Read one MiB chunks without loading the whole artifact into memory.
            digest.update(chunk)  # Add the current artifact bytes to the digest.
    return digest.hexdigest()  # Return the completed artifact digest.


def write_stacking_pca_artifact_atomically(value: Any, destination_path: str, artifact_format: str) -> None:  # Write one PCA cache artifact through a same-directory atomic replacement.
    """
    Write one PCA cache artifact through a same-directory atomic replacement.

    :param value: Python object or metadata dictionary to persist.
    :param destination_path: Final artifact path.
    :param artifact_format: Serialization format, either joblib or json.
    :return: None.
    """

    destination = Path(destination_path)  # Normalize the final artifact path.
    destination.parent.mkdir(parents=True, exist_ok=True)  # Create the dataset-specific model directory before writing.
    temporary_fd, temporary_path = tempfile.mkstemp(dir=str(destination.parent), prefix=f".{destination.name}.", suffix=".tmp")  # Allocate the temporary file beside the final artifact.
    os.close(temporary_fd)  # Close the raw descriptor before opening it through the selected serializer.
    try:  # Ensure temporary files are removed after success or failure.
        if artifact_format == "joblib":  # Serialize fitted estimators with the existing joblib dependency.
            if isinstance(value, dict) and is_disk_forest(value.get("model")):
                write_disk_forest_bundle(value, temporary_path)
                with open(temporary_path, "rb+") as file_obj:
                    os.fsync(file_obj.fileno())
            else:
                with open(temporary_path, "wb") as file_obj:  # Open the temporary artifact for binary serialization.
                    dump(value, file_obj, compress=3)  # Serialize the fitted artifact with lossless Joblib compression.
                    file_obj.flush()  # Flush Python buffers before publishing the artifact.
                    os.fsync(file_obj.fileno())  # Flush artifact bytes to the filesystem before replacement.
        elif artifact_format == "json":  # Serialize provenance metadata as readable JSON.
            with open(temporary_path, "w", encoding="utf-8") as file_obj:  # Open the temporary metadata file with explicit encoding.
                json.dump(value, file_obj, indent=2, sort_keys=True, allow_nan=False)  # Serialize deterministic standards-compliant metadata.
                file_obj.flush()  # Flush Python buffers before publishing the metadata.
                os.fsync(file_obj.fileno())  # Flush metadata bytes to the filesystem before replacement.
        else:  # Reject unknown serialization formats.
            raise ValueError(f"Unsupported PCA artifact format: {artifact_format}")  # Prevent ambiguous artifact writes.
        os.replace(temporary_path, destination)  # Atomically publish the completed artifact in the same directory.
    finally:  # Remove only an unpublished temporary file.
        if os.path.exists(temporary_path):  # Verify whether a temporary artifact remains after replacement or failure.
            os.unlink(temporary_path)  # Remove the incomplete temporary artifact.


def acquire_stacking_artifact_lock(lock_path: str, exclusive: bool) -> Any:
    """
    Acquire a process-safe lock for one dataset's stacking model artifacts.

    :param lock_path: Dataset-local lock file path.
    :param exclusive: Whether the caller will write or delete artifacts.
    :return: Open lock file that releases the lock when closed.
    """

    lock_file = None  # Track the file so acquisition failures do not leak a descriptor
    try:
        Path(lock_path).parent.mkdir(parents=True, exist_ok=True)  # Ensure the existing model directory is available
        lock_file = open(lock_path, "a+", encoding="utf-8")  # Open the persistent coordination file without truncation
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)  # Serialize writers while allowing concurrent complete loads
        return lock_file  # Keep the descriptor open for the caller's critical section
    except Exception:
        if lock_file is not None:  # Close a descriptor when lock acquisition fails
            lock_file.close()  # Release any partially acquired lock
        raise


def validate_stacking_pca_cache_metadata(metadata: Any, expected_context: dict, artifact_paths: dict) -> Optional[str]:  # Validate provenance metadata before any transformer deserialization.
    """
    Validate provenance metadata before any transformer deserialization.

    :param metadata: Parsed PCA cache metadata payload.
    :param expected_context: Current deterministic PCA compatibility context.
    :param artifact_paths: Current expected artifact paths and cache identity.
    :return: Rejection reason string, or None when metadata is compatible.
    """

    if not isinstance(metadata, dict):  # Require a JSON object as the metadata root.
        return "metadata root is not a JSON object"  # Reject malformed metadata roots.
    for field_name, expected_value in expected_context.items():  # Compare every deterministic provenance field before loading joblib content.
        if metadata.get(field_name) != expected_value:  # Reject the first incompatible provenance field with an exact reason.
            return f"metadata field '{field_name}' does not match the current PCA input context"  # Report the incompatible field without deserializing the transformer.
    if metadata.get("cache_identity") != artifact_paths.get("cache_identity"):  # Require metadata to identify the exact artifact filename variant.
        return "cache_identity does not match the expected artifact identity"  # Reject metadata copied between cache variants.
    if metadata.get("stacking_directory") != artifact_paths.get("stacking_directory"):  # Require the recorded Stacking directory to match the current dataset root.
        return "stacking_directory does not match the current dataset artifact root"  # Reject relocated or cross-dataset metadata.
    if metadata.get("models_directory") != artifact_paths.get("models_directory"):  # Require the recorded dataset model directory to match.
        return "models_directory does not match the current dataset slug directory"  # Reject metadata from another dataset slug.
    if metadata.get("transformer_artifact") != os.path.basename(str(artifact_paths.get("transformer_path"))):  # Require the referenced joblib filename to match the expected path.
        return "transformer_artifact does not match the expected joblib filename"  # Reject filename substitution before deserialization.
    if metadata.get("scaler_artifact", "missing") is not None:  # The current PCA flow must use the freshly fitted pre-PCA scaler rather than a duplicate scaler artifact.
        return "scaler_artifact must be null for the current pre-scaled PCA flow"  # Reject incompatible scaling artifact semantics.
    transformer_sha256 = metadata.get("transformer_sha256")  # Read the expected transformer integrity digest.
    if not isinstance(transformer_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", transformer_sha256) is None:  # Require a valid lowercase SHA-256 value.
        return "transformer_sha256 is missing or invalid"  # Reject metadata without usable artifact integrity data.
    if not isinstance(metadata.get("transformer_size_bytes"), int) or metadata.get("transformer_size_bytes", 0) <= 0:  # Require a positive serialized artifact size.
        return "transformer_size_bytes is missing or invalid"  # Reject incomplete artifact metadata.
    if not isinstance(metadata.get("created_at"), str) or not metadata.get("created_at"):  # Require a creation timestamp for provenance.
        return "created_at is missing or invalid"  # Reject incomplete provenance metadata.
    if "fitted_svd_solver" not in metadata:  # Require the fitted PCA solver selected by scikit-learn.
        return "fitted_svd_solver is missing"  # Reject metadata without fitted solver provenance.
    return None  # Accept metadata only after every compatibility requirement passes.


def validate_loaded_stacking_pca_transformer(transformer: Any, expected_context: dict, metadata: dict) -> Optional[str]:  # Validate the deserialized fitted PCA object against current provenance.
    """
    Validate the deserialized fitted PCA object against current provenance.

    :param transformer: Deserialized fitted PCA object.
    :param expected_context: Current deterministic PCA compatibility context.
    :param metadata: Validated cache metadata payload.
    :return: Rejection reason string, or None when the transformer is compatible.
    """

    if not isinstance(transformer, PCA):  # Require the exact estimator family used by the stacking PCA flow.
        return f"loaded object type is {type(transformer).__name__}, expected PCA"  # Reject unrelated joblib content.
    if normalize_metadata_for_json(transformer.get_params(deep=False)) != expected_context.get("pca_params"):  # Require constructor parameters to match current PCA semantics.
        return "loaded PCA parameters do not match the current PCA configuration"  # Reject parameter drift.
    if int(getattr(transformer, "n_components_", -1)) != int(expected_context.get("n_components", -1)):  # Require the fitted output dimensionality to match.
        return "loaded PCA fitted component count does not match"  # Reject fitted dimensionality drift.
    if int(getattr(transformer, "n_features_in_", -1)) != int(expected_context.get("feature_count", -1)):  # Require the fitted input width to match ordered feature provenance.
        return "loaded PCA input feature count does not match"  # Reject fitted input-width drift.
    components = getattr(transformer, "components_", None)  # Read the fitted component matrix for structural validation.
    expected_shape = (int(expected_context.get("n_components", -1)), int(expected_context.get("feature_count", -1)))  # Build the required component matrix shape.
    if not isinstance(components, np.ndarray) or components.shape != expected_shape:  # Require a complete fitted component matrix.
        return f"loaded PCA component matrix shape does not match {expected_shape}"  # Reject incomplete or malformed fitted state.
    if metadata.get("fitted_svd_solver") != getattr(transformer, "_fit_svd_solver", None):  # Require the serialized fitted solver to match metadata.
        return "loaded PCA fitted solver does not match metadata"  # Reject inconsistent fitted-state provenance.
    return None  # Accept the loaded transformer only after structural validation passes.


def load_stacking_pca_cache(expected_context: dict, artifact_paths: dict, config: Optional[dict] = None) -> Optional[PCA]:  # Load a fitted PCA transformer only after strict metadata and integrity validation.
    """Delegate to :func:`model_artifacts.load_stacking_pca_cache` with the active runtime."""
    return model_artifacts.load_stacking_pca_cache(
        expected_context, artifact_paths, config, _runtime=sys.modules[__name__],
    )


def save_stacking_pca_cache(transformer: PCA, cache_context: dict, artifact_paths: dict, config: Optional[dict] = None) -> bool:  # Atomically save a fitted PCA transformer and companion provenance metadata.
    """Delegate to :func:`model_artifacts.save_stacking_pca_cache` with the active runtime."""
    return model_artifacts.save_stacking_pca_cache(
        transformer, cache_context, artifact_paths, config, _runtime=sys.modules[__name__],
    )


def apply_pca_transformation(X_train_scaled, X_test_scaled, pca_n_components, file_path=None, config=None, feature_names=None, scaler=None, source_files=None, cache_context=None, fit_row_count=None):  # Apply or safely reuse the fitted PCA transformation for one evaluation split.
    """Delegate to :func:`preprocessing_pipeline.apply_pca_transformation` with the active runtime."""
    return preprocessing_pipeline.apply_pca_transformation(
        X_train_scaled, X_test_scaled, pca_n_components, file_path, config, feature_names, scaler,
        source_files, cache_context, fit_row_count, _runtime=sys.modules[__name__],
    )


def get_feature_subset(X_scaled, features, feature_names):
    """
    Returns a subset of features from the scaled feature set based on the provided feature names.
    Also returns the actual feature names that were successfully selected.

    :param X_scaled: Scaled features (numpy array).
    :param features: List of feature names to select.
    :param feature_names: List of all feature names corresponding to columns in X_scaled.
    :return: Tuple of (subset array, list of actual selected feature names)
    """
    
    try:
        return feature_sets.get_feature_subset(X_scaled, features, feature_names, np=np)
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def build_array_memory_metadata(prefix: str, array: Any) -> dict:
    """
    Build compact memory/layout metadata for a feature matrix.

    :param prefix: Prefix for emitted metadata keys.
    :param array: Array-like object to inspect.
    :return: Dictionary containing shape, dtype, bytes, and layout flags.
    """

    metadata: dict[str, Any] = {}  # Accumulate JSON-safe metadata fields
    try:
        arr = np.asarray(array)  # Normalize array-like objects without requesting a copy
        metadata[f"{prefix}_array_type"] = type(array).__name__  # Store original container type
        metadata[f"{prefix}_shape"] = list(arr.shape)  # Store matrix shape
        metadata[f"{prefix}_dtype"] = str(arr.dtype)  # Store dtype string
        metadata[f"{prefix}_nbytes"] = int(arr.nbytes)  # Store exact byte count
        metadata[f"{prefix}_nbytes_gb"] = round(arr.nbytes / (1024 ** 3), 4)  # Store byte count in GiB
        metadata[f"{prefix}_c_contiguous"] = bool(arr.flags.c_contiguous)  # Store C-contiguous flag
        metadata[f"{prefix}_f_contiguous"] = bool(arr.flags.f_contiguous)  # Store F-contiguous flag
        metadata[f"{prefix}_writeable"] = bool(arr.flags.writeable)  # Store writeability flag
        metadata[f"{prefix}_base_type"] = type(arr.base).__name__ if arr.base is not None else None  # Store base owner type when present
    except Exception as exc:  # Keep diagnostics best-effort
        metadata[f"{prefix}_metadata_error"] = str(exc)  # Report metadata failure without interrupting training
    return metadata  # Return compact array metadata


def get_array_nbytes(array: Any) -> int:
    """
    Return the byte footprint of an array-like object.

    :param array: Array-like object to inspect.
    :return: Number of bytes occupied by the array data buffer, or zero when unavailable.
    """

    try:
        return int(np.asarray(array).nbytes)  # Return NumPy-reported data bytes without requesting a copy
    except Exception:
        return 0  # Treat unknown objects as zero-byte for spill threshold decisions


def resolve_feature_source_spill_base_directory(file: str, config: Optional[dict] = None) -> Path:
    """
    Resolve the base directory used for temporary feature-source memmap files.

    :param file: Dataset file or directory identity for output-root resolution.
    :param config: Runtime configuration dictionary.
    :return: Existing base directory for temporary spill subdirectories.
    """

    if config is None:  # Use global configuration when no explicit configuration is supplied
        config = CONFIG  # Assign global configuration
    memory_cfg = config.get("stacking", {}).get("memory_management", {})  # Read memory management settings
    configured_directory = memory_cfg.get("spill_directory", None)  # Read optional explicit spill directory
    if configured_directory:  # If operator configured a spill directory
        base_directory = Path(str(configured_directory)).expanduser()  # Resolve configured directory path
    else:  # Use the dataset's stacking output area by default
        base_directory = Path(get_stacking_output_dir(str(file), config)) / "Array_Cache"  # Build dataset-local temporary array cache directory
    base_directory.mkdir(parents=True, exist_ok=True)  # Ensure base directory exists
    cleanup_stale_feature_source_directories(base_directory, config=config)  # Remove only ownership-proven leftovers from terminated local processes
    return base_directory  # Return base directory path


def cleanup_stale_feature_source_directories(base_directory: Path, config: Optional[dict] = None) -> None:
    """
    Remove ownership-marked feature-source directories whose creating process is no longer active.

    :param base_directory: Array_Cache directory to inspect.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    host_identity = hashlib.sha256(platform.node().encode("utf-8")).hexdigest()[:12]  # Identify only directories created on this host
    owned_name_pattern = re.compile(r"^FeatureSource_([0-9a-f]{12})_([0-9]+)_([0-9]+)_[a-z0-9_]+$")  # Match only the ownership-bearing directory format
    try:
        candidates = list(base_directory.iterdir())  # Snapshot candidates so individual removals do not disturb iteration
    except Exception as exc:
        print(f"{BackgroundColors.YELLOW}[WARNING] Failed to inspect stale feature-source directories at {base_directory}: {exc}{Style.RESET_ALL}")  # Log inspection failure without stopping evaluation
        return
    for candidate in candidates:  # Inspect only direct children of Array_Cache
        match = owned_name_pattern.fullmatch(candidate.name)  # Reject legacy and unrelated names conservatively
        if match is None or match.group(1) != host_identity or candidate.is_symlink() or not candidate.is_dir():
            continue  # Preserve directories without exact local ownership proof
        owner_pid = int(match.group(2))  # Read the creator PID from the directory name
        owner_create_time = int(match.group(3))  # Read the creator process birth time to detect PID reuse
        try:
            process_is_active = int(psutil.Process(owner_pid).create_time() * 1000000) == owner_create_time  # Prove the exact owner process is still active
        except psutil.NoSuchProcess:
            process_is_active = False  # A missing exact owner proves the directory is stale
        except (psutil.AccessDenied, psutil.ZombieProcess):
            process_is_active = True  # Preserve candidates when owner status cannot be proven safely
        if process_is_active:
            continue  # Never delete an active directory owned by this or another running process
        try:
            shutil.rmtree(str(candidate))  # Delete only the exact ownership-proven stale directory
            FEATURE_SOURCE_TEMP_DIRS.discard(str(candidate.resolve()))  # Remove any matching local tracking entry
            verbose_output(f"{BackgroundColors.GREEN}[MEMORY] Removed stale feature-source spill directory: {BackgroundColors.CYAN}{candidate}{Style.RESET_ALL}", config=config)  # Log stale cleanup when verbose
        except Exception as exc:
            print(f"{BackgroundColors.YELLOW}[WARNING] Failed to clean stale feature-source spill directory at {candidate}: {exc}{Style.RESET_ALL}")  # Keep stale cleanup best-effort


def close_feature_source_memmap(array: Any, array_name: str) -> None:
    """
    Flush and close one feature-source memmap explicitly.

    :param array: Array or memmap reference to release.
    :param array_name: Logical array name used in cleanup warnings.
    :return: None.
    """

    if not isinstance(array, np.memmap):  # Regular in-memory arrays do not own file handles
        return
    try:
        array.flush()  # Flush pending bytes before closing the mapping
    except Exception as exc:
        print(f"{BackgroundColors.YELLOW}[WARNING] Failed to flush feature-source memmap {array_name}: {exc}{Style.RESET_ALL}")  # Log without hiding the caller's error
    try:
        mmap_object = getattr(array, "_mmap", None)  # Resolve the NumPy-owned mmap handle
        if mmap_object is not None and not mmap_object.closed:  # Close only an open mapping
            mmap_object.close()  # Release the operating-system file mapping explicitly
    except Exception as exc:
        print(f"{BackgroundColors.YELLOW}[WARNING] Failed to close feature-source memmap {array_name}: {exc}{Style.RESET_ALL}")  # Log without hiding the caller's error


def spill_array_to_memmap(array: Any, temp_dir: str, name: str) -> Tuple[np.memmap, str]:
    """
    Copy one feature-source array into a temporary C-contiguous memmap.

    :param array: Source array to spill.
    :param temp_dir: Temporary directory that owns the memmap file.
    :param name: Logical array name used in the file name.
    :return: Tuple of memmap array and backing file path.
    """

    source = np.asarray(array)  # Normalize source without changing dtype
    if source.ndim != 2:  # Feature-source arrays must be two-dimensional matrices
        raise ValueError(f"Feature source array {name} must be 2D, got shape {source.shape}")  # Raise explicit shape error
    file_path = os.path.join(temp_dir, f"{name}_{uuid.uuid4().hex}.dat")  # Build collision-resistant backing file path
    memmap_array = None  # Track a partial mapping for explicit failure cleanup
    try:
        memmap_array = allocate_matrix(file_path, source.shape, source.dtype)  # Reserve physical space for disk-backed matrix
        memmap_array[:] = source  # Copy exact source values into the memmap without dtype conversion
        memmap_array.flush()  # Flush backing bytes before releasing the source array
        return memmap_array, file_path  # Return memmap and backing file path
    except Exception:
        close_feature_source_memmap(memmap_array, name)  # Release a partially created mapping before removing its file
        if os.path.exists(file_path):  # Remove only this failed spill file
            try:
                os.unlink(file_path)  # Prevent a handled spill failure from leaving an orphan file
            except Exception as cleanup_exc:
                print(f"{BackgroundColors.YELLOW}[WARNING] Failed to remove partial feature-source memmap {file_path}: {cleanup_exc}{Style.RESET_ALL}")  # Do not hide the original spill error
        raise


def cleanup_feature_source_arrays(feature_source_arrays: Optional[dict], config: Optional[dict] = None) -> None:
    """
    Release feature evaluation arrays and remove any temporary spill files.

    :param feature_source_arrays: Mutable holder owning train and test evaluation matrices.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if not feature_source_arrays:  # Nothing to clean
        return  # Exit early
    spill_temp_dir = feature_source_arrays.get("spill_temp_dir")  # Resolve temporary spill directory if one was created
    try:
        close_feature_source_memmap(feature_source_arrays.get("X_train_scaled"), "X_train_scaled")  # Flush and close the train mapping before deletion
        close_feature_source_memmap(feature_source_arrays.get("X_test_scaled"), "X_test_scaled")  # Flush and close the test mapping before deletion
        feature_source_arrays["X_train_scaled"] = None  # Drop train source reference before deleting memmap files
        feature_source_arrays["X_test_scaled"] = None  # Drop test source reference before deleting memmap files
        gc.collect()  # Reclaim ndarray or memmap objects before filesystem cleanup
        if spill_temp_dir and os.path.isdir(spill_temp_dir):  # Remove only this run's unique temporary directory
            shutil.rmtree(spill_temp_dir)  # Delete temporary memmap files after handles are explicitly closed
        if spill_temp_dir and not os.path.exists(spill_temp_dir):  # Stop tracking only after confirmed removal
            FEATURE_SOURCE_TEMP_DIRS.discard(str(Path(spill_temp_dir).resolve()))  # Remove this exact directory from the current-run tracker
    except Exception as exc:  # Keep cleanup best-effort
        print(f"{BackgroundColors.YELLOW}[WARNING] Failed to clean feature-source spill files at {spill_temp_dir}: {exc}{Style.RESET_ALL}")  # Log cleanup failure
    finally:
        feature_source_arrays.clear()  # Clear holder so repeated cleanup is a no-op


def maybe_spill_feature_source_arrays(feature_source_arrays: dict, file: str, config: Optional[dict] = None) -> None:
    """
    Spill large feature evaluation matrices to disk-backed memmaps.

    :param feature_source_arrays: Mutable holder containing train and test evaluation matrices.
    :param file: Dataset file or directory identity for resolving spill location.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Use global configuration when no explicit configuration is supplied
        config = CONFIG  # Assign global configuration
    memory_cfg = config.get("stacking", {}).get("memory_management", {})  # Read memory management settings
    if not bool(memory_cfg.get("spill_full_feature_arrays_after_full_eval", True)):  # Honor operator disable switch
        return  # Leave arrays resident in memory
    if feature_source_arrays.get("spilled_to_memmap", False):  # Avoid duplicate spilling
        return  # Already spilled

    X_train_source = feature_source_arrays.get("X_train_scaled")  # Read current full train source matrix
    X_test_source = feature_source_arrays.get("X_test_scaled")  # Read current full test source matrix
    if X_train_source is None or X_test_source is None:  # Nothing usable to spill
        return  # Exit early
    total_nbytes = get_array_nbytes(X_train_source) + get_array_nbytes(X_test_source)  # Compute combined source matrix footprint
    min_nbytes = int(memory_cfg.get("spill_min_array_nbytes", 1073741824) or 0)  # Resolve threshold with zero as explicit always-spill
    if total_nbytes < min_nbytes:  # Skip small datasets where disk spill adds no value
        return  # Leave arrays in memory

    temp_dir = None  # Track temp dir for failure cleanup
    X_train_memmap = None  # Track train mapping for explicit failure cleanup
    X_test_memmap = None  # Track test mapping for explicit failure cleanup
    spill_completed = False  # Distinguish spill failures from non-critical completion-reporting failures
    try:
        base_directory = resolve_feature_source_spill_base_directory(file, config=config)  # Resolve spill base directory
        host_identity = hashlib.sha256(platform.node().encode("utf-8")).hexdigest()[:12]  # Identify the host that owns this temporary directory
        process_create_time = int(psutil.Process(os.getpid()).create_time() * 1000000)  # Pair PID with process birth time so reuse cannot mark a stale directory active
        temp_dir = str(Path(tempfile.mkdtemp(prefix=f"FeatureSource_{host_identity}_{os.getpid()}_{process_create_time}_", dir=str(base_directory))).resolve())  # Create an ownership-bearing unique spill directory
        FEATURE_SOURCE_TEMP_DIRS.add(temp_dir)  # Track the directory immediately so partial spills are covered
        feature_source_arrays["spill_temp_dir"] = temp_dir  # Expose the directory to every evaluation cleanup path before writing files
        X_train_memmap, train_path = spill_array_to_memmap(X_train_source, temp_dir, "X_train_scaled")  # Spill train source matrix
        X_test_memmap, test_path = spill_array_to_memmap(X_test_source, temp_dir, "X_test_scaled")  # Spill test source matrix
        feature_source_arrays["X_train_scaled"] = X_train_memmap  # Replace in-memory train matrix with memmap-backed matrix
        feature_source_arrays["X_test_scaled"] = X_test_memmap  # Replace in-memory test matrix with memmap-backed matrix
        feature_source_arrays["spilled_to_memmap"] = True  # Mark holder as spilled
        feature_source_arrays["spill_paths"] = [train_path, test_path]  # Store backing paths for diagnostics
        spill_completed = True  # Preserve the usable mappings if later diagnostics fail
        del X_train_source, X_test_source  # Release old in-memory source references held by this helper
        gc.collect()  # Reclaim old in-memory full matrices before the next feature subset is materialized

        event_metadata = {"dataset_source": file, "spill_temp_dir": temp_dir, "spilled_total_nbytes": total_nbytes, "spilled_total_nbytes_gb": round(total_nbytes / (1024 ** 3), 4), "event_outcome": "completed"}  # Build compact spill event metadata
        if memory_watcher_enabled(config):  # Add array layout details only when diagnostics are active
            event_metadata.update(build_array_memory_metadata("feature_source_train", feature_source_arrays["X_train_scaled"]))  # Add train memmap metadata
            event_metadata.update(build_array_memory_metadata("feature_source_test", feature_source_arrays["X_test_scaled"]))  # Add test memmap metadata
        write_memory_phase_event("after_feature_source_spill", config=config, **event_metadata)  # Publish spill completion event
        verbose_output(f"{BackgroundColors.GREEN}[MEMORY] Spilled feature evaluation matrices ({total_nbytes / (1024 ** 3):.2f} GiB) to temporary memmaps at {BackgroundColors.CYAN}{temp_dir}{Style.RESET_ALL}", config=config)  # Log spill path when verbose
    except Exception as exc:  # Keep spill failure non-fatal so experiments preserve behavior
        if spill_completed:
            print(f"{BackgroundColors.YELLOW}[WARNING] Feature-source memmap spill completed, but completion reporting failed: {exc}{Style.RESET_ALL}")  # Preserve valid mappings after non-critical diagnostics fail
            return
        close_feature_source_memmap(X_train_memmap, "X_train_scaled")  # Release a completed train mapping after a later spill failure
        close_feature_source_memmap(X_test_memmap, "X_test_scaled")  # Release any completed test mapping after a later spill failure
        if temp_dir and os.path.isdir(temp_dir):  # Clean failed partial spill directory
            try:
                shutil.rmtree(temp_dir)  # Remove partial memmap files after explicitly closing mappings
            except Exception as cleanup_exc:
                print(f"{BackgroundColors.YELLOW}[WARNING] Failed to clean partial feature-source spill directory at {temp_dir}: {cleanup_exc}{Style.RESET_ALL}")  # Log cleanup failure without hiding the spill error
        if temp_dir and not os.path.exists(temp_dir):  # Stop tracking only after confirmed removal
            FEATURE_SOURCE_TEMP_DIRS.discard(str(Path(temp_dir).resolve()))  # Remove the exact failed directory from current-run tracking
        feature_source_arrays.pop("spill_temp_dir", None)  # Restore the in-memory holder after failed spilling
        write_memory_phase_event("after_feature_source_spill", config=config, dataset_source=file, spilled_total_nbytes=total_nbytes, event_outcome=f"failed:{exc}")  # Publish failed spill event when watcher is active
        print(f"{BackgroundColors.YELLOW}[WARNING] Feature-source memmap spill failed; continuing with in-memory arrays: {exc}{Style.RESET_ALL}")  # Warn operator that memory-saving spill is unavailable


def cleanup_tracked_feature_source_directories(config: Optional[dict] = None) -> None:
    """
    Retry removal of temporary feature-source directories created by this process.

    :param config: Runtime configuration dictionary.
    :return: None.
    """

    for temp_dir in list(FEATURE_SOURCE_TEMP_DIRS):  # Snapshot current-run ownership entries for safe removal
        try:
            if os.path.isdir(temp_dir):  # Remove only an exact directory created and tracked by this process
                shutil.rmtree(temp_dir)  # Retry cleanup after evaluation-level handles have been released
            if not os.path.exists(temp_dir):  # Confirm removal before clearing ownership tracking
                FEATURE_SOURCE_TEMP_DIRS.discard(temp_dir)  # Mark this exact directory cleaned
        except Exception as exc:
            print(f"{BackgroundColors.YELLOW}[WARNING] Failed to clean tracked feature-source spill directory at {temp_dir}: {exc}{Style.RESET_ALL}")  # Keep final cleanup best-effort


def truncate_value(value):
    """
    Format a numeric value to 4 decimal places, or return None if not possible.
    
    :param value: Numeric value
    :return: Formatted string or None
    """
    
    try:
        return numeric_formatting.truncate_value(value)
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def build_stacking_model_artifact_context(dataset_csv_path: str, source_files: List[str], execution_mode_str: str, attack_types_combined: Any, target_column: str, model_name: str, model: Any, feature_set: str, input_feature_names: List[Any], model_feature_names: List[Any], label_classes: List[Any], transformer: Any, hyperparameters_enabled: bool, experiment_run: int = 1, random_state: int = 42) -> dict:
    """
    Build the deterministic compatibility identity for one original-trained classifier.

    :param dataset_csv_path: Dataset file or directory identity.
    :param source_files: Ordered original source files used to build the dataset.
    :param execution_mode_str: Separate-files or combined-files execution mode.
    :param attack_types_combined: Combined classification scope, or None.
    :param target_column: Positional target column name.
    :param model_name: Configured classifier name.
    :param model: Unfitted or fitted classifier exposing its effective parameters.
    :param feature_set: Feature-set and hyperparameter-mode identity.
    :param input_feature_names: Ordered numeric schema before fitted preprocessing.
    :param model_feature_names: Ordered schema presented to the classifier.
    :param label_classes: Ordered classes represented by the fitted label encoder.
    :param transformer: Optional fitted or equivalently configured PCA transformer.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active.
    :param experiment_run: One-based repeated experiment run index.
    :param random_state: Active split and estimator fallback seed.
    :return: JSON-compatible artifact compatibility context.
    """

    return artifact_context.build_stacking_model_artifact_context(
        dataset_csv_path,
        source_files,
        execution_mode_str,
        attack_types_combined,
        target_column,
        model_name,
        model,
        feature_set,
        input_feature_names,
        model_feature_names,
        label_classes,
        transformer,
        hyperparameters_enabled,
        experiment_run,
        random_state,
        LabelEncoder=LabelEncoder,
        Path=Path,
        StandardScaler=StandardScaler,
        assert_predictive_feature_schema=assert_predictive_feature_schema,
        normalize_metadata_for_json=normalize_metadata_for_json,
        np=np,
        sys=sys,
        validate_experiment_runs=validate_experiment_runs,
    )


def resolve_stacking_model_artifact_paths(dataset_name: str, dataset_csv_path: str, model_name: str, feature_set: str, artifact_context: dict, config: dict) -> dict:
    """
    Resolve deterministic dataset-local paths for one classifier artifact.

    :param dataset_name: Existing dataset folder identity used by model exports.
    :param dataset_csv_path: Dataset file or directory identity.
    :param model_name: Configured classifier name.
    :param feature_set: Feature-set and hyperparameter-mode identity.
    :param artifact_context: Deterministic compatibility context.
    :param config: Runtime configuration dictionary.
    :return: Model, metadata, directory, and identity paths.
    """

    stacking_output_dir = get_stacking_output_dir(dataset_csv_path, config)
    models_directory = (Path(stacking_output_dir) / "Models" / re.sub(r'[\\/*?:"<>|]', "_", str(dataset_name))).resolve()
    artifact_identity = hashlib.sha256(json.dumps(artifact_context, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
    safe_model_name = re.sub(r'[\\/*?:"<>|]', "_", str(model_name))
    safe_feature_set = re.sub(r'[\\/*?:"<>|]', "_", str(feature_set))
    artifact_base = f"{safe_model_name}__{safe_feature_set}__{artifact_identity[:16]}"
    model_path = (models_directory / f"{artifact_base}_model.joblib").resolve()
    metadata_path = (models_directory / f"{artifact_base}_meta.json").resolve()
    lock_path = (models_directory / ".artifacts.lock").resolve()
    validate_output_path(stacking_output_dir, str(models_directory))
    validate_output_path(stacking_output_dir, str(model_path))
    validate_output_path(stacking_output_dir, str(metadata_path))
    validate_output_path(stacking_output_dir, str(lock_path))
    return {
        "stacking_output_dir": str(Path(stacking_output_dir).resolve()),
        "models_directory": str(models_directory),
        "artifact_identity": artifact_identity,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "lock_path": str(lock_path),
    }


def stacking_model_artifact_pair_is_valid(artifact_paths: dict, artifact_context: dict) -> bool:
    """
    Verify that one classifier model and metadata pair is complete and synchronized.

    :param artifact_paths: Resolved classifier artifact paths.
    :param artifact_context: Expected deterministic compatibility context.
    :return: True when the existing pair can be retained without rewriting.
    """

    metadata_path = str(artifact_paths["metadata_path"])  # Resolve the expected metadata file
    model_path = str(artifact_paths["model_path"])  # Resolve the expected model file
    if not os.path.isfile(metadata_path) or not os.path.isfile(model_path):
        return False  # Require both synchronized files
    try:
        with open(metadata_path, "r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)  # Parse existing provenance before retaining the artifact
        if not isinstance(metadata, dict):
            return False  # Reject malformed metadata roots
        if any(metadata.get(field_name) != expected_value for field_name, expected_value in artifact_context.items()):
            return False  # Reject any compatibility difference
        if metadata.get("artifact_identity") != artifact_paths["artifact_identity"]:
            return False  # Require the complete current identity
        if metadata.get("model_artifact") != os.path.basename(model_path):
            return False  # Require metadata to reference this exact model
        if int(metadata.get("model_size_bytes", -1)) != int(os.path.getsize(model_path)):
            return False  # Reject truncated or replaced model content
        return metadata.get("model_sha256") == calculate_file_sha256(model_path)  # Require byte-level synchronization
    except Exception:
        return False  # Treat unreadable pairs as incomplete so they can be safely replaced


def cleanup_superseded_stacking_model_artifacts(artifact_paths: dict, artifact_context: dict, config: Optional[dict] = None) -> None:
    """
    Remove temporary classifier files for the exact current artifact identity.

    :param artifact_paths: Resolved current classifier artifact paths.
    :param artifact_context: Current deterministic compatibility context.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    models_directory = Path(str(artifact_paths["models_directory"]))  # Restrict cleanup to current dataset model directory.
    current_metadata_path = Path(str(artifact_paths["metadata_path"]))  # Resolve current full-identity metadata path.
    for current_path in (Path(str(artifact_paths["model_path"])), current_metadata_path):  # Remove only temporary files for exact current identity.
        for temporary_candidate in models_directory.glob(f".{current_path.name}.*.tmp"):
            try:
                temporary_candidate.unlink()  # Remove incomplete atomic-write file after exclusive lock acquisition.
            except Exception as exc:
                print(f"{BackgroundColors.YELLOW}[WARNING] Failed to remove incomplete stacking artifact {temporary_candidate}: {exc}{Style.RESET_ALL}")  # Keep temporary cleanup non-fatal.


def cleanup_incomplete_stacking_model_transactions(models_directory: str, config: Optional[dict] = None) -> None:
    """Delegate to :func:`model_artifacts.cleanup_incomplete_stacking_model_transactions` with the active runtime."""
    return model_artifacts.cleanup_incomplete_stacking_model_transactions(
        models_directory, config, _runtime=sys.modules[__name__],
    )


def completed_classifier_requires_retention(config: dict, experiment_mode: str, *, requires_model_artifact: bool = False) -> bool:
    """Fail closed for unknown modes or configured fitted-model consumers.

    The current grid fits each augmented ratio independently. Legacy augmented
    testing and explicit artifact reconstruction retain their required models.
    AutoML's separate best-model export is deliberately outside this policy.
    """
    stacking_cfg = config.get("stacking", {})
    return (
        experiment_mode not in {"original_only", "original_training_augmented_training"}
        or requires_model_artifact
        or stacking_cfg.get("keep_trained_models", False) is not False
        or stacking_cfg.get("model_recovery", False)
        or config.get("execution", {}).get("skip_train_if_model_exists", False)
        or (experiment_mode == "original_only" and config.get("explainability", {}).get("enabled", False))
    )


def should_export_completed_classifier(config: dict, result_entry: dict, confusion_matrix_prefix: Optional[str], *, requires_model_artifact: bool = False) -> bool:
    """Call only after the existing primary/backup cache persistence succeeds.

    On missing scientific evidence, retain the model for recovery. Never remove
    an existing shared artifact here: another run may have loaded it already.
    """
    if completed_classifier_requires_retention(config, result_entry.get("experiment_mode", ""), requires_model_artifact=requires_model_artifact):
        return True
    if not confusion_matrix_prefix:
        print("[MODEL RETENTION] Retaining fitted model: per-run confusion-matrix persistence was not confirmed.")
        return True
    # All new metrics must be present before treating the model as disposable.
    for metric in ("accuracy", "weighted_precision", "weighted_recall", "weighted_f1_score", "macro_f1_score", "fpr", "fnr"):
        value = resolve_result_metric_float(result_entry, metric)
        if value is None or not math.isfinite(value) or not 0 <= value <= 1:
            print(f"[MODEL RETENTION] Retaining fitted model: missing or invalid {metric}.")
            return True
    try:
        per_class = normalize_artifact_identity_value(result_entry.get("per_class_f1_scores"))
        if not isinstance(per_class, list) or not per_class:
            raise ValueError("empty per-class F1")
        labels = set()
        for item in per_class:
            label = json.dumps(item["class_label"], sort_keys=True, allow_nan=False)
            score = float(item["f1_score"])
            if label in labels or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("invalid or duplicate per-class F1")
            labels.add(label)
    except (TypeError, ValueError, KeyError, OverflowError):
        print("[MODEL RETENTION] Retaining fitted model: per-class F1 evidence is missing or invalid.")
        return True
    print(f"[MODEL RETENTION] No persistent classifier export needed: {format_historical_model_recovery_identity(result_entry)}.")
    return False


def export_model_and_scaler(model, scaler, dataset_name, model_name, feature_set=None, dataset_csv_path=None, config=None, artifact_context=None, label_encoder=None, transformer=None, force_replace_incompatible=False):
    """Delegate to :func:`model_artifacts.export_model_and_scaler` with the active runtime."""
    return model_artifacts.export_model_and_scaler(
        model, scaler, dataset_name, model_name, feature_set, dataset_csv_path, config, artifact_context,
        label_encoder, transformer, force_replace_incompatible, _runtime=sys.modules[__name__],
    )


def compute_fpr_fnr(y_test, y_pred):
    """
    Computes the False Positive Rate and False Negative Rate from predictions.

    :param y_test: True target labels
    :param y_pred: Predicted target labels
    :return: Tuple (fpr, fnr) computed for binary or multiclass predictions
    """

    try:
        return evaluation_metrics.compute_fpr_fnr(y_test, y_pred, confusion_matrix=confusion_matrix, np=np)
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def compute_classification_metrics(y_true: Any, y_pred: Any, class_labels: Optional[Any] = None) -> tuple:
    """
    Compute canonical classification metrics from one prediction vector.

    :param y_true: Exact true labels used for evaluation.
    :param y_pred: Exact predicted labels produced by the classifier.
    :param class_labels: Original labels in fitted LabelEncoder order, or None when unavailable.
    :return: Accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR, macro F1, and per-class F1 JSON.
    """

    return evaluation_metrics.compute_classification_metrics(
        y_true,
        y_pred,
        class_labels,
        accuracy_score=accuracy_score,
        compute_fpr_fnr=compute_fpr_fnr,
        f1_score=f1_score,
        json=json,
        normalize_metadata_for_json=normalize_metadata_for_json,
        np=np,
        precision_score=precision_score,
        recall_score=recall_score,
    )


def load_existing_model_if_available(model_name, dataset_file, dataset_name, feature_set, artifact_context, config=None):
    """Delegate to :func:`model_artifacts.load_existing_model_if_available` with the active runtime."""
    return model_artifacts.load_existing_model_if_available(
        model_name, dataset_file, dataset_name, feature_set, artifact_context, config,
        _runtime=sys.modules[__name__],
    )


def evaluate_individual_classifier(model, model_name, X_train, y_train, X_test, y_test, dataset_file=None, scaler=None, feature_names=None, feature_set=None, config=None, phase_metadata=None, training_ram_stats=None, fit_model=True, notification_context=None, hyperparameters_enabled: Optional[bool] = None, augmentation_ratio: Optional[float] = None, precomputed_predictions: Optional[np.ndarray] = None, precomputed_prediction_seconds: float = 0.0, training_eta_callback: Optional[Callable[[str, Optional[float]], None]] = None, estimated_training_seconds: Optional[float] = None, cancellation_checker: Optional[Callable[[], bool]] = None, local_combination_index: Optional[int] = None, local_combination_total: Optional[int] = None, active_workers_callback: Optional[Callable[[], str]] = None, previous_run_duration_label: str = "unavailable", eta_pending_run_experiments_label: str = "unavailable", class_labels: Optional[Any] = None):  # Evaluate one classifier with watcher metadata, RAM statistics, optional bounded predictions, and cooperative cancellation
    """
    Trains an individual classifier and evaluates its performance on the test set.

    :param model: The classifier model object to train.
    :param model_name: Name of the classifier (for logging).
    :param X_train: Training features (scaled numpy array).
    :param y_train: Training target labels (encoded Series/array).
    :param X_test: Testing features (scaled numpy array).
    :param y_test: Testing target labels (encoded Series/array).
    :param dataset_file: Path to dataset file
    :param scaler: Scaler object
    :param feature_names: List of feature names
    :param feature_set: Feature set name
    :param config: Configuration dictionary (uses global CONFIG if None)
    :param phase_metadata: Optional compact watcher metadata for this classifier
    :param training_ram_stats: Mutable holder receiving classifier training RAM statistics
    :param fit_model: Whether to fit on original training data before prediction
    :param notification_context: Exact evaluation combination label for remote notifications
    :param hyperparameters_enabled: Whether optimized hyperparameters are active, or None outside an evaluation combination.
    :param augmentation_ratio: Authoritative augmentation ratio, or None for original data.
    :param precomputed_predictions: Optional predictions produced through bounded augmented-data batches.
    :param precomputed_prediction_seconds: Time already spent producing bounded predictions.
    :param training_eta_callback: Optional callback receiving the first emitted nonfinal training ETA.
    :param estimated_training_seconds: Optional historical total training duration for heartbeat-only ETA.
    :param cancellation_checker: Optional callable returning True when this active evaluation should abort before persistence.
    :param previous_run_duration_label: Persisted earlier run duration label.
    :param eta_pending_run_experiments_label: Historical duration sum for pending run experiments.
    :param class_labels: Original labels in fitted LabelEncoder order, or None when unavailable.
    :return: Metrics tuple preserving (accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR, elapsed time, predictions) before appended macro and per-class F1 values.
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        phase_metadata = dict(phase_metadata or {})  # Normalize watcher metadata for safe reuse
        training_ram_monitor = None  # Initialize classifier RAM monitor state for exception-safe cleanup.
        
        try:  # Attempt to obtain only the model's own parameters for logging
            params_raw = model.get_params(deep=False) if hasattr(model, "get_params") else {}  # Get top-level estimator params only
        except Exception:  # On any error retrieving params
            params_raw = {}  # Fallback to empty dict when parameters cannot be read

        try:  # Build a compact, truncated string representation of parameters for safe logging
            filtered_params = {}  # Prepare a filtered dict that replaces nested estimators with class names
            for k, v in (params_raw.items() if isinstance(params_raw, dict) else []):  # Iterate over top-level params
                if hasattr(v, "fit") or hasattr(v, "predict"):  # Detect estimator-like objects and replace with class name
                    try:
                        filtered_params[k] = v.__class__.__name__  # Use class name for estimator objects for readability
                    except Exception:
                        filtered_params[k] = str(type(v))  # Fallback to type string when class name retrieval fails
                else:
                    filtered_params[k] = v  # Preserve simple values as-is

            # filtered_params = list(filtered_params.items())[:6]  # Limit to first N items to avoid excessive output
            params_snapshot = ", ".join(f"{k}={v}" for k, v in filtered_params.items())  # Join key=value pairs for display
            # if len(params_snapshot) > 240:  # Truncate overly long snapshots for readability
            #     params_snapshot = params_snapshot[:237] + "..."  # Truncate and append ellipsis
        except Exception:  # On failure during snapshot formatting
            params_snapshot = ""  # Use empty string when formatting fails

        verbose_output(  # Output the verbose message including a compact classifier parameter snapshot
            f"{BackgroundColors.GREEN}{'Training' if fit_model else 'Evaluating loaded'} {BackgroundColors.CYAN}{model_name}{BackgroundColors.GREEN} Params:{BackgroundColors.CYAN}{params_snapshot}{Style.RESET_ALL}",  # Message with compact params snapshot
            config=config,  # Configuration used for verbose output routing
        )

        start_time = time.time()  # Record the start time
        training_time_seconds = 0.0  # Track fit-only runtime for phase-separated results.
        inference_time_seconds = float(precomputed_prediction_seconds)  # Track prediction-only runtime, including bounded augmented batches.

        if fit_model:  # Fit only during the original-data training lifecycle.
            log_training_phase(feature_set, model_name, "Training", "Started", hyperparameters_enabled, augmentation_ratio)  # Mark contextual training separately from later combination phases.
            sys.stdout.flush()  # Flush stdout before model training to ensure logs are visible under nohup
            training_ram_monitor = start_training_ram_monitor(TRAINING_RAM_SAMPLE_INTERVAL_SECONDS)  # Start RAM monitoring immediately before classifier fit.
            training_started_at = time.perf_counter()  # Start fit-only phase timer.
            try:  # Ensure RAM monitoring stops even when classifier fit fails.
                fit_classifier_with_progress(model, X_train, y_train, feature_set, model_name, config=config, hyperparameters_enabled=hyperparameters_enabled, augmentation_ratio=augmentation_ratio, eta_callback=training_eta_callback, estimated_total_seconds=estimated_training_seconds, cancellation_checker=cancellation_checker, local_combination_index=local_combination_index, local_combination_total=local_combination_total, active_workers_callback=active_workers_callback, previous_run_duration_label=previous_run_duration_label, eta_pending_run_experiments_label=eta_pending_run_experiments_label, forest_dataset_file=dataset_file)  # Fit once with contextual public callbacks or heartbeat reporting.
            finally:  # Stop RAM monitoring immediately after classifier fit exits.
                training_time_seconds = time.perf_counter() - training_started_at  # Stop fit-only phase timer.
                classifier_ram_stats = stop_training_ram_monitor(training_ram_monitor)  # Summarize RAM usage across this classifier fit.
                store_training_ram_stats(training_ram_stats, classifier_ram_stats)  # Associate RAM statistics with this classifier only.
                training_ram_monitor = None  # Clear monitor state after stop processing.
            if classifier_ram_stats.get("thread_alive", False):  # Verify whether sampler thread cleanup completed.
                verbose_output(f"{BackgroundColors.YELLOW}[WARNING] RAM monitor thread remained alive after training {model_name}.{Style.RESET_ALL}", config=config)  # Log monitor cleanup anomaly without changing classifier results.
            log_training_phase(feature_set, model_name, "Training", "Completed", hyperparameters_enabled, augmentation_ratio)  # Mark contextual fit completion without implying combination completion.
            params_digest = get_classifier_params_digest(model)  # Build fitted classifier parameter digest
            fit_metadata = dict(phase_metadata)  # Copy caller watcher metadata
            fit_metadata.update({"dataset_identity": os.path.basename(str(dataset_file)) if dataset_file is not None else fit_metadata.get("dataset_identity"), "classifier_name": model_name, "classifier_params_digest": params_digest, "classifier_params_reference": f"sha256:{params_digest.get('digest')}", "train_sample_count": len(y_train), "test_sample_count": len(y_test), "feature_count": classifier_feature_count(X_train, fit_metadata.get("feature_count")), "n_jobs": get_classifier_n_jobs(model), "event_outcome": "fit_completed"})  # Build fit completion watcher metadata
            write_memory_phase_event("after_classifier_fit", config=config, **fit_metadata)  # Publish classifier fit completion
        else:
            store_training_ram_stats(training_ram_stats, stop_training_ram_monitor(None))  # Preserve RAM-stat shape without starting a training monitor.
            log_training_phase(feature_set, model_name, "Training", "Skipped (persisted model)", hyperparameters_enabled, augmentation_ratio)  # Record contextual loaded-model evaluation without fit.

        if callable(cancellation_checker) and cancellation_checker():
            raise RuntimeSkipRequested(f"Runtime skip requested before prediction for active {model_name}")
        log_training_phase(feature_set, model_name, "Prediction", "Started", hyperparameters_enabled, augmentation_ratio)  # Mark contextual prediction as distinct from model training.
        prediction_started_at = time.perf_counter()  # Start prediction-only phase timer.
        def check_rf_prediction_cancelled():
            if callable(cancellation_checker) and cancellation_checker():
                raise RuntimeSkipRequested(f"Runtime skip requested during prediction for active {model_name}")

        y_pred = (np.asarray(precomputed_predictions) if precomputed_predictions is not None else
                  predict_gradient_bounded(model, X_test, gradient_prediction_rows(config), cancellation_check=check_rf_prediction_cancelled) if type(model) is GradientBoostingClassifier else
                  predict_random_forest(model, X_test, config, cancellation_check=check_rf_prediction_cancelled) if type(model) is RandomForestClassifier else
                  predict_knn(model, X_test, config))  # Preserve original dispatch and precomputed results.
        if precomputed_predictions is None:  # Use local timer only when prediction was executed here.
            inference_time_seconds = time.perf_counter() - prediction_started_at  # Stop local prediction-only phase timer.
        log_training_phase(feature_set, model_name, "Prediction", "Completed", hyperparameters_enabled, augmentation_ratio)  # Mark contextual prediction completion before metric computation.
        if callable(cancellation_checker) and cancellation_checker():
            raise RuntimeSkipRequested(f"Runtime skip requested after prediction for active {model_name}")

        elapsed_time = time.time() - start_time + float(precomputed_prediction_seconds)  # Include bounded prediction time already completed by the augmented caller
        if training_ram_stats is not None:  # Persist phase timers through the existing per-classifier metadata holder.
            training_ram_stats["training_time_s"] = training_time_seconds  # Store fit-only runtime for result rows.
            training_ram_stats["inference_time_s"] = inference_time_seconds  # Store prediction-only runtime for result rows.

        log_training_phase(feature_set, model_name, "Metrics", "Started", hyperparameters_enabled, augmentation_ratio)  # Mark contextual metric computation as separate phase.
        acc, prec, rec, f1, fpr, fnr, macro_f1, per_class_f1 = compute_classification_metrics(y_test, y_pred, class_labels=class_labels)  # Compute canonical metrics once from the existing prediction vector.
        log_training_phase(feature_set, model_name, "Metrics", "Completed", hyperparameters_enabled, augmentation_ratio)  # Mark contextual metrics completion before reporting and persistence.
        if callable(cancellation_checker) and cancellation_checker():
            raise RuntimeSkipRequested(f"Runtime skip requested after metrics for active {model_name}")

        human_time = calculate_execution_time(elapsed_time)  # Convert elapsed duration to human-readable string using helper
        total_seconds = int(round(elapsed_time))  # Reuse elapsed_time as total seconds for reporting
        train_seconds = total_seconds if fit_model else 0  # Report zero training time for persisted-model evaluation.
        exec_seconds = total_seconds  # Reuse total seconds as execution time when only one timer exists
        evaluation_mode = None  # Initialize evaluation mode string from config or global CONFIG
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG as fallback
        mode_raw = config.get("execution", {}).get("execution_mode")  # Obtain execution mode from config if present
        if mode_raw:  # If an execution mode string exists in config
            evaluation_mode = mode_raw.replace("_", " ").title().replace(" ", "")  # Normalize to CamelCase style
        if evaluation_mode is None:  # If still not resolved
            evaluation_mode = "SeparateFiles"  # Default to SeparateFiles when unknown
        msg = f"{BackgroundColors.CYAN}{model_name}{BackgroundColors.GREEN}: Mode {BackgroundColors.CYAN}{evaluation_mode}{BackgroundColors.GREEN} | Weighted F1-Score {BackgroundColors.CYAN}{f1}{BackgroundColors.GREEN} | Macro F1-Score: {BackgroundColors.CYAN}{macro_f1}{BackgroundColors.GREEN} | Accuracy: {BackgroundColors.CYAN}{acc}{BackgroundColors.GREEN} | Weighted Precision: {BackgroundColors.CYAN}{prec}{BackgroundColors.GREEN} | Weighted Recall: {BackgroundColors.CYAN}{rec}{BackgroundColors.GREEN} | FPR: {BackgroundColors.CYAN}{fpr}{BackgroundColors.GREEN} | FNR: {BackgroundColors.CYAN}{fnr}{BackgroundColors.GREEN} | Training Time: {BackgroundColors.CYAN}{int(train_seconds)}s{BackgroundColors.GREEN} | Execution Time: {BackgroundColors.CYAN}{int(exec_seconds)}s{BackgroundColors.GREEN} | Total Time: {BackgroundColors.CYAN}{human_time}{BackgroundColors.GREEN} ({BackgroundColors.CYAN}{int(total_seconds)}s{BackgroundColors.GREEN}){Style.RESET_ALL}"  # Report explicit averaging semantics.
        msg = f"{msg}{format_metric_comparison_suffix(f1, elapsed_time, ACTIVE_METRIC_COMPARISON_BASELINES)}"  # Show like-for-like historical comparisons when cached baselines exist.
        print(msg)  # Print the summary message to console
        notification_origin = "[COMPUTED] Model fitted and evaluated in this run" if fit_model else "[LOADED MODEL] Persisted model evaluated without fitting in this run"  # Distinguish fitting from persisted-model evaluation
        notification_label = notification_context or feature_set or model_name  # Preserve the most specific available evaluation identity
        telegram_msg = f"{notification_origin} | {notification_label}\n{msg}"  # Combine provenance, evaluation identity, and metrics
        send_telegram_message(TELEGRAM_BOT, telegram_msg)  # Send the provenance-aware individual-classifier result

        return (acc, prec, rec, f1, fpr, fnr, int(round(elapsed_time)), y_pred, macro_f1, per_class_f1)  # Preserve existing positions and append new metrics after predictions.
    except RuntimeSkipRequested:
        try:
            model = None
            gc.collect()
        except Exception:
            pass
        raise
    except MemoryError as e:  # Handle classifier memory errors with a diagnostic phase
        error_metadata = dict(phase_metadata or {})  # Copy watcher metadata for memory error
        error_metadata.update({"dataset_identity": os.path.basename(str(dataset_file)) if dataset_file is not None else error_metadata.get("dataset_identity"), "classifier_name": model_name, "train_sample_count": len(y_train) if y_train is not None else error_metadata.get("train_sample_count"), "test_sample_count": len(y_test) if y_test is not None else error_metadata.get("test_sample_count"), "feature_count": classifier_feature_count(X_train, error_metadata.get("feature_count")), "n_jobs": get_classifier_n_jobs(model), "event_outcome": str(e)})  # Build memory error watcher metadata
        write_memory_phase_event("memory_error", config=config, **error_metadata)  # Publish classifier memory error
        try:
            model = None  # Release the partially fitted estimator before heavy error reporting
            gc.collect()  # Reclaim estimator-owned memory best-effort
        except Exception:
            pass  # Do not mask the original MemoryError
        print(str(e))  # Print memory error to terminal logs
        raise  # Preserve original MemoryError behavior
    except Exception as e:
        error_metadata = dict(phase_metadata or {})  # Copy watcher metadata for model error
        error_metadata.update({"dataset_identity": os.path.basename(str(dataset_file)) if dataset_file is not None else error_metadata.get("dataset_identity"), "classifier_name": model_name, "train_sample_count": len(y_train) if y_train is not None else error_metadata.get("train_sample_count"), "test_sample_count": len(y_test) if y_test is not None else error_metadata.get("test_sample_count"), "feature_count": classifier_feature_count(X_train, error_metadata.get("feature_count")), "n_jobs": get_classifier_n_jobs(model), "event_outcome": str(e)})  # Build model error watcher metadata
        write_memory_phase_event("model_error", config=config, **error_metadata)  # Publish classifier model error
        try:
            model = None  # Release the partially fitted estimator before heavy error reporting
            gc.collect()  # Reclaim estimator-owned memory best-effort
        except Exception:
            pass  # Do not mask the original exception
        print(str(e))
        raise


def evaluate_stacking_classifier(model, X_train, y_train, X_test, y_test, config=None, training_ram_stats=None, fit_model=True, notification_context=None, feature_set=None, hyperparameters_enabled: Optional[bool] = None, augmentation_ratio: Optional[float] = None, training_eta_callback: Optional[Callable[[str, Optional[float]], None]] = None, local_combination_index: Optional[int] = None, local_combination_total: Optional[int] = None, previous_run_duration_label: str = "unavailable", eta_pending_run_experiments_label: str = "unavailable", class_labels: Optional[Any] = None, estimated_training_seconds: Optional[float] = None):  # Evaluate stacking with RAM statistics and notification context
    """Delegate to :func:`classifier_execution.evaluate_stacking_classifier` with the active runtime."""
    return classifier_execution.evaluate_stacking_classifier(
        model, X_train, y_train, X_test, y_test, config, training_ram_stats, fit_model, notification_context,
        feature_set, hyperparameters_enabled, augmentation_ratio, training_eta_callback,
        local_combination_index, local_combination_total, previous_run_duration_label,
        eta_pending_run_experiments_label, class_labels, estimated_training_seconds,
        _runtime=sys.modules[__name__],
    )



def save_shap_summary_and_bar_plots(shap_values_summary, X_test_sampled, feature_names, output_dir, dataset_name, model_name, max_display, feature_set=None, explainer_name=None, shape_metadata=None, model_class_count=None, config=None):
    """Delegate to :func:`explainability_pipeline.save_shap_summary_and_bar_plots` with the active runtime."""
    return explainability_pipeline.save_shap_summary_and_bar_plots(
        shap_values_summary, X_test_sampled, feature_names, output_dir, dataset_name, model_name,
        max_display, feature_set, explainer_name, shape_metadata, model_class_count, config,
        _runtime=sys.modules[__name__],
    )



def generate_shap_explanations(model, X_test, y_test, feature_names, output_dir, model_name, dataset_name, execution_mode, config=None, feature_set=None):
    """Delegate to :func:`explainability_pipeline.generate_shap_explanations` with the active runtime."""
    return explainability_pipeline.generate_shap_explanations(
        model, X_test, y_test, feature_names, output_dir, model_name, dataset_name, execution_mode, config,
        feature_set, _runtime=sys.modules[__name__],
    )


def generate_lime_explanations(model, X_test, y_test, feature_names, output_dir, model_name, dataset_name, execution_mode, config=None):
    """Delegate to :func:`explainability_pipeline.generate_lime_explanations` with the active runtime."""
    return explainability_pipeline.generate_lime_explanations(
        model, X_test, y_test, feature_names, output_dir, model_name, dataset_name, execution_mode, config,
        _runtime=sys.modules[__name__],
    )


def generate_permutation_importance(model, X_test, y_test, feature_names, output_dir, model_name, dataset_name, config=None):
    """Delegate to :func:`explainability_pipeline.generate_permutation_importance` with the active runtime."""
    return explainability_pipeline.generate_permutation_importance(
        model, X_test, y_test, feature_names, output_dir, model_name, dataset_name, config,
        _runtime=sys.modules[__name__],
    )


def extract_linear_model_importance(model, feature_names, output_dir, model_name, dataset_name, config=None):
    """Delegate to :func:`explainability_pipeline.extract_linear_model_importance` with the active runtime."""
    return explainability_pipeline.extract_linear_model_importance(
        model, feature_names, output_dir, model_name, dataset_name, config, _runtime=sys.modules[__name__],
    )


def extract_tree_based_importance(model, feature_names, output_dir, model_name, dataset_name, config=None):
    """Delegate to :func:`explainability_pipeline.extract_tree_based_importance` with the active runtime."""
    return explainability_pipeline.extract_tree_based_importance(
        model, feature_names, output_dir, model_name, dataset_name, config, _runtime=sys.modules[__name__],
    )


def extract_model_feature_importance(model, feature_names, output_dir, model_name, dataset_name, config=None):
    """Delegate to :func:`explainability_pipeline.extract_model_feature_importance` with the active runtime."""
    return explainability_pipeline.extract_model_feature_importance(
        model, feature_names, output_dir, model_name, dataset_name, config, _runtime=sys.modules[__name__],
    )


def generate_combined_importance_report(shap_result, lime_result, perm_result, model_result, feature_names, output_dir, model_name, dataset_name, config=None):
    """Delegate to :func:`explainability_pipeline.generate_combined_importance_report` with the active runtime."""
    return explainability_pipeline.generate_combined_importance_report(
        shap_result, lime_result, perm_result, model_result, feature_names, output_dir, model_name,
        dataset_name, config, _runtime=sys.modules[__name__],
    )


def get_explainability_dataset_label(input_path: str, execution_mode: str, config=None) -> str:
    """
    Build a mode-aware dataset label for explainability outputs.

    :param input_path: Path to the dataset file or dataset directory used in the experiment.
    :param execution_mode: Execution mode string, e.g., 'combined_files' or 'single_file'.
    :return: Constructed dataset label string suitable for directory and file names.
    """

    try:
        p = Path(input_path)  # Convert input_path to Path object for manipulations.
        base = get_dataset_name(str(input_path))  # Get base dataset name using existing function.
        parts = p.parts  # Extract path segments for post-processing.
        label = base  # Initialize label with the base dataset name.
        if execution_mode == "combined_files":  # Combined mode: derive dataset-level label.
            try:
                idx = parts.index(base)  # Locate base dataset name position in path parts.
            except ValueError:
                idx = None  # Fallback when base not present in path parts.
            if idx is not None:  # Proceed only when base was found.
                last_part = parts[-1]  # Inspect last segment to determine if it's a filename.
                is_file_like = "." in last_part  # Heuristic: dot in segment suggests a filename.
                if is_file_like:
                    remaining = parts[idx+1:-1]  # Exclude filename from remaining segments.
                else:
                    remaining = parts[idx+1:]  # Include all trailing directory parts when no file present.
                if remaining:  # If there are trailing segments, append them with underscores.
                    label = base + "_" + "_".join([seg for seg in remaining])  # Build final label by joining segments.
        else:
            label = p.stem  # Single-file mode: use filename stem as label.
        return label  # Return assembled label.
    except Exception as e:
        return Path(input_path).stem  # Fallback to stem on unexpected errors.


def run_explainability_pipeline(model, model_name, X_test, y_test, feature_names, dataset_file, feature_set, execution_mode, config=None):
    """Delegate to :func:`explainability_pipeline.run_explainability_pipeline` with the active runtime."""
    return explainability_pipeline.run_explainability_pipeline(
        model, model_name, X_test, y_test, feature_names, dataset_file, feature_set, execution_mode, config,
        _runtime=sys.modules[__name__],
    )


def copy_explainability_value(value: Any) -> Any:
    """
    Copy an explainability input value for background ownership.

    :param value: Value that should be detached from later caller mutations.
    :return: Copied value when possible, otherwise the original value.
    """

    if value is None:  # Preserve None values without allocation.
        return None  # Return None directly.
    if hasattr(value, "copy"):  # Use native copy semantics for dataframe, series, and array objects.
        try:  # Prefer pandas-style deep copy when supported.
            return value.copy(deep=True)  # Copy pandas-style objects with deep ownership.
        except TypeError:  # Fall back for numpy-style copy signatures.
            return value.copy()  # Copy numpy-style objects with native ownership.
    if isinstance(value, (list, tuple, dict)):  # Use serialization for common mutable containers.
        return pickle.loads(pickle.dumps(value))  # Return a detached serialized copy.
    return value  # Return immutable or opaque values unchanged.


def copy_explainability_model(model: Any) -> Any:
    """
    Copy fitted model state for background explainability execution.

    :param model: Fitted model object to detach from later training mutations.
    :return: Serialized copy of the fitted model.
    """

    return pickle.loads(pickle.dumps(model))  # Snapshot fitted model state before any later refit can mutate it.


def snapshot_explainability_inputs(model: Any, X_test: Any, y_test: Any, feature_names: Any, config: dict) -> Tuple[Any, Any, Any, List[Any], dict]:
    """
    Snapshot explainability inputs before dispatching background execution.

    :param model: Fitted model object for explainability.
    :param X_test: Test feature matrix for explainability.
    :param y_test: Test labels for explainability.
    :param feature_names: Feature names associated with the test feature matrix.
    :param config: Configuration dictionary used by explainability routines.
    :return: Tuple containing detached model, test data, labels, feature names, and config.
    """

    model_snapshot = copy_explainability_model(model)  # Snapshot fitted model state for background ownership.
    X_test_snapshot = copy_explainability_value(X_test)  # Copy test feature data before caller reuse or release.
    y_test_snapshot = copy_explainability_value(y_test)  # Copy test labels before caller reuse or release.
    feature_names_snapshot = list(feature_names) if feature_names is not None else []  # Snapshot feature metadata as an independent list.
    config_snapshot = pickle.loads(pickle.dumps(config))  # Snapshot configuration so later mutations do not affect queued work.
    return model_snapshot, X_test_snapshot, y_test_snapshot, feature_names_snapshot, config_snapshot  # Return the detached explainability inputs.


def execute_explainability_job(model: Any, model_name: str, X_test: Any, y_test: Any, feature_names: List[Any], dataset_file: str, feature_set: str, execution_mode: str, config: dict) -> Optional[dict]:
    """
    Run one explainability job and propagate its failures.

    :param model: Detached fitted model for explainability.
    :param model_name: Model name used for labels and filenames.
    :param X_test: Detached test feature matrix.
    :param y_test: Detached test labels.
    :param feature_names: Detached feature name list.
    :param dataset_file: Dataset file path used for output directory construction.
    :param feature_set: Feature set label used for output directory construction.
    :param execution_mode: Execution mode string used for output directory construction.
    :param config: Detached configuration dictionary used by explainability routines.
    :return: Explainability result dictionary, or None when explainability is disabled.
    """

    try:  # Run the existing explainability implementation under one failure boundary.
        return run_explainability_pipeline(model, model_name, X_test, y_test, feature_names, dataset_file, feature_set, execution_mode, config)  # Run the existing explainability pipeline.
    except Exception as e:  # Log explainability failure before propagating it.
        print(str(e))  # Print the error through the existing logging path.
        verbose_output(f"{BackgroundColors.YELLOW}Explainability failed for {model_name}: {e}{Style.RESET_ALL}", config=config)  # Log failure using the existing verbose pattern.
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send failure details through the existing Telegram exception path.
        raise  # Preserve explainability failure propagation.


def prepare_explainability_child_config(config: dict) -> dict:
    """
    Prepare a process-safe configuration snapshot for explainability.

    :param config: Configuration dictionary used by explainability routines.
    :return: Detached configuration dictionary for a child process.
    """

    config_snapshot = pickle.loads(pickle.dumps(config))  # Detach configuration before it crosses the process boundary.
    config_snapshot.setdefault("logging", {})["clean"] = False  # Prevent child logger initialization from truncating the parent log.
    return config_snapshot  # Return child-safe configuration snapshot.


def run_explainability_process(status_queue: Any, model: Any, model_name: str, X_test: Any, y_test: Any, feature_names: List[Any], dataset_file: str, feature_set: str, execution_mode: str, config: dict, runtime_process_name: Optional[str] = None) -> None:
    """
    Run explainability inside a child process and report lifecycle status.

    :param status_queue: Multiprocessing queue used to report child status.
    :param model: Detached fitted model for explainability.
    :param model_name: Model name used for labels and filenames.
    :param X_test: Detached test feature matrix.
    :param y_test: Detached test labels.
    :param feature_names: Detached feature name list.
    :param dataset_file: Dataset file path used for output directory construction.
    :param feature_set: Feature set label used for output directory construction.
    :param execution_mode: Execution mode string used for output directory construction.
    :param config: Detached configuration dictionary used by explainability routines.
    :return: None.
    """

    global CONFIG  # Allow the child process to reuse the standard CONFIG fallback.
    global logger  # Allow child logger initialization to update the module logger.
    retention_lock = None
    try:  # Initialize child-side runtime state before reporting startup.
        retention_lock = acquire_model_retention_session_lock(exclusive=False)
        if runtime_process_name is not None:  # Re-apply parent-selected runtime title inside spawned explainability children.
            set_runtime_process_name(runtime_process_name)  # Prevent spawn import fallback names from leaking into htop.
        CONFIG = config  # Set child CONFIG so existing fallback logic remains valid.
        if logger is None:  # Initialize child logging only when the child has no logger.
            initialize_logger(config=config)  # Attach child stdout and stderr to the existing log file in append mode.
        setup_telegram_bot(config=config)  # Initialize Telegram in the child when configured.
        status_queue.put({"status": "started", "pid": os.getpid(), "model_name": model_name, "feature_set": feature_set})  # Confirm successful child startup before heavy explainability begins.
        result = execute_explainability_job(model, model_name, X_test, y_test, feature_names, dataset_file, feature_set, execution_mode, config)  # Run the existing explainability pipeline without reimplementation.
        result_keys = sorted(result.keys()) if isinstance(result, dict) else []  # Summarize result shape without sending large artifacts through the queue.
        status_queue.put({"status": "success", "pid": os.getpid(), "model_name": model_name, "feature_set": feature_set, "result_keys": result_keys})  # Report successful explainability completion.
    except BaseException as e:  # Report any child failure before preserving the nonzero exit.
        status_queue.put({"status": "failure", "pid": os.getpid(), "model_name": model_name, "feature_set": feature_set, "exception_type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc()})  # Send structured child failure details to the parent.
        try:  # Preserve existing Telegram exception reporting for child failures.
            send_exception_via_telegram(type(e), e, e.__traceback__)  # Notify Telegram about the child failure.
        except Exception:  # Avoid masking the original child failure during notification.
            pass  # Preserve the original child failure.
        raise  # Preserve nonzero child process exit status.
    finally:  # Flush child logs before process exit.
        try:  # Flush child logger when it exists.
            if logger is not None:  # Verify child logger exists before flushing.
                logger.flush()  # Flush child log writes.
        except Exception:  # Avoid masking child process status during logger flush.
            pass  # Preserve the original child process status.
        finally:
            if retention_lock is not None:
                retention_lock.close()


def drain_explainability_status_queue(status_queue: Any) -> List[dict]:
    """
    Drain queued child process status messages without blocking.

    :param status_queue: Multiprocessing queue containing child status messages.
    :return: List of status dictionaries.
    """

    statuses: List[dict] = []  # Collect every available child status message.
    while True:  # Drain until the queue reports no immediately available message.
        try:  # Read one status message without blocking.
            statuses.append(status_queue.get_nowait())  # Append the available child status message.
        except queue_module.Empty:  # Stop when the queue is empty.
            break  # Leave the draining loop.
    return statuses  # Return drained status messages.


def await_explainability_process_start(process_record: dict, timeout_seconds: float, config: Optional[dict]) -> dict:
    """Delegate to :func:`explainability_pipeline.await_explainability_process_start` with the active runtime."""
    return explainability_pipeline.await_explainability_process_start(
        process_record, timeout_seconds, config, _runtime=sys.modules[__name__],
    )


def finalize_explainability_process_record(process_record: dict, config: Optional[dict], terminate: bool) -> None:
    """Delegate to :func:`explainability_pipeline.finalize_explainability_process_record` with the active runtime."""
    return explainability_pipeline.finalize_explainability_process_record(
        process_record, config, terminate, _runtime=sys.modules[__name__],
    )


def reap_finished_explainability_processes(config: Optional[dict] = None) -> None:
    """Delegate to :func:`explainability_pipeline.reap_finished_explainability_processes` with the active runtime."""
    return explainability_pipeline.reap_finished_explainability_processes(
        config, _runtime=sys.modules[__name__],
    )


def start_explainability_process(model: Any, model_name: str, X_test: Any, y_test: Any, feature_names: Any, dataset_file: str, feature_set: str, execution_mode: str, config: dict) -> dict:
    """Delegate to :func:`explainability_pipeline.start_explainability_process` with the active runtime."""
    return explainability_pipeline.start_explainability_process(
        model, model_name, X_test, y_test, feature_names, dataset_file, feature_set, execution_mode, config,
        _runtime=sys.modules[__name__],
    )


def schedule_explainability_job(model: Any, model_name: str, X_test: Any, y_test: Any, feature_names: Any, dataset_file: str, feature_set: str, execution_mode: str, config: Optional[dict], experiment_mode: str, hyperparameters_enabled: bool, training_ram_stats: Optional[dict] = None) -> Optional[dict]:
    """Delegate to :func:`explainability_pipeline.schedule_explainability_job` with the active runtime."""
    return explainability_pipeline.schedule_explainability_job(
        model, model_name, X_test, y_test, feature_names, dataset_file, feature_set, execution_mode, config,
        experiment_mode, hyperparameters_enabled, training_ram_stats, _runtime=sys.modules[__name__],
    )


def finalize_pending_explainability_jobs(config: Optional[dict] = None, terminate: bool = False) -> None:
    """Delegate to :func:`explainability_pipeline.finalize_pending_explainability_jobs` with the active runtime."""
    return explainability_pipeline.finalize_pending_explainability_jobs(
        config, terminate, _runtime=sys.modules[__name__],
    )


def get_hardware_specifications():
    """
    Returns system specs: real CPU model (Windows/Linux/macOS), physical cores,
    RAM in GB, and OS name/version.

    :return: Dictionary with keys: cpu_model, cores, ram_gb, os
    """
    
    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Fetching system specifications...{Style.RESET_ALL}"
        )
        return run_metadata.get_hardware_specifications(psutil, platform, subprocess)
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def add_hardware_column(df, columns_order, column_name="Hardware"):
    """
    Ensure a hardware description column named by `column_name` exists on `df`
    and insert it into `columns_order` immediately after `elapsed_time_s`.

    :param df: pandas.DataFrame to mutate in-place
    :param columns_order: list of canonical column names to update
    :param column_name: hardware column name to add (default: "Hardware")
    :return: None
    """
    
    try:
        try:  # Try to get hardware specifications
            hardware_specs = get_hardware_specifications()  # Get system specs
            df[column_name] = (
                hardware_specs["cpu_model"]
                + " | Cores: "
                + str(hardware_specs["cores"])
                + " | RAM: "
                + str(hardware_specs["ram_gb"])
                + " GB | OS: "
                + hardware_specs["os"]
            )  # Add hardware specs column
        except Exception:  # If fetching specs fails
            df[column_name] = None  # Add column with None values

        if column_name not in columns_order:  # If the hardware column is not already in the order list
            insert_idx = (
                (columns_order.index("elapsed_time_s") + 1) if "elapsed_time_s" in columns_order else len(columns_order)
            )  # Determine insertion index
            columns_order.insert(insert_idx, column_name)  # Insert hardware column into the desired position
            
        return df  # Return the modified DataFrame
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def coerce_runtime_seconds(value: Any) -> Optional[float]:
    """
    Convert a runtime scalar to finite seconds.

    :param value: Runtime scalar loaded from code or CSV.
    :return: Finite runtime seconds, or None when unavailable.
    """

    try:  # Normalize runtime values without inventing absent measurements.
        if value is None or bool(cast(Any, pd.isna(value))):  # Treat missing scalars as unavailable.
            return None  # Return no runtime value.
        runtime_seconds = float(value)  # Convert numeric strings and numpy scalars.
        if not math.isfinite(runtime_seconds):  # Reject NaN and infinite runtimes.
            return None  # Return no runtime value.
        return runtime_seconds  # Return finite runtime seconds.
    except Exception:  # Treat malformed runtime values as unavailable.
        return None  # Return no runtime value.


def store_runtime_phase_value(config: Optional[dict], section_name: str, key: str, value: Any) -> None:
    """
    Store one runtime phase value in the active stacking configuration.

    :param config: Runtime configuration dictionary.
    :param section_name: Stacking runtime section name.
    :param key: Runtime lookup key.
    :param value: Runtime value in seconds.
    :return: None.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    runtime_seconds = coerce_runtime_seconds(value)  # Normalize value through the shared runtime parser.
    if runtime_seconds is None:  # Leave prior values untouched when source timing is unavailable.
        return  # Return without recording unavailable timing.
    config.setdefault("stacking", {}).setdefault(section_name, {})[str(key)] = runtime_seconds  # Store current context timing under the caller key.


def read_runtime_phase_value(config: Optional[dict], section_name: str, key: str) -> Optional[float]:
    """
    Read one runtime phase value from the active stacking configuration.

    :param config: Runtime configuration dictionary.
    :param section_name: Stacking runtime section name.
    :param key: Runtime lookup key.
    :return: Runtime seconds, or None when unavailable.
    """

    if config is None:  # Use global configuration when no configuration is supplied.
        config = CONFIG  # Preserve established configuration fallback.
    value = config.get("stacking", {}).get(section_name, {}).get(str(key), None)  # Read stored runtime value for this key.
    return coerce_runtime_seconds(value)  # Return normalized runtime seconds.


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


def selected_row_runtime_seconds(row: Any, ordered_columns: List[str]) -> Optional[float]:
    """
    Resolve runtime seconds from one selected artifact row.

    :param row: Selected pandas row.
    :param ordered_columns: Timing columns in trusted priority order.
    :return: Runtime seconds, or None when unavailable.
    """

    for column in ordered_columns:  # Try only columns with code-backed phase meaning.
        if column in row.index:  # Use the first available trusted timing column.
            runtime_seconds = coerce_runtime_seconds(row.get(column, None))  # Normalize selected-row timing value.
            if runtime_seconds is not None:  # Return the first finite runtime value.
                return runtime_seconds  # Return selected timing.
    return None  # Return unavailable when no trusted timing column exists.


def record_feature_selection_runtime(config: Optional[dict], feature_set_name: str, value: Any) -> None:
    """
    Record feature-selection runtime for one selected feature-set artifact.

    :param config: Runtime configuration dictionary.
    :param feature_set_name: Human-readable feature-set name.
    :param value: Runtime value in seconds.
    :return: None.
    """

    store_runtime_phase_value(config, "feature_selection_runtime_s_by_feature_set", feature_set_runtime_key(feature_set_name), value)  # Store feature-selection timing for current dataset context.


def read_feature_selection_runtime(config: Optional[dict], feature_set_name: str) -> Optional[float]:
    """
    Read feature-selection runtime for one feature set.

    :param config: Runtime configuration dictionary.
    :param feature_set_name: Human-readable feature-set name.
    :return: Runtime seconds, zero for Full Features, or None when unavailable.
    """

    if feature_set_runtime_key(feature_set_name) == "full":  # Full features require no feature-selection artifact.
        return 0.0  # Return exact zero for full-feature mode.
    return read_runtime_phase_value(config, "feature_selection_runtime_s_by_feature_set", feature_set_runtime_key(feature_set_name))  # Read selected artifact timing.


def read_hyperparameter_runtime(config: Optional[dict], model_name: str, hyperparameters_enabled: bool, feature_set_name: Optional[str] = None) -> Optional[float]:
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
    runtime_map = config.get("stacking", {}).get("hyperparameter_optimization_runtime_s_by_model", {})  # Read timing values captured from matched HP rows.
    runtime_seconds = coerce_runtime_seconds(runtime_map.get(model_name, None))  # Prefer exact configured classifier name.
    if runtime_seconds is not None:  # Return exact-name timing when present.
        return runtime_seconds  # Return matched HP timing.
    lower_matches = [key for key in runtime_map.keys() if str(key).lower() == str(model_name).lower()]  # Reuse existing case-insensitive model matching.
    if lower_matches:  # Use first case-insensitive timing match.
        return coerce_runtime_seconds(runtime_map.get(lower_matches[0], None))  # Return case-insensitive HP timing.
    normalized_model_name = normalize(model_name)  # Reuse existing normalized classifier matching.
    normalized_matches = [key for key in runtime_map.keys() if normalize(key) == normalized_model_name]  # Reuse existing alphanumeric model matching.
    if normalized_matches:  # Use first normalized timing match.
        return coerce_runtime_seconds(runtime_map.get(normalized_matches[0], None))  # Return normalized HP timing.
    return None  # Return unavailable timing when no matched HP row supplied it.


def read_preprocessing_runtime(config: Optional[dict], preprocessing_time_s: Optional[float]) -> Optional[float]:
    """
    Resolve preprocessing runtime for one result row.

    :param config: Runtime configuration dictionary.
    :param preprocessing_time_s: Measured preprocessing seconds for this evaluation context.
    :return: Runtime seconds, or None when unavailable.
    """

    return coerce_runtime_seconds(preprocessing_time_s)  # Return only the measured current preprocessing boundary.


def build_runtime_phase_fields(config: Optional[dict], feature_set_name: str, model_name: str, hyperparameters_enabled: bool, preprocessing_time_s: Optional[float], training_ram_stats: Optional[dict]) -> dict:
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
        "preprocessing_time_s": read_preprocessing_runtime(config, preprocessing_time_s),  # Use current preprocessing timing only.
        "feature_selection_time_s": read_feature_selection_runtime(config, feature_set_name),  # Use exact selected feature artifact timing when known.
        "hyperparameter_optimization_time_s": read_hyperparameter_runtime(config, model_name, hyperparameters_enabled, feature_set_name),  # Use exact matched HP artifact timing when known.
        "training_time_s": coerce_runtime_seconds(runtime_stats.get("training_time_s", None)),  # Use direct fit timing from evaluator.
        "inference_time_s": coerce_runtime_seconds(runtime_stats.get("inference_time_s", None)),  # Use direct prediction timing from evaluator.
    }  # Return phase runtime mapping.


def export_feature_artifacts(df, file_path_obj, stacking_dir, config=None):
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
            feature_counts_df = aggregate_feature_usage(df, None)  # Aggregate feature usage from results DataFrame (None uses config)
        except ValueError as ve:
            print(f"{BackgroundColors.YELLOW}No features to aggregate: {ve}{Style.RESET_ALL}")  # Warn when no feature columns are present
            feature_counts_df = pd.DataFrame()  # Provide empty DataFrame to proceed without crashing
        except Exception as e:
            print(f"{BackgroundColors.RED}Feature aggregation failed: {e}{Style.RESET_ALL}")  # Log aggregation failure for debugging
            send_exception_via_telegram(type(e), e, e.__traceback__)  # Send aggregation error via Telegram
            feature_counts_df = pd.DataFrame()  # Provide empty DataFrame to allow downstream code to continue

        try:  # Attempt to export top-features CSV and heatmap
            path_is_directory = resolve_path_represents_directory(str(file_path_obj))  # Resolve whether artifact identity comes from a directory.
            dataset_base = build_filename_safe_dataset_identity(resolve_canonical_dataset_identity(str(file_path_obj), True)) if path_is_directory else file_path_obj.stem  # Resolve artifact filename identity by path scope.
            experiment_run = get_current_experiment_run(config)  # Resolve run metadata for feature artifacts.
            top_csv = stacking_dir / f"{dataset_base}_top_features_Run_{experiment_run}.csv"  # Build path for top-features CSV
            top_png = stacking_dir / f"{dataset_base}_top_features_Run_{experiment_run}.png"  # Build path for feature usage heatmap
            export_top_features_csv(feature_counts_df, str(top_csv), dataset_file=str(file_path_obj))  # Export aggregated feature counts to CSV
            generate_feature_usage_heatmap(feature_counts_df, str(top_png), dataset_file=str(file_path_obj))  # Generate heatmap PNG of feature usage frequencies
        except Exception as e:
            print(f"{BackgroundColors.RED}Failed to export top-features CSV or heatmap: {e}{Style.RESET_ALL}")  # Log export failure details
            send_exception_via_telegram(type(e), e, e.__traceback__)  # Notify via Telegram but do not interrupt main flow
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def get_stacking_results_csv_columns(config: Optional[dict] = None) -> List[str]:
    """
    Resolve the configured final stacking results column order.

    :param config: Configuration dictionary, or None to use the global configuration.
    :return: Ordered list of final stacking results column names.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = CONFIG  # Assign the global configuration reference.

    configured_columns = config.get("stacking", {}).get("results_csv_columns")
    columns = list(configured_columns) if isinstance(configured_columns, list) and configured_columns else list(get_default_stacking_config()["results_csv_columns"])
    if (config.get("stacking", {}).get("hpo_context") or config.get("stacking", {}).get("hpo_legacy_context")) and "hpo_parameter_sources" not in columns:
        columns.append("hpo_parameter_sources")
    return columns


def get_cache_results_csv_columns(config: Optional[dict] = None) -> List[str]:
    """
    Resolve the configured temporary cache results column order.

    :param config: Configuration dictionary, or None to use the global configuration.
    :return: Ordered list of temporary cache results column names.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = CONFIG  # Assign the global configuration reference.

    configured_columns = config.get("stacking", {}).get("cache_results_csv_columns")
    columns = list(configured_columns) if isinstance(configured_columns, list) and configured_columns else list(get_default_stacking_config()["cache_results_csv_columns"])
    if (config.get("stacking", {}).get("hpo_context") or config.get("stacking", {}).get("hpo_legacy_context")) and "hpo_parameter_sources" not in columns:
        columns.append("hpo_parameter_sources")
    return columns


def result_file_schema_is_current(
    file_path: str, expected_columns: List[str], allow_additional_columns: bool = False
) -> bool:
    """
    Return whether one stacking CSV header uses canonical columns and ordering.

    :param file_path: Stacking result or cache CSV path to inspect.
    :param expected_columns: Canonical configured column order.
    :param allow_additional_columns: Whether legitimate extra columns may follow configured columns.
    :return: True when the persisted header uses the canonical configured schema.
    """

    try:  # Read only the header row without touching persisted values.
        columns = pd.read_csv(file_path, nrows=0).columns  # Read persisted header names.
        columns = columns.str.strip().tolist()  # Normalize header names.
        legacy_columns = {"precision", "recall", "f1_score"}  # Identify obsolete aggregate metric columns.
        if legacy_columns.intersection(columns):  # Reject persisted legacy metric names.
            return False  # Require persisted canonical names only.
        if allow_additional_columns:  # Preserve legitimate final-result extension columns after configured fields.
            return columns[:len(expected_columns)] == expected_columns  # Require exact canonical prefix ordering.
        return columns == expected_columns  # Require exact cache schema ordering.
    except Exception:  # Let normal validation report unreadable or malformed files.
        return False  # Treat unreadable headers as noncanonical.


def cache_file_schema_is_current(cache_path: str, config: Optional[dict] = None) -> bool:
    """
    Return whether one cache CSV header matches the configured cache schema.

    :param cache_path: Cache CSV path to inspect.
    :param config: Configuration dictionary, or None to use the global configuration.
    :return: True when the CSV header matches the configured cache schema.
    """

    if config is None:  # Use global configuration when no configuration is provided.
        config = CONFIG  # Assign the global configuration reference.

    expected_columns = get_cache_results_csv_columns(config)  # Resolve canonical cache order.
    return result_file_schema_is_current(cache_path, expected_columns)  # Reuse stacking schema validation.


def resolve_boolean_value(value: Any, default: bool = False) -> bool:
    """
    Normalize scalar boolean-like values to a Python bool.

    :param value: Value to normalize into a boolean.
    :param default: Boolean value returned for missing or unrecognized input.
    :return: Normalized boolean value.
    """

    return result_serialization.resolve_boolean_value(value, default, pd=pd)


def has_serialized_value(value: Any) -> bool:
    """
    Determine whether a serialized metadata field carries a meaningful value.

    :param value: Serialized or native metadata value to inspect.
    :return: True when the value contains meaningful metadata, otherwise False.
    """

    return result_serialization.has_serialized_value(value, pd=pd)


def normalize_metadata_for_json(value: Any, depth: int = 0) -> Any:
    """
    Normalize metadata values into deterministic JSON-compatible structures.

    :param value: Metadata value to normalize.
    :param depth: Current recursion depth.
    :return: JSON-compatible normalized value.
    """

    return result_serialization.normalize_metadata_for_json(
        value,
        depth,
        Path=Path,
        datetime=datetime,
        json=json,
        math=math,
        normalize_metadata_for_json=normalize_metadata_for_json,
        np=np,
        pd=pd,
    )


def serialize_effective_estimator_parameters(model: Any) -> str:
    """
    Serialize effective estimator parameters into deterministic JSON.

    :param model: Estimator object whose effective parameters should be serialized.
    :return: JSON string containing normalized estimator parameters.
    """

    return result_serialization.serialize_effective_estimator_parameters(
        model,
        json=json,
        normalize_metadata_for_json=normalize_metadata_for_json,
    )


def serialize_result_hyperparameters(model_name: str, hyperparams_map: Optional[dict] = None, effective_hyperparameters: Any = None) -> Optional[str]:
    """
    Serialize row hyperparameters from the evaluated estimator or applied mapping.

    :param model_name: Configured classifier name used for mapping lookup.
    :param hyperparams_map: Optional model-name mapping of applied optimized parameters.
    :param effective_hyperparameters: Optional effective parameters read from the evaluated estimator.
    :return: JSON string with row hyperparameters, or None when no source exists.
    """

    return result_serialization.serialize_result_hyperparameters(
        model_name,
        hyperparams_map,
        effective_hyperparameters,
        json=json,
        normalize_metadata_for_json=normalize_metadata_for_json,
    )


def resolve_persisted_augmentation_ratio(experiment_mode: Any, augmentation_ratio: Any) -> Any:
    """
    Resolve the persisted augmentation ratio for one result row.

    :param experiment_mode: Experiment mode metadata for the row.
    :param augmentation_ratio: Raw augmentation ratio metadata for the row.
    :return: Numeric 0.0 for baseline rows, preserved ratio for augmented rows, or None when unavailable.
    """

    normalized_mode = str(experiment_mode or "").strip().lower()  # Normalize experiment mode text.
    if normalized_mode == "original_only":  # Detect baseline rows explicitly.
        return 0.0  # Persist baseline rows with a numeric zero ratio.

    if not has_serialized_value(augmentation_ratio):  # Preserve missing ratios only for non-baseline rows.
        return None  # Return missing ratio for validation or legacy recovery.

    try:  # Normalize numeric ratio payloads.
        return float(augmentation_ratio)  # Return numeric ratio value.
    except Exception:  # Preserve non-numeric legacy payloads without guessing.
        return augmentation_ratio  # Return original ratio payload.


def resolve_persisted_feature_selection_enabled(feature_set: Any, feature_selection_enabled: Any) -> bool:
    """
    Resolve row-level feature-selection metadata.

    :param feature_set: Effective feature-set label for the evaluated row.
    :param feature_selection_enabled: Raw feature-selection flag from caller or cache.
    :return: False for Full Features rows, otherwise the normalized caller flag.
    """

    if str(feature_set or "").strip().lower() == "full features":  # Detect the all-feature baseline mode.
        return False  # Full Features does not apply a selection strategy.

    return resolve_boolean_value(feature_selection_enabled, False)  # Preserve normalized caller semantics for non-baseline feature sets.


def resolve_persisted_data_augmentation_enabled(experiment_mode: Any, augmentation_ratio: Any, data_augmentation_enabled: Any) -> bool:
    """
    Resolve row-level data-augmentation metadata.

    :param experiment_mode: Experiment mode metadata for the row.
    :param augmentation_ratio: Augmentation ratio metadata for the row.
    :param data_augmentation_enabled: Raw data-augmentation flag from caller or cache.
    :return: Boolean indicating whether generated data was used for the row.
    """

    normalized_mode = str(experiment_mode or "").strip().lower()  # Normalize experiment mode text.
    if normalized_mode == "original_only":  # Detect baseline rows explicitly.
        return False  # Baseline rows do not use generated data.

    if normalized_mode in ("original_plus_augmented", "original_training_augmented_testing", "original_training_augmented_training"):  # Detect legacy and current augmentation rows.
        return True  # Augmented rows use generated data.

    resolved_ratio = resolve_persisted_augmentation_ratio(experiment_mode, augmentation_ratio)  # Resolve ratio for legacy rows without explicit mode.
    try:  # Interpret numeric legacy ratios when mode metadata is unavailable.
        ratio_active = float(resolved_ratio) > 0.0 if has_serialized_value(resolved_ratio) else False  # Treat only positive numeric ratios as augmented.
    except Exception:  # Fall back to payload presence for non-numeric legacy ratios.
        ratio_active = has_serialized_value(resolved_ratio)  # Treat meaningful legacy ratio payload as augmented.

    return resolve_boolean_value(data_augmentation_enabled, ratio_active)  # Preserve explicit flag when recognized, otherwise use ratio-derived semantics.


def reorder_and_annotate_dataframe(df, config=None):
    """
    Reorders DataFrame columns according to configuration and appends the hardware column.

    :param df: DataFrame containing stacking results to reorder
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Reordered DataFrame with hardware column appended at the proper position
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        column_order = get_stacking_results_csv_columns(config)  # Resolve the final results column order from configuration.
        df = add_hardware_column(df, column_order)  # Populate the hardware column before the final ordering pass.
        existing_columns = [col for col in column_order if col in df.columns]  # Select configured columns that exist in the DataFrame.
        df = df[existing_columns + [c for c in df.columns if c not in existing_columns]]  # Reorder configured columns first and preserve any extra columns after them.

        return df  # Return the reordered and annotated DataFrame
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def flatten_and_serialize_results(results_list):
    """
    Flattens result dictionaries, truncates numeric metrics, and JSON-serializes nested fields.

    :param results_list: List of result dictionaries from classifier evaluation
    :return: List of flattened and serialized row dictionaries ready for DataFrame construction
    """

    try:
        return result_serialization.flatten_and_serialize_results(
            results_list,
            has_serialized_value=has_serialized_value,
            json=json,
            normalize_metadata_for_json=normalize_metadata_for_json,
            normalize_result_feature_metadata=normalize_result_feature_metadata,
            parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
            resolve_boolean_value=resolve_boolean_value,
            resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
            resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
            resolve_persisted_feature_selection_enabled=resolve_persisted_feature_selection_enabled,
        )
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def save_stacking_results(csv_path, results_list, config=None):
    """Delegate to :func:`reporting_pipeline.save_stacking_results` with the active runtime."""
    return reporting_pipeline.save_stacking_results(
        csv_path, results_list, config, _runtime=sys.modules[__name__],
    )


def get_cache_file_path(csv_path, config=None, experiment_run: Optional[int] = None, legacy: bool = False):
    """
    Generate the cache file path for a given dataset CSV path.

    :param csv_path: Path to the dataset CSV file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :param experiment_run: Optional one-based experiment run index
    :param legacy: Whether to return the unsuffixed legacy cache filename
    :return: Path to the cache file
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Generating cache file path for: {BackgroundColors.CYAN}{csv_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        run_index = get_current_experiment_run(config) if experiment_run is None else validate_experiment_runs(experiment_run, "stacking.experiment_run")  # Resolve the active run index.
        cache_prefix = config.get("stacking", {}).get("cache_prefix", "CACHE_")  # Get cache prefix from config
        cache_results_subdir = config.get("stacking", {}).get("cache_results_subdir", "Cache_Results")  # Get cache results subdirectory from config
        path_is_directory = resolve_path_represents_directory(str(csv_path))  # Resolve whether cache identity comes from a directory.
        if path_is_directory:  # Use directory identity for combined-files cache names.
            dataset_identity = resolve_canonical_dataset_identity(str(csv_path), True)  # Resolve canonical directory identity.
            dataset_name = build_filename_safe_dataset_identity(dataset_identity)  # Build filename-safe directory identity.
            cache_filename_prefix = f"{cache_prefix.rstrip('_-')}-"  # Use hyphen delimiter for path-derived cache identity.
        else:  # Preserve single-file cache naming behavior.
            dataset_name = os.path.splitext(os.path.basename(csv_path))[0]  # Get base dataset name.
            cache_filename_prefix = cache_prefix  # Preserve configured single-file cache prefix.
        stacking_output_dir = get_stacking_output_dir(csv_path, config)  # Get stacking results directory from config-aware path resolver
        output_dir = os.path.join(stacking_output_dir, cache_results_subdir)  # Build cache directory inside the stacking results directory

        validate_output_path(stacking_output_dir, str(Path(output_dir).resolve()))  # Verify cache directory is within the stacking results directory to prevent directory traversal
        os.makedirs(output_dir, exist_ok=True)  # Ensure the cache directory exists
        cache_filename = build_experiment_run_filename(f"{cache_filename_prefix}{dataset_name}-Stacking_Classifiers_Results.csv", run_index, legacy=legacy)  # Build run-specific cache filename.
        cache_path = os.path.join(output_dir, cache_filename)  # Full cache file path

        return cache_path  # Return the cache file path
    except Exception as e:  # Catch any unexpected exceptions during cache path generation
        print(str(e))  # Log the error message for debugging
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send the exception details via Telegram for monitoring
        raise  # Re-raise the exception to allow upstream handling if necessary


def safe_load_json(val):
    """
    Safely load a JSON string if it's a string, otherwise return the value as is.
    
    :param val: The value to load as JSON if it's a string
    :return: The loaded JSON object if val is a string, None if val is Na
    """
    
    if pd.isna(val):  # Verify value is NaN before returning None
        return None  # Return None for NaN values
    
    if isinstance(val, str):  # If the value is a string, attempt to parse it as JSON
        try:  # Try to load the string as JSON
            return json.loads(val)  # Return the loaded JSON object
        except Exception:  # If parsing fails, return the original string value
            return val  # Return the original value if it's a string but not valid JSON
    
    return val  # For non-string values, return as is


def get_cache_backup_path(cache_path: str) -> str:
    """
    Resolve the sibling backup path for one cache file.

    :param cache_path: Primary cache CSV path.
    :return: Sibling backup cache path.
    """

    return f"{cache_path}.bak"  # Append the conventional backup suffix without changing the primary filename.


def get_cache_lock_path(cache_path: str) -> str:
    """
    Resolve the sibling synchronization path for one cache file.

    :param cache_path: Primary cache CSV path.
    :return: Sibling file-lock path.
    """

    return f"{cache_path}.lock"  # Append the lock suffix beside the primary and backup files.


def get_cache_thread_lock(cache_path: str) -> Any:
    """Delegate to :func:`cache_storage.get_cache_thread_lock` with the active runtime."""
    return cache_storage.get_cache_thread_lock(
        cache_path, _runtime=sys.modules[__name__],
    )


@contextmanager  # Provide deterministic lock release for every cache operation.
def cache_file_lock(cache_path: str, exclusive: bool = True) -> Any:
    """Delegate to :func:`cache_storage.cache_file_lock` with the active runtime."""
    yield from cache_storage.cache_file_lock(
        cache_path, exclusive, _runtime=sys.modules[__name__],
    )


def deserialize_cache_dataframe(df_cache: pd.DataFrame) -> dict:
    """
    Deserialize prepared cache rows into the production resume dictionary.

    :param df_cache: Prepared cache DataFrame using the canonical schema.
    :return: Dictionary mapping full resume identities to result entries.
    """

    return result_serialization.deserialize_cache_dataframe(
        df_cache,
        PHASE_RUNTIME_COLUMNS=PHASE_RUNTIME_COLUMNS,
        build_resume_cache_key=build_resume_cache_key,
        coerce_runtime_seconds=coerce_runtime_seconds,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        pd=pd,
        resolve_boolean_value=resolve_boolean_value,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        resolve_persisted_feature_selection_enabled=resolve_persisted_feature_selection_enabled,
        safe_load_json=safe_load_json,
    )


def read_validated_cache_file(cache_path: str, config: Optional[dict] = None, expected_experiment_run: Optional[int] = None) -> Tuple[pd.DataFrame, dict]:
    """Delegate to :func:`cache_storage.read_validated_cache_file` with the active runtime."""
    return cache_storage.read_validated_cache_file(
        cache_path, config, expected_experiment_run, _runtime=sys.modules[__name__],
    )


def merge_valid_cache_snapshots(primary_df: Optional[pd.DataFrame], backup_df: Optional[pd.DataFrame], config: Optional[dict] = None, expected_experiment_run: Optional[int] = None, source_path: str = "cache snapshots") -> Tuple[pd.DataFrame, dict]:
    """Delegate to :func:`cache_storage.merge_valid_cache_snapshots` with the active runtime."""
    return cache_storage.merge_valid_cache_snapshots(
        primary_df, backup_df, config, expected_experiment_run, source_path, _runtime=sys.modules[__name__],
    )


def migrate_legacy_cache_file_for_run(csv_path: str, config: Optional[dict] = None) -> None:
    """Delegate to :func:`cache_storage.migrate_legacy_cache_file_for_run` with the active runtime."""
    return cache_storage.migrate_legacy_cache_file_for_run(
        csv_path, config, _runtime=sys.modules[__name__],
    )


def load_cache_results(csv_path, config=None, notify_discovery: bool = True):  # Load cache rows with optional operator discovery notification.
    """Delegate to :func:`cache_storage.load_cache_results` with the active runtime."""
    return cache_storage.load_cache_results(
        csv_path, config, notify_discovery, _runtime=sys.modules[__name__],
    )


def remove_cache_file(csv_path, config=None):
    """Delegate to :func:`cache_storage.remove_cache_file` with the active runtime."""
    return cache_storage.remove_cache_file(
        csv_path, config, _runtime=sys.modules[__name__],
    )


def build_resume_cache_key(execution_mode_str: str, data_source_label: str, experiment_mode: str, augmentation_ratio, attack_types_combined, feature_set: str, model_name: str, hyperparameters_enabled: bool = False) -> tuple:
    """
    Build a deterministic, collision-free resume cache key for one evaluation unit.

    :param execution_mode_str: Execution mode string (e.g., 'separate_files' or 'combined_files')
    :param data_source_label: Data source label (e.g., 'Original' or 'Augmented@50%')
    :param experiment_mode: Experiment mode string (e.g., 'original_only' or 'original_training_augmented_testing')
    :param augmentation_ratio: Augmentation ratio float or None for original-only experiments
    :param attack_types_combined: List of attack type strings for combined files mode or None
    :param feature_set: Feature set name string (e.g., 'Full Features' or 'GA Features')
    :param model_name: Model name string (e.g., 'Random Forest' or 'StackingClassifier')
    :return: Hashable tuple uniquely identifying the evaluation unit across all dimensions
    """

    try:  # Build a deterministic cache key tuple from all relevant dimensions, using JSON serialization for complex fields to ensure hashability and uniqueness
        attack_key = json.dumps(sorted(str(a) for a in attack_types_combined), sort_keys=True) if attack_types_combined else "None"  # Serialize attack types deterministically or use sentinel string
        resolved_ratio = resolve_persisted_augmentation_ratio(experiment_mode, augmentation_ratio)  # Normalize baseline ratios before identity construction.
        ratio_key = str(resolved_ratio) if resolved_ratio is not None else "None"  # Serialize augmentation ratio as string or use sentinel
        hyperparameter_mode_key = "optimized" if hyperparameters_enabled else "default"  # Distinguish default and optimized evaluations so resume never crosses HP modes
        return (execution_mode_str, data_source_label, experiment_mode, ratio_key, attack_key, hyperparameter_mode_key, feature_set, model_name)  # Return tuple covering all dimensions that uniquely identify an evaluation unit
    except Exception as e:  # Catch any unexpected errors in key construction
        print(str(e))  # Log the error message for debugging
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send the exception details via Telegram for monitoring
        raise  # Re-raise the exception to allow upstream handling if necessary


def resolve_hyperparameter_mode_from_row(row: Any) -> str:
    """
    Resolve the explicit hyperparameter mode for a cache row.

    :param row: Mapping-like row containing cache metadata.
    :return: Explicit hyperparameter mode label.
    """

    mode_value = row.get("hyperparameter_mode", None)  # Read explicit HP mode when present.
    if has_serialized_value(mode_value):  # Use explicit HP mode when it carries a value.
        return str(mode_value).strip()  # Return normalized explicit HP mode text.

    enabled_value = row.get("hyperparameters_enabled", False)  # Read legacy HP boolean flag.
    enabled = resolve_boolean_value(enabled_value, False)  # Derive optimized mode from the semantic HP flag only.

    return "Optimized Hyperparameters" if enabled else "Default Hyperparameters"  # Return the resolved HP mode label.


def build_cache_identity_from_row(row: Any) -> tuple:
    """
    Build the resume identity tuple for a normalized cache row.

    :param row: Mapping-like row containing cache metadata.
    :return: Hashable resume identity tuple.
    """

    return result_serialization.build_cache_identity_from_row(
        row,
        build_resume_cache_key=build_resume_cache_key,
        resolve_hyperparameter_mode_from_row=resolve_hyperparameter_mode_from_row,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        safe_load_json=safe_load_json,
    )


def build_cached_rerun_identity_from_row(row: Any) -> tuple:
    """
    Build cached rerun identity from persisted experiment columns.

    :param row: Persisted cache row.
    :return: Hashable cached rerun identity.
    """

    fields = ("execution_mode", "data_source", "augmentation_ratio", "feature_selection_enabled", "hyperparameters_enabled", "data_augmentation_enabled", "hyperparameter_mode", "feature_set", "classifier_type", "model_name", "model")  # Preserve exact persisted rerun identity columns.
    return tuple((field, str(row.get(field, "")).strip()) for field in fields)  # Exclude run-result metadata from cached rerun identity.


def find_cached_rerun_result(task: dict, cache_dict: Optional[dict]) -> Optional[dict]:
    """
    Find persisted rerun row matching one generated task.

    :param task: Generated evaluation task.
    :param cache_dict: Persisted cached rerun rows.
    :return: Matching persisted rerun row, or None.
    """

    expected_ratio = resolve_persisted_augmentation_ratio(task["experiment_mode"], task["augmentation_ratio"])  # Normalize generated augmentation ratio to persisted form.
    expected_mode = "Optimized Hyperparameters" if task["hyperparameters_enabled"] else "Default Hyperparameters"  # Preserve generated hyperparameter mode semantics.
    expected_feature_selection = task["feature_set"] != "Full Features"  # Match existing persisted full-feature selection semantics.
    expected_augmentation = task["augmentation_ratio"] is not None  # Match existing persisted augmented-testing semantics.
    for result_entry in (cache_dict or {}).values():  # Inspect every canonical persisted rerun experiment.
        if str(result_entry.get("execution_mode", "")) != task["execution_mode"]:  # Require execution mode identity.
            continue  # Skip another execution mode.
        if str(result_entry.get("data_source", "")) != task["data_source_label"]:  # Require data source identity.
            continue  # Skip another data source.
        if resolve_persisted_augmentation_ratio(result_entry.get("experiment_mode", "original_only"), result_entry.get("augmentation_ratio")) != expected_ratio:  # Require augmentation ratio identity.
            continue  # Skip another augmentation ratio.
        if resolve_boolean_value(result_entry.get("feature_selection_enabled"), False) != expected_feature_selection:  # Require feature-selection identity.
            continue  # Skip another feature-selection mode.
        if resolve_boolean_value(result_entry.get("hyperparameters_enabled"), False) != bool(task["hyperparameters_enabled"]):  # Require hyperparameter toggle identity.
            continue  # Skip another hyperparameter toggle.
        if resolve_boolean_value(result_entry.get("data_augmentation_enabled"), False) != expected_augmentation:  # Require augmentation toggle identity.
            continue  # Skip another augmentation toggle.
        if resolve_hyperparameter_mode_from_row(result_entry) != expected_mode:  # Require hyperparameter mode identity.
            continue  # Skip another hyperparameter mode.
        if str(result_entry.get("feature_set", "")) != task["feature_set"] or str(result_entry.get("model_name", "")) != task["classifier_name"]:  # Require generated feature and classifier identity.
            continue  # Skip another feature or classifier.
        return result_entry  # Return first canonical persisted match in stable source order.
    return None  # Report no persisted rerun match.


def normalize_cache_dataframe(df: pd.DataFrame, config: Optional[dict] = None, expected_experiment_run: Optional[int] = None, source_path: str = "cache dataframe") -> pd.DataFrame:
    """
    Normalize cache rows from current and legacy temporary cache schemas.

    :param df: Cache DataFrame to normalize.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Cache DataFrame using the canonical temporary cache schema.
    """

    return result_serialization.normalize_cache_dataframe(
        df,
        config,
        expected_experiment_run,
        source_path,
        CONFIG=CONFIG,
        add_hardware_column=add_hardware_column,
        get_cache_results_csv_columns=get_cache_results_csv_columns,
        get_current_experiment_run=get_current_experiment_run,
        normalize_experiment_run_column=normalize_experiment_run_column,
        normalize_result_feature_metadata=normalize_result_feature_metadata,
        normalize_stacking_metric_columns=normalize_stacking_metric_columns,
        pd=pd,
        resolve_hyperparameter_mode_from_row=resolve_hyperparameter_mode_from_row,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        resolve_persisted_feature_selection_enabled=resolve_persisted_feature_selection_enabled,
        validate_experiment_runs=validate_experiment_runs,
    )


def deduplicate_cache_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate cache rows using the resume identity tuple.

    :param df: Normalized cache DataFrame.
    :return: Deduplicated cache DataFrame.
    """

    return result_serialization.deduplicate_cache_dataframe(
        df,
        build_cache_identity_from_row=build_cache_identity_from_row,
    )


def prepare_cache_dataframe(df: pd.DataFrame, config: Optional[dict] = None, expected_experiment_run: Optional[int] = None, source_path: str = "cache dataframe") -> pd.DataFrame:
    """
    Normalize, deduplicate, and order temporary cache rows.

    :param df: Cache DataFrame to prepare for reading or writing.
    :param config: Configuration dictionary, or None to use the global configuration.
    :param expected_experiment_run: Run index encoded by the source filename.
    :param source_path: Source CSV path used in validation errors.
    :return: Prepared cache DataFrame using the canonical schema.
    """

    normalized_df = normalize_cache_dataframe(df, config=config, expected_experiment_run=expected_experiment_run, source_path=source_path)  # Normalize current and legacy cache schemas.
    deduped_df = deduplicate_cache_dataframe(normalized_df)  # Remove duplicate rows by resume identity.
    ordered_df = deduped_df[get_cache_results_csv_columns(config)]  # Enforce canonical cache column order.

    return ordered_df  # Return prepared cache rows.


def validate_cache_result_payload(result_entry: dict, config: Optional[dict] = None) -> None:  # Validate one cache row before any disk write.
    """
    Validate that one completed atomic result can form a complete canonical cache row.

    :param result_entry: Fully computed classifier result entry.
    :param config: Configuration dictionary, or None to use the global configuration.
    :return: None.
    """

    return result_serialization.validate_cache_result_payload(
        result_entry,
        config,
        CONFIG=CONFIG,
        assert_predictive_feature_schema=assert_predictive_feature_schema,
        flatten_and_serialize_results=flatten_and_serialize_results,
        get_cache_results_csv_columns=get_cache_results_csv_columns,
        get_current_experiment_run=get_current_experiment_run,
        has_serialized_value=has_serialized_value,
        json=json,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        pd=pd,
        prepare_cache_dataframe=prepare_cache_dataframe,
    )


def sync_cache_file_data(cache_file: Any) -> None:  # Synchronize temp-file contents where the platform supports it.
    """Delegate to :func:`cache_storage.sync_cache_file_data` with the active runtime."""
    return cache_storage.sync_cache_file_data(
        cache_file, _runtime=sys.modules[__name__],
    )


def sync_cache_parent_directory(cache_path: str) -> None:  # Synchronize rename metadata where the platform supports directory descriptors.
    """Delegate to :func:`cache_storage.sync_cache_parent_directory` with the active runtime."""
    return cache_storage.sync_cache_parent_directory(
        cache_path, _runtime=sys.modules[__name__],
    )


def remove_cache_temporary_file(temporary_path: Optional[str]) -> None:
    """Delegate to :func:`cache_storage.remove_cache_temporary_file` with the active runtime."""
    return cache_storage.remove_cache_temporary_file(
        temporary_path, _runtime=sys.modules[__name__],
    )


def write_cache_dataframe_temporary(cache_path: str, cache_df: pd.DataFrame, config: Optional[dict], purpose: str, expected_experiment_run: Optional[int] = None) -> str:
    """Delegate to :func:`cache_storage.write_cache_dataframe_temporary` with the active runtime."""
    return cache_storage.write_cache_dataframe_temporary(
        cache_path, cache_df, config, purpose, expected_experiment_run, _runtime=sys.modules[__name__],
    )


def replace_cache_file_atomically(temporary_path: str, destination_path: str) -> None:
    """Delegate to :func:`cache_storage.replace_cache_file_atomically` with the active runtime."""
    return cache_storage.replace_cache_file_atomically(
        temporary_path, destination_path, _runtime=sys.modules[__name__],
    )


def persist_cache_dataframe_atomically(cache_path: str, cache_df: pd.DataFrame, primary_df: Optional[pd.DataFrame], backup_df: Optional[pd.DataFrame], config: Optional[dict] = None, expected_experiment_run: Optional[int] = None) -> None:
    """Delegate to :func:`cache_storage.persist_cache_dataframe_atomically` with the active runtime."""
    return cache_storage.persist_cache_dataframe_atomically(
        cache_path, cache_df, primary_df, backup_df, config, expected_experiment_run,
        _runtime=sys.modules[__name__],
    )


def verify_cache_result_persisted(cache_ref_file: str, resume_key: tuple, config: Optional[dict] = None) -> None:  # Verify the real resume loader can discover the written identity.
    """Delegate to :func:`cache_storage.verify_cache_result_persisted` with the active runtime."""
    return cache_storage.verify_cache_result_persisted(
        cache_ref_file, resume_key, config, _runtime=sys.modules[__name__],
    )


def persist_cache_result_entry(cache_ref_file: Optional[str], result_entry: dict, cache_dict: Optional[dict], config: Optional[dict] = None) -> None:
    """Delegate to :func:`cache_storage.persist_cache_result_entry` with the active runtime."""
    return cache_storage.persist_cache_result_entry(
        cache_ref_file, result_entry, cache_dict, config, _runtime=sys.modules[__name__],
    )


def persist_exported_model_filename(cache_ref_file: Optional[str], result_entry: dict, cache_dict: Optional[dict], exported_model_path: str, config: Optional[dict] = None) -> str:
    """Delegate to :func:`cache_storage.persist_exported_model_filename` with the active runtime."""
    return cache_storage.persist_exported_model_filename(
        cache_ref_file, result_entry, cache_dict, exported_model_path, config,
        _runtime=sys.modules[__name__],
    )


def save_cache_result_entry(csv_path: str, result_entry: dict, config=None) -> None:
    """Delegate to :func:`cache_storage.save_cache_result_entry` with the active runtime."""
    return cache_storage.save_cache_result_entry(
        csv_path, result_entry, config, _runtime=sys.modules[__name__],
    )


def get_automl_search_spaces(config: Optional[dict] = None):  # Include neural classifier searches only when explicitly enabled
    """
    Return hyperparameter search space definitions for all AutoML candidate models.

    :param config: Configuration dictionary using global CONFIG when None.
    :return: Dictionary mapping model names to their search space configurations.
    """
    
    try:
        return defaults.get_automl_search_spaces(config, CONFIG=CONFIG)
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def suggest_hyperparameters_for_model(trial, model_name, search_spaces):
    """
    Suggests hyperparameters for a given model using an Optuna trial.

    :param trial: Optuna trial object for parameter suggestion
    :param model_name: Name of the model to suggest hyperparameters for
    :param search_spaces: Dictionary of search space definitions
    :return: Dictionary of suggested hyperparameters
    """
    
    try:
        space = search_spaces.get(model_name, {})  # Get the search space for this model
        params = {}  # Initialize empty parameters dictionary

        for param_name, config in space.items():  # Iterate over each parameter definition
            param_type = config[0]  # Extract the parameter type

            if param_type == "int":  # Integer parameter
                params[param_name] = trial.suggest_int(param_name, config[1], config[2])  # Suggest integer value
            elif param_type == "float":  # Float parameter (uniform)
                params[param_name] = trial.suggest_float(param_name, config[1], config[2])  # Suggest float value
            elif param_type == "float_log":  # Float parameter (log scale)
                params[param_name] = trial.suggest_float(param_name, config[1], config[2], log=True)  # Suggest log-scaled float
            elif param_type == "categorical":  # Categorical parameter
                params[param_name] = trial.suggest_categorical(param_name, config[1])  # Suggest from categories
            elif param_type == "int_or_none":  # Integer or None parameter
                use_none = trial.suggest_categorical(f"{param_name}_none", [True, False])  # Decide whether to use None
                if use_none:  # If None is selected
                    params[param_name] = None  # Set parameter to None
                else:  # Otherwise suggest an integer
                    params[param_name] = trial.suggest_int(param_name, config[1], config[2])  # Suggest integer value

        return params  # Return the suggested parameters
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def create_model_from_params(model_name, params, config=None):
    """
    Creates a classifier instance from a model name and hyperparameters dictionary.

    :param model_name: Name of the classifier to instantiate
    :param params: Dictionary of hyperparameters to apply
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Instantiated classifier object
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        
        automl_random_state = config.get("automl", {}).get("random_state", 42)  # Get random state from config
        n_jobs = config.get("evaluation", {}).get("n_jobs", 1)  # Get n_jobs from config

        clean_params = {k: v for k, v in params.items() if not k.endswith("_none")}  # Copy params excluding _none flags

        return classifier_catalog.create_automl(
            model_name, clean_params, config, automl_random_state, n_jobs,
        )
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def automl_cross_validate_model(model, X_train, y_train, cv_folds, trial=None, config=None):
    """
    Performs stratified cross-validation on a model and returns mean F1 score.

    :param model: Classifier instance to evaluate
    :param X_train: Training features array
    :param y_train: Training target array (numpy)
    :param cv_folds: Number of cross-validation folds
    :param trial: Optional Optuna trial for intermediate reporting and pruning
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Mean cross-validated F1 score
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        
        automl_random_state = config.get("automl", {}).get("random_state", 42)  # Get random state from config

        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=automl_random_state)  # Create stratified k-fold
        f1_scores = []  # Initialize list for F1 scores

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):  # Iterate over folds
            X_fold_train = X_train[train_idx]  # Get fold training features
            y_fold_train = y_train[train_idx]  # Get fold training target
            X_fold_val = X_train[val_idx]  # Get fold validation features
            y_fold_val = y_train[val_idx]  # Get fold validation target

            model.fit(X_fold_train, y_fold_train)  # Fit model on fold training data using its internal n_jobs parallelism
            y_pred = model.predict(X_fold_val)  # Predict on fold validation data
            fold_f1 = f1_score(y_fold_val, y_pred, average="weighted", zero_division=cast(Any, 0))  # Calculate fold F1
            f1_scores.append(fold_f1)  # Append fold F1 score

            if trial is not None:  # If Optuna trial is provided
                trial.report(np.mean(f1_scores), fold_idx)  # Report intermediate value for pruning
                if trial.should_prune():  # Verify if trial should be pruned
                    raise optuna.exceptions.TrialPruned()  # Prune this trial

        return float(np.mean(f1_scores))  # Return mean F1 score across folds as Python float
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def automl_objective(trial, X_train, y_train, cv_folds, config=None):
    """
    Optuna objective function for automated model and hyperparameter selection.

    :param trial: Optuna trial object
    :param X_train: Training features array
    :param y_train: Training target array (numpy)
    :param cv_folds: Number of cross-validation folds
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Mean cross-validated F1 score (to maximize)
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        search_spaces = get_automl_search_spaces(config=config)  # Get existing spaces plus explicitly enabled neural searches
        model_names = list(search_spaces.keys())  # Get list of available model names

        model_name = trial.suggest_categorical("model_name", model_names)  # Select model type via trial
        params = suggest_hyperparameters_for_model(trial, model_name, search_spaces)  # Suggest hyperparameters

        try:  # Try to create and evaluate the model
            model = create_model_from_params(model_name, params, config=config)  # Create model instance from params
            mean_f1 = automl_cross_validate_model(model, X_train, y_train, cv_folds, trial, config=config)  # Cross-validate
            return mean_f1  # Return mean F1 score
        except optuna.exceptions.TrialPruned:  # Handle Optuna pruning
            raise  # Re-raise pruning exception
        except Exception as e:  # Handle other errors gracefully
            verbose_output(
                f"{BackgroundColors.YELLOW}AutoML trial failed for {model_name}: {e}{Style.RESET_ALL}",
                config=config,
            )  # Log the trial failure
            return 0.0  # Return zero score for failed trials
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_automl_model_search(X_train, y_train, file_path, config=None):
    """
    Runs Optuna-based AutoML model search to find optimal classifier and hyperparameters.

    :param X_train: Scaled training features (numpy array)
    :param y_train: Training target labels (numpy array)
    :param file_path: Path to the dataset file for logging
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (best_model_name, best_params, study) or (None, None, None) on failure
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        
        automl_n_trials = config.get("automl", {}).get("n_trials", 50)  # Get number of trials from config
        automl_timeout = config.get("automl", {}).get("timeout", 3600)  # Get timeout from config
        automl_cv_folds = config.get("automl", {}).get("cv_folds", 5)  # Get CV folds from config
        automl_random_state = config.get("automl", {}).get("random_state", 42)  # Get random state from config

        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Starting AutoML model search with {BackgroundColors.CYAN}{automl_n_trials}{BackgroundColors.GREEN} trials...{Style.RESET_ALL}"
        )  # Output search start message

        optuna.logging.set_verbosity(optuna.logging.WARNING)  # Suppress verbose Optuna logging

        sampler = optuna.samplers.TPESampler(seed=automl_random_state)  # Create TPE sampler with deterministic seed
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)  # Create median pruner for early stopping

        study = optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner, study_name="automl_model_search"
        )  # Create Optuna study to maximize F1 score

        objective_fn = lambda trial: automl_objective(trial, X_train, y_train, automl_cv_folds, config=config)  # Create objective wrapper
        progress = build_training_progress("AutoML", "AutoML Model Search", automl_n_trials, "Trial", heartbeat=True, config=config)  # Track genuine completed Optuna trials with between-trial heartbeats.

        def report_completed_trial(completed_study, completed_trial) -> None:  # Adapt Optuna's public completed-trial callback
            """
            Report one completed or pruned AutoML model-search trial.

            :param completed_study: Active public Optuna study.
            :param completed_trial: Public frozen trial that just finished.
            :return: None.
            """

            progress.report_unit(len(completed_study.trials))  # Derive genuine progress from trials recorded by the public study API.

        log_training_phase("AutoML", "AutoML Model Search", "Training", "Started")  # Mark Optuna trial execution as the AutoML training phase.
        with progress:  # Ensure between-trial heartbeats stop after every study outcome.
            study.optimize(objective_fn, n_trials=automl_n_trials, timeout=automl_timeout, n_jobs=1, callbacks=[report_completed_trial])  # Run unchanged optimization with one public reporting callback.
        log_training_phase("AutoML", "AutoML Model Search", "Training", "Completed")  # Mark search completion without implying later evaluation or export completion.

        completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]  # Get completed trials

        if not completed_trials:  # If no trials completed successfully
            print(
                f"{BackgroundColors.RED}AutoML model search failed: no successful trials completed.{Style.RESET_ALL}"
            )  # Output failure message
            return (None, None, None)  # Return None tuple

        best_trial = study.best_trial  # Get the best trial
        best_model_name = best_trial.params.get("model_name", "Unknown")  # Extract best model name
        best_params = {
            k: v for k, v in best_trial.params.items() if k != "model_name" and not k.endswith("_none")
        }  # Extract best params excluding model_name and _none flags

        pruned_count = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])  # Count pruned trials

        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}AutoML Best Model: {BackgroundColors.CYAN}{best_model_name}{Style.RESET_ALL}"
        )  # Output best model name
        print(
            f"{BackgroundColors.GREEN}Best CV F1 Score: {BackgroundColors.CYAN}{study.best_value}{Style.RESET_ALL}"
        )  # Output best F1 score using raw float precision
        print(
            f"{BackgroundColors.GREEN}Best Parameters: {BackgroundColors.CYAN}{best_params}{Style.RESET_ALL}"
        )  # Output best parameters
        print(
            f"{BackgroundColors.GREEN}Trials: {BackgroundColors.CYAN}{len(completed_trials)} completed, {pruned_count} pruned{Style.RESET_ALL}"
        )  # Output trial statistics

        return (best_model_name, best_params, study)  # Return best model info and study object
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def automl_stacking_objective(trial, X_train, y_train, cv_folds, candidate_models, config=None):
    """
    Optuna objective function for optimizing stacking ensemble configuration.

    :param trial: Optuna trial object
    :param X_train: Training features array
    :param y_train: Training target array (numpy)
    :param cv_folds: Number of cross-validation folds
    :param candidate_models: Dictionary mapping model names to parameter dicts
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Mean cross-validated F1 score (to maximize)
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        
        automl_random_state = config.get("automl", {}).get("random_state", 42)  # Get random state from config
        n_jobs = config.get("evaluation", {}).get("n_jobs", 1)  # Get n_jobs from config

        model_names = list(candidate_models.keys())  # Get list of candidate model names
        selected_models = []  # Initialize list for selected base learners

        for name in model_names:  # Iterate over each candidate model
            safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")  # Sanitize name for Optuna parameter
            include = trial.suggest_categorical(f"use_{safe_name}", [True, False])  # Decide whether to include this model
            if include:  # If model is selected for inclusion
                selected_models.append(name)  # Add to selected list

        if len(selected_models) < 2:  # Need at least 2 base learners for stacking
            return 0.0  # Return zero score if insufficient base learners

        meta_learner_name = trial.suggest_categorical(
            "meta_learner", ["Logistic Regression", "Random Forest", "Gradient Boosting"]
        )  # Select meta-learner type
        n_cv_splits = trial.suggest_int("stacking_cv_splits", 3, min(cv_folds, 10))  # Select CV splits for stacking

        try:  # Try to build and evaluate stacking ensemble
            estimators = []  # Initialize base estimators list
            for name in selected_models:  # Build each selected base learner
                model_params = candidate_models[name]  # Get pre-optimized parameters
                model = create_model_from_params(name, model_params, config=config)  # Create model instance
                safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")  # Sanitize estimator name
                estimators.append((safe_name, model))  # Add to estimators list

            if meta_learner_name == "Logistic Regression":  # Logistic Regression meta-learner
                meta_model = classifier_catalog.module_for("Logistic Regression").create(max_iter=1000, random_state=automl_random_state, n_jobs=n_jobs)  # Create LR meta-learner with parallel jobs
            elif meta_learner_name == "Random Forest":  # Random Forest meta-learner
                meta_model = classifier_catalog.module_for("Random Forest").create(n_estimators=50, random_state=automl_random_state, n_jobs=n_jobs)  # Create RF meta-learner
            else:  # Gradient Boosting meta-learner
                meta_model = classifier_catalog.module_for("Gradient Boosting").create(random_state=automl_random_state)  # Create GB meta-learner

            stacking = StackingClassifier(
                estimators=estimators,
                final_estimator=meta_model,
                cv=StratifiedKFold(n_splits=n_cv_splits, shuffle=True, random_state=automl_random_state),
                n_jobs=config.get("evaluation", {}).get("n_jobs", 1),
            )  # Create stacking classifier with sequential CV folds to prevent nested loky deadlock

            mean_f1 = automl_cross_validate_model(stacking, X_train, y_train, cv_folds, trial)  # Cross-validate stacking
            return mean_f1  # Return mean F1 score

        except optuna.exceptions.TrialPruned:  # Handle Optuna pruning
            raise  # Re-raise pruning exception
        except Exception as e:  # Handle other errors gracefully
            verbose_output(
                f"{BackgroundColors.YELLOW}AutoML stacking trial failed: {e}{Style.RESET_ALL}"
            )  # Log the failure
            return 0.0  # Return zero for failed trials
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_top_automl_models(study, top_n=5):
    """
    Extracts the top N unique models from an AutoML study based on F1 score.

    :param study: Completed Optuna study object
    :param top_n: Number of top models to extract
    :return: Dictionary mapping model names to their best parameters
    """
    
    try:
        completed = [
            t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
        ]  # Filter to completed trials only
        sorted_trials = sorted(completed, key=lambda t: t.value, reverse=True)  # Sort trials by score descending

        top_models = {}  # Initialize dictionary for top models

        for trial in sorted_trials:  # Iterate through sorted trials
            model_name = trial.params.get("model_name", "Unknown")  # Get model name from trial
            if model_name not in top_models:  # If this model type hasn't been added yet
                params = {
                    k: v for k, v in trial.params.items() if k != "model_name" and not k.endswith("_none")
                }  # Extract parameters
                top_models[model_name] = params  # Store best params for this model type
            if len(top_models) >= top_n:  # If we've collected enough models
                break  # Stop collecting

        return top_models  # Return dictionary of top models and their parameters
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_automl_stacking_search(X_train, y_train, model_study, file_path, config=None):
    """
    Runs Optuna-based optimization to find the best stacking ensemble configuration.

    :param X_train: Scaled training features (numpy array)
    :param y_train: Training target labels (numpy array)
    :param model_study: Completed Optuna study from model search
    :param file_path: Path to the dataset file for logging
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (best_stacking_config, stacking_study) or (None, None) on failure
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Starting AutoML stacking search with {BackgroundColors.CYAN}{config.get("automl", {}).get("stacking_trials", 20)}{BackgroundColors.GREEN} trials...{Style.RESET_ALL}"
        )  # Output search start message

        candidate_models = extract_top_automl_models(model_study, top_n=config.get("automl", {}).get("stacking_top_n", 5))  # Get top models from model search

        if len(candidate_models) < 2:  # If not enough candidate models
            print(
                f"{BackgroundColors.YELLOW}Not enough candidate models for stacking search. Need at least 2, got {len(candidate_models)}.{Style.RESET_ALL}"
            )  # Output warning
            return (None, None)  # Return None tuple

        print(
            f"{BackgroundColors.GREEN}Candidate base learners: {BackgroundColors.CYAN}{list(candidate_models.keys())}{Style.RESET_ALL}"
        )  # Output candidate models

        optuna.logging.set_verbosity(optuna.logging.WARNING)  # Suppress verbose Optuna logging

        sampler = optuna.samplers.TPESampler(seed=config.get("automl", {}).get("random_state", 42) + 1)  # Create sampler with different seed
        pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)  # Create pruner

        stacking_study = optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner, study_name="automl_stacking_search"
        )  # Create Optuna study for stacking optimization

        objective_fn = lambda trial: automl_stacking_objective(
            trial, X_train, y_train, config.get("automl", {}).get("cv_folds", 5), candidate_models
        )  # Create stacking objective wrapper
        stacking_trials = int(config.get("automl", {}).get("stacking_trials", 20))  # Resolve the exact configured Optuna stacking-trial budget.
        progress = build_training_progress("AutoML", "AutoML Stacking Search", stacking_trials, "Trial", heartbeat=True, config=config)  # Track genuine completed stacking trials with between-trial heartbeats.

        def report_completed_stacking_trial(completed_study, completed_trial) -> None:  # Adapt Optuna's public completed-trial callback
            """
            Report one completed or pruned AutoML stacking-search trial.

            :param completed_study: Active public Optuna stacking study.
            :param completed_trial: Public frozen trial that just finished.
            :return: None.
            """

            progress.report_unit(len(completed_study.trials))  # Derive genuine progress from trials recorded by the public study API.

        log_training_phase("AutoML", "AutoML Stacking Search", "Training", "Started")  # Mark stacking trial execution as a distinct AutoML training phase.
        with progress:  # Ensure between-trial heartbeats stop after every study outcome.
            stacking_study.optimize(
                objective_fn, n_trials=stacking_trials, timeout=config.get("automl", {}).get("timeout", 3600), n_jobs=1, callbacks=[report_completed_stacking_trial]
            )  # Run unchanged stacking optimization with one public reporting callback.
        log_training_phase("AutoML", "AutoML Stacking Search", "Training", "Completed")  # Mark stacking search completion before held-out evaluation.

        completed = [
            t for t in stacking_study.trials if t.state == optuna.trial.TrialState.COMPLETE
        ]  # Get completed trials

        if not completed:  # If no stacking trials completed
            print(
                f"{BackgroundColors.YELLOW}AutoML stacking search: no successful trials.{Style.RESET_ALL}"
            )  # Output warning
            return (None, None)  # Return None tuple

        best_trial = stacking_study.best_trial  # Get best stacking trial
        best_config = {
            "meta_learner": best_trial.params.get("meta_learner"),  # Best meta-learner choice
            "stacking_cv_splits": best_trial.params.get("stacking_cv_splits"),  # Best CV splits
            "base_learners": [
                name for name in candidate_models.keys()
                if best_trial.params.get(f"use_{name.replace(' ', '_').replace('(', '').replace(')', '')}", False)
            ],  # Selected base learner names
            "base_learner_params": candidate_models,  # Parameters for each base learner
            "best_cv_f1": stacking_study.best_value,  # Best CV F1 score
        }  # Build best configuration dictionary

        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}AutoML Best Stacking Config:{Style.RESET_ALL}"
        )  # Output header
        print(
            f"{BackgroundColors.GREEN}  Meta-learner: {BackgroundColors.CYAN}{best_config['meta_learner']}{Style.RESET_ALL}"
        )  # Output meta-learner
        print(
            f"{BackgroundColors.GREEN}  Base learners: {BackgroundColors.CYAN}{best_config['base_learners']}{Style.RESET_ALL}"
        )  # Output base learners
        print(
            f"{BackgroundColors.GREEN}  CV splits: {BackgroundColors.CYAN}{best_config['stacking_cv_splits']}{Style.RESET_ALL}"
        )  # Output CV splits
        print(
            f"{BackgroundColors.GREEN}  Best CV F1: {BackgroundColors.CYAN}{best_config['best_cv_f1']}{Style.RESET_ALL}"
        )  # Output best F1 using raw float precision

        return (best_config, stacking_study)  # Return best config and study
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def build_automl_stacking_model(best_config, config=None):
    """
    Builds a StackingClassifier from the best AutoML stacking configuration.

    :param best_config: Dictionary with best stacking configuration
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Configured StackingClassifier instance
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        estimators = []  # Initialize estimators list

        for name in best_config["base_learners"]:  # Iterate over selected base learners
            params = best_config["base_learner_params"].get(name, {})  # Get model parameters
            model = create_model_from_params(name, params)  # Create model instance
            safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")  # Sanitize estimator name
            estimators.append((safe_name, model))  # Add to estimators list

        meta_learner_name = best_config["meta_learner"]  # Get meta-learner name

        if meta_learner_name == "Logistic Regression":  # Logistic Regression meta-learner
            meta_model = classifier_catalog.module_for("Logistic Regression").create(max_iter=1000, random_state=config.get("automl", {}).get("random_state", 42), n_jobs=config.get("evaluation", {}).get("n_jobs", 1))  # Create LR with parallel jobs
        elif meta_learner_name == "Random Forest":  # Random Forest meta-learner
            meta_model = classifier_catalog.module_for("Random Forest").create(n_estimators=50, random_state=config.get("automl", {}).get("random_state", 42), n_jobs=config.get("evaluation", {}).get("n_jobs", 1))  # Create RF
        else:  # Gradient Boosting meta-learner
            meta_model = classifier_catalog.module_for("Gradient Boosting").create(random_state=config.get("automl", {}).get("random_state", 42))  # Create GB

        stacking_model = StackingClassifier(
            estimators=estimators,
            final_estimator=meta_model,
            cv=StratifiedKFold(
                n_splits=best_config["stacking_cv_splits"], shuffle=True, random_state=config.get("automl", {}).get("random_state", 42)
            ),
            n_jobs=config.get("evaluation", {}).get("n_jobs", 1),
        )  # Create stacking classifier with sequential CV folds to prevent nested loky deadlock

        return stacking_model  # Return configured stacking model
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def evaluate_automl_model_on_test(model, model_name, X_train, y_train, X_test, y_test, config=None):
    """
    Trains and evaluates an AutoML-selected model on the held-out test set.

    :param model: Classifier instance to evaluate
    :param model_name: Name of the model for logging
    :param X_train: Training features array
    :param y_train: Training target labels
    :param X_test: Testing features array
    :param y_test: Testing target labels
    :param config: Configuration dictionary using global CONFIG when None.
    :return: Dictionary containing all evaluation metrics
    """
    
    try:
        start_time = time.time()  # Record start time

        log_training_phase("AutoML", model_name, "Training", "Started")  # Mark full-data AutoML model training separately from evaluation.
        sys.stdout.flush()  # Flush stdout before model training to ensure logs are visible under nohup
        fit_classifier_with_progress(model, X_train, y_train, "AutoML", model_name, config=config)  # Train once with exact public units or heartbeat-only reporting.
        log_training_phase("AutoML", model_name, "Training", "Completed")  # Mark full-data fit completion without implying evaluation completion.
        log_training_phase("AutoML", model_name, "Prediction", "Started")  # Mark held-out prediction as a separate phase.
        y_pred = model.predict(X_test)  # Generate predictions on test set
        log_training_phase("AutoML", model_name, "Prediction", "Completed")  # Mark held-out prediction completion before metrics.

        elapsed = time.time() - start_time  # Calculate elapsed training time

        log_training_phase("AutoML", model_name, "Metrics", "Started")  # Mark held-out AutoML metric computation separately.
        acc, prec, rec, f1, fpr, fnr, macro_f1, per_class_f1 = compute_classification_metrics(y_test, y_pred)  # Compute canonical metrics and preserve exact encoded labels because AutoML retains no fitted original-label mapping.

        roc_auc = None  # Initialize ROC-AUC as None
        try:  # Try to compute ROC-AUC
            if hasattr(model, "predict_proba"):  # If model supports probability predictions
                y_proba = model.predict_proba(X_test)  # Get probability predictions
                if len(np.unique(y_test)) == 2:  # Separate files evaluation classification
                    roc_auc = roc_auc_score(y_test, y_proba[:, 1])  # Compute separate files evaluation ROC-AUC
                else:  # Combined files evaluation classification
                    roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")  # Compute combined files evaluation ROC-AUC
        except Exception:  # If ROC-AUC computation fails
            roc_auc = None  # Keep as None

        log_training_phase("AutoML", model_name, "Metrics", "Completed")  # Mark held-out metrics completion before reporting.

        total_seconds = int(round(elapsed))  # Reuse elapsed as total seconds for reporting
        train_seconds = total_seconds  # Reuse total seconds as training time when only one timer exists
        exec_seconds = total_seconds  # Reuse total seconds as execution time when only one timer exists
        if len(np.unique(y_test)) == 2:  # Determine evaluation mode from label cardinality when CONFIG not available
            evaluation_mode = "SeparateFiles"  # Use SeparateFiles for binary classification
        else:  # For multiclass predictions
            evaluation_mode = "MultiClass"  # Use MultiClass for multi-class evaluation
        msg = f"{BackgroundColors.GREEN}{model_name}: Mode {evaluation_mode} | Weighted F1-Score {BackgroundColors.CYAN}{f1}{BackgroundColors.GREEN} | Macro F1-Score: {BackgroundColors.CYAN}{macro_f1}{BackgroundColors.GREEN} | Accuracy: {BackgroundColors.CYAN}{acc}{BackgroundColors.GREEN} | Weighted Precision: {BackgroundColors.CYAN}{prec}{BackgroundColors.GREEN} | Weighted Recall: {BackgroundColors.CYAN}{rec}{BackgroundColors.GREEN} | FPR: {BackgroundColors.CYAN}{fpr}{BackgroundColors.GREEN} | FNR: {BackgroundColors.CYAN}{fnr}{BackgroundColors.GREEN} | Training Time: {BackgroundColors.CYAN}{int(train_seconds)}s{BackgroundColors.GREEN} | Execution Time: {BackgroundColors.CYAN}{int(exec_seconds)}s{BackgroundColors.GREEN} | Total Time: {BackgroundColors.CYAN}{calculate_execution_time(elapsed)} ({total_seconds}s){Style.RESET_ALL}"  # Report explicit averaging semantics.
        print(msg)  # Output test results to console
        send_telegram_message(TELEGRAM_BOT, msg)  # Send identical message to Telegram for remote monitoring of ratio experiment results

        return {  # Build and return metrics dictionary
            "accuracy": acc,  # Accuracy value
            "weighted_precision": prec,  # Support-weighted precision value.
            "weighted_recall": rec,  # Support-weighted recall value.
            "weighted_f1_score": f1,  # Authoritative support-weighted F1 value.
            "macro_f1_score": macro_f1,  # Unweighted mean per-class F1 value.
            "per_class_f1_scores": per_class_f1,  # Deterministic JSON over exact evaluated encoded labels.
            "roc_auc": roc_auc,  # ROC-AUC value
            "fpr": fpr,  # False positive rate
            "fnr": fnr,  # False negative rate
            "elapsed_time_s": int(round(elapsed)),  # Elapsed time in seconds
        }  # Return metrics dictionary
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def export_automl_search_history(study, output_dir, study_name, dataset_file=None):
    """
    Exports the Optuna study trial history to a CSV file.

    :param study: Completed Optuna study object
    :param output_dir: Directory path for saving the export file
    :param study_name: Name prefix for the output file
    :return: Path to the exported CSV file
    """
    
    try:
        if dataset_file is not None:
            stacking_output_dir = get_stacking_output_dir(dataset_file, CONFIG)
        else:
            fa_parent = None
            for p in Path(output_dir).parents:
                if p.name == "Feature_Analysis":
                    fa_parent = str(p)
                    break
            if fa_parent is None:
                raise RuntimeError("Cannot derive Feature_Analysis root from output_dir for safe write")
            stacking_output_dir = str((Path(fa_parent).parent / CONFIG.get("stacking", {}).get("results_dir")).resolve())
        validate_output_path(stacking_output_dir, str(Path(output_dir)))
        os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

        trials_data = []  # Initialize list for trial data

        for trial in study.trials:  # Iterate over all trials
            trial_entry = {  # Build entry for this trial
                "trial_number": trial.number,  # Trial index number
                "value": trial.value if trial.value is not None else None,  # Objective value (F1 score)
                "state": trial.state.name,  # Trial state (COMPLETE, PRUNED, FAIL)
                "duration_s": (
                    trial.duration.total_seconds() if trial.duration else None
                ),  # Trial duration in seconds
            }  # Build basic trial entry
            trial_entry.update(trial.params)  # Add trial parameters to entry
            trials_data.append(trial_entry)  # Append to trials data list

        df = pd.DataFrame(trials_data)  # Convert trials data to DataFrame
        output_path = os.path.join(output_dir, f"{study_name}_search_history.csv")  # Build output file path
        generate_csv_and_image(df, output_path, is_visualizable=True, index=False)  # Save to CSV and generate PNG image

        print(
            f"{BackgroundColors.GREEN}AutoML search history exported to: {BackgroundColors.CYAN}{output_path}{Style.RESET_ALL}"
        )  # Output export confirmation

        return output_path  # Return the output file path
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def export_automl_best_config(best_model_name, best_params, test_metrics, stacking_config, output_dir, feature_names, dataset_file=None):
    """
    Exports the best AutoML configuration and metrics to a JSON file.

    :param best_model_name: Name of the best model found
    :param best_params: Best hyperparameters dictionary
    :param test_metrics: Test set evaluation metrics dictionary
    :param stacking_config: Best stacking configuration dictionary (or None)
    :param output_dir: Directory path for saving the export file
    :param feature_names: List of feature names used
    :return: Path to the exported JSON file
    """
    
    try:
        if dataset_file is not None:
            stacking_output_dir = get_stacking_output_dir(dataset_file, CONFIG)
        else:
            fa_parent = None
            for p in Path(output_dir).parents:
                if p.name == "Feature_Analysis":
                    fa_parent = str(p)
                    break
            if fa_parent is None:
                raise RuntimeError("Cannot derive Feature_Analysis root from output_dir for safe write")
            stacking_output_dir = str((Path(fa_parent).parent / CONFIG.get("stacking", {}).get("results_dir")).resolve())
        validate_output_path(stacking_output_dir, str(Path(output_dir)))
        os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

        export_config = {  # Build configuration export dictionary
            "best_individual_model": {  # Best individual model section
                "model_name": best_model_name,  # Model name
                "hyperparameters": best_params,  # Model hyperparameters
                "test_metrics": {
                    k: v if not (isinstance(v, (int, float)) and v is None) else v
                    for k, v in test_metrics.items()
                },  # Test metrics preserved with raw numeric precision
            },
            "best_stacking_config": stacking_config,  # Stacking configuration (may be None)
            "automl_settings": {  # AutoML settings used
                "n_trials": CONFIG.get("automl", {}).get("n_trials", 50),  # Number of model search trials
                "stacking_trials": CONFIG.get("automl", {}).get("stacking_trials", 20),  # Number of stacking search trials
                "cv_folds": CONFIG.get("automl", {}).get("cv_folds", 5),  # Cross-validation folds
                "timeout_s": CONFIG.get("automl", {}).get("timeout", 3600),  # Timeout in seconds
                "random_state": CONFIG.get("automl", {}).get("random_state", 42),  # Random seed used
            },
            "feature_names": feature_names,  # Features used in training
            "n_features": len(feature_names),  # Number of features
        }  # Build complete config dictionary

        output_path = os.path.join(output_dir, CONFIG.get("automl", {}).get("results_filename", "AutoML_Results.csv").replace(".csv", "_best_config.json"))  # Build output path

        if dataset_file is not None:
            stacking_output_dir = get_stacking_output_dir(dataset_file, CONFIG)
        else:
            fa_parent = None
            for p in Path(output_path).parents:
                if p.name == "Feature_Analysis":
                    fa_parent = str(p)
                    break
            if fa_parent is None:
                raise RuntimeError("Cannot derive Feature_Analysis root from output_path for safe write")
            stacking_output_dir = str((Path(fa_parent).parent / CONFIG.get("stacking", {}).get("results_dir")).resolve())
        validate_output_path(stacking_output_dir, output_path)

        with open(output_path, "w", encoding="utf-8") as f:  # Open file for writing
            json.dump(export_config, f, indent=2, default=str)  # Write JSON with indentation

        print(
            f"{BackgroundColors.GREEN}AutoML best configuration exported to: {BackgroundColors.CYAN}{output_path}{Style.RESET_ALL}"
        )  # Output export confirmation

        return output_path  # Return the output file path
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def export_automl_best_model(model, scaler, output_dir, model_name, feature_names, dataset_file=None):
    """
    Exports the best AutoML model and scaler to disk using joblib.

    :param model: Trained best model instance
    :param scaler: Fitted StandardScaler instance
    :param output_dir: Directory path for saving model files
    :param model_name: Name of the model for file naming
    :param feature_names: List of feature names for metadata
    :return: Tuple (model_path, scaler_path)
    """
    
    try:
        os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists

        safe_name = re.sub(r'[\\/*?:"<>|() ]', "_", str(model_name))  # Sanitize model name for filename
        model_path = os.path.join(output_dir, f"AutoML_best_{safe_name}_model.joblib")  # Build model file path
        scaler_path = os.path.join(output_dir, f"AutoML_best_{safe_name}_scaler.joblib")  # Build scaler file path

        if dataset_file is not None:
            stacking_output_dir = get_stacking_output_dir(dataset_file, CONFIG)
        else:
            fa_parent = None
            for p in Path(output_dir).parents:
                if p.name == "Feature_Analysis":
                    fa_parent = str(p)
                    break
            if fa_parent is None:
                raise RuntimeError("Cannot derive Feature_Analysis root from output_dir for safe write")
            stacking_output_dir = str((Path(fa_parent).parent / CONFIG.get("stacking", {}).get("results_dir")).resolve())
        validate_output_path(stacking_output_dir, model_path)
        dump(model, model_path)  # Export model to disk

        if scaler is not None:  # If scaler is provided
            validate_output_path(stacking_output_dir, scaler_path)
            dump(scaler, scaler_path)  # Export scaler to disk

        meta_path = os.path.join(output_dir, f"AutoML_best_{safe_name}_meta.json")  # Build metadata file path
        meta = {  # Build metadata dictionary
            "model_name": model_name,  # Model name
            "features": feature_names,  # Feature names used
            "n_features": len(feature_names),  # Number of features
        }  # Metadata content

        validate_output_path(stacking_output_dir, meta_path)
        with open(meta_path, "w", encoding="utf-8") as f:  # Open metadata file
            json.dump(meta, f, indent=2)  # Write metadata JSON

        print(
            f"{BackgroundColors.GREEN}AutoML best model exported to: {BackgroundColors.CYAN}{model_path}{Style.RESET_ALL}"
        )  # Output export confirmation

        return (model_path, scaler_path)  # Return file paths
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def build_automl_results_list(best_model_name, best_params, individual_metrics, stacking_metrics, stacking_config, file_path, feature_names, n_train, n_test, config=None):
    """
    Builds the results list for AutoML CSV export matching existing results format.

    :param best_model_name: Name of the best individual model
    :param best_params: Best hyperparameters for the individual model
    :param individual_metrics: Metrics from individual model test evaluation
    :param stacking_metrics: Metrics from stacking model test evaluation (or None)
    :param stacking_config: Best stacking configuration (or None)
    :param file_path: Path to the dataset file
    :param feature_names: List of feature names
    :param n_train: Number of training samples
    :param n_test: Number of test samples
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of result dictionaries for CSV export
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        results = []  # Initialize results list
        path_is_directory = resolve_path_represents_directory(str(file_path))  # Resolve whether AutoML identity comes from a directory.
        dataset_identity = resolve_canonical_dataset_identity(str(file_path), True) if path_is_directory else os.path.relpath(file_path)  # Resolve AutoML result-row dataset identity by path scope.

        individual_entry = {  # Build individual model result entry
            "model": best_model_name,  # Model class name
            "dataset": dataset_identity,  # Store resolved AutoML dataset identity.
            "feature_set": "AutoML",  # Feature set label
            "classifier_type": "AutoML_Individual",  # Classifier type
            "model_name": f"AutoML_{best_model_name}",  # Prefixed model name
            "data_source": "Original",  # Data source label
            "experiment_id": None,  # No experiment ID for standalone AutoML runs
            "experiment_mode": "original_only",  # AutoML runs on original data only
            "augmentation_ratio": resolve_persisted_augmentation_ratio("original_only", None),  # Persist AutoML baseline ratio as numeric zero.
            "n_features": len(feature_names),  # Number of features
            "n_samples_train": n_train,  # Training sample count
            "n_samples_test": n_test,  # Test sample count
            "accuracy": individual_metrics["accuracy"],  # Accuracy as raw float
            "weighted_precision": individual_metrics["weighted_precision"],  # Support-weighted precision as raw float.
            "weighted_recall": individual_metrics["weighted_recall"],  # Support-weighted recall as raw float.
            "weighted_f1_score": individual_metrics["weighted_f1_score"],  # Authoritative support-weighted F1 as raw float.
            "macro_f1_score": individual_metrics["macro_f1_score"],  # Macro F1 as raw float.
            "per_class_f1_scores": individual_metrics["per_class_f1_scores"],  # Deterministic per-class F1 JSON.
            "fpr": individual_metrics["fpr"],  # False positive rate as raw float
            "fnr": individual_metrics["fnr"],  # False negative rate as raw float
            "elapsed_time_s": individual_metrics["elapsed_time_s"],  # Elapsed time
            "cv_method": f"Optuna({config.get("automl", {}).get("n_trials", 50)} trials, {config.get("automl", {}).get("cv_folds", 5)}-fold CV)",  # CV method description
            "top_features": json.dumps(feature_names),  # Feature names as JSON
            "rfe_ranking": None,  # No RFE ranking for AutoML
            "hyperparameters": json.dumps(normalize_metadata_for_json(best_params), sort_keys=True, allow_nan=False),  # Hyperparameters as deterministic valid JSON.
            "features_list": feature_names,  # Feature names list
        }  # Individual model result entry
        results.append(individual_entry)  # Add to results list

        if stacking_metrics is not None and stacking_config is not None:  # If stacking results are available
            stacking_entry = {  # Build stacking result entry
                "model": "StackingClassifier",  # Model class name
                "dataset": dataset_identity,  # Store resolved AutoML dataset identity.
                "feature_set": "AutoML",  # Feature set label
                "classifier_type": "AutoML_Stacking",  # Classifier type
                "model_name": "AutoML_StackingClassifier",  # Prefixed model name
                "data_source": "Original",  # Data source label
                "experiment_id": None,  # No experiment ID for standalone AutoML runs
                "experiment_mode": "original_only",  # AutoML runs on original data only
                "augmentation_ratio": resolve_persisted_augmentation_ratio("original_only", None),  # Persist AutoML baseline ratio as numeric zero.
                "n_features": len(feature_names),  # Number of features
                "n_samples_train": n_train,  # Training sample count
                "n_samples_test": n_test,  # Test sample count
                "accuracy": stacking_metrics["accuracy"],  # Accuracy as raw float
                "weighted_precision": stacking_metrics["weighted_precision"],  # Support-weighted precision as raw float.
                "weighted_recall": stacking_metrics["weighted_recall"],  # Support-weighted recall as raw float.
                "weighted_f1_score": stacking_metrics["weighted_f1_score"],  # Authoritative support-weighted F1 as raw float.
                "macro_f1_score": stacking_metrics["macro_f1_score"],  # Macro F1 as raw float.
                "per_class_f1_scores": stacking_metrics["per_class_f1_scores"],  # Deterministic per-class F1 JSON.
                "fpr": stacking_metrics["fpr"],  # False positive rate as raw float
                "fnr": stacking_metrics["fnr"],  # False negative rate as raw float
                "elapsed_time_s": stacking_metrics["elapsed_time_s"],  # Elapsed time
                "cv_method": f"Optuna({config.get("automl", {}).get("stacking_trials", 20)} trials, {config.get("automl", {}).get("cv_folds", 5)}-fold CV)",  # CV method description
                "top_features": json.dumps(feature_names),  # Feature names as JSON
                "rfe_ranking": None,  # No RFE ranking for AutoML
                "hyperparameters": json.dumps(normalize_metadata_for_json(stacking_config), sort_keys=True, allow_nan=False),  # Stacking config as deterministic valid JSON.
                "features_list": feature_names,  # Feature names list
            }  # Stacking result entry
            results.append(stacking_entry)  # Add stacking to results list

        return results  # Return results list
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def save_automl_results(csv_path, results_list, config=None):
    """
    Saves AutoML results to a dedicated CSV file in the Feature_Analysis/AutoML directory.

    :param csv_path: Path to the original dataset CSV file
    :param results_list: List of result dictionaries to save
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        if not results_list:  # If no results to save
            return  # Exit early

        dataset_root = resolve_dataset_root_path(str(csv_path))  # Resolve AutoML output root from file or directory input.
        automl_dir = dataset_root / "Feature_Analysis" / "AutoML"  # Build AutoML output directory from dataset root.
        os.makedirs(automl_dir, exist_ok=True)  # Ensure directory exists
        output_path = automl_dir / config.get("automl", {}).get("results_filename", "AutoML_Results.csv")  # Build output file path

        df = pd.DataFrame(results_list)  # Convert results to DataFrame
        column_order = list(config.get("stacking", {}).get("results_csv_columns", []))  # Use canonical column ordering
        existing_columns = [col for col in column_order if col in df.columns]  # Filter to existing columns
        df = df[existing_columns + [c for c in df.columns if c not in existing_columns]]  # Reorder columns

        df = add_hardware_column(df, existing_columns)  # Add hardware specifications column

        generate_csv_and_image(df, str(output_path), is_visualizable=True, index=False, encoding="utf-8")  # Save AutoML results CSV and generate PNG image

        print(
            f"\n{BackgroundColors.GREEN}AutoML results saved to: {BackgroundColors.CYAN}{output_path}{Style.RESET_ALL}"
        )  # Output save confirmation
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_automl_stacking_phase(X_train_scaled, y_train_arr, X_test_scaled, y_test_arr, model_study, file, config=None):
    """
    Run AutoML stacking search and evaluation phase if stacking trials are enabled.

    :param X_train_scaled: Scaled training features
    :param y_train_arr: Training target as numpy array
    :param X_test_scaled: Scaled test features
    :param y_test_arr: Test target as numpy array
    :param model_study: Optuna study from model search phase
    :param file: Path to the dataset file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple of (stacking_config, stacking_metrics, stacking_study)
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        stacking_config = None  # Initialize stacking config as None
        stacking_metrics = None  # Initialize stacking metrics as None
        stacking_study = None  # Initialize stacking study as None

        if config.get("automl", {}).get("stacking_trials", 20) > 0:  # If stacking search is enabled
            stacking_config, stacking_study = run_automl_stacking_search(
                X_train_scaled, y_train_arr, model_study, file, config=config
            )  # Run stacking search optimization

            if stacking_config is not None:  # If stacking search succeeded
                best_stacking_model = build_automl_stacking_model(stacking_config, config=config)  # Build best stacking model

                print(
                    f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Evaluating AutoML best stacking model on test set...{Style.RESET_ALL}"
                )  # Output evaluation message

                stacking_metrics = evaluate_automl_model_on_test(
                    best_stacking_model, "AutoML_Stacking", X_train_scaled, y_train_arr, X_test_scaled, y_test_arr, config=config
                )  # Evaluate stacking model on test set

        return stacking_config, stacking_metrics, stacking_study  # Return stacking results tuple
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def export_automl_pipeline_artifacts(model_study, stacking_study, stacking_config, stacking_metrics, best_model_name, best_params, individual_metrics, best_individual_model, scaler, file, feature_names, X_train_scaled, y_train_arr, automl_output_dir, config=None):
    """
    Export all AutoML pipeline artifacts including search history, configs, and models.

    :param model_study: Optuna study from model search phase
    :param stacking_study: Optuna study from stacking search phase or None
    :param stacking_config: Best stacking configuration or None
    :param stacking_metrics: Stacking evaluation metrics or None
    :param best_model_name: Name of the best individual model
    :param best_params: Best individual model parameters
    :param individual_metrics: Individual model evaluation metrics
    :param best_individual_model: Best individual model instance
    :param scaler: Fitted scaler for feature transformation
    :param file: Path to the dataset file
    :param feature_names: List of feature column names
    :param X_train_scaled: Scaled training features
    :param y_train_arr: Training target as numpy array
    :param automl_output_dir: Output directory for AutoML artifacts
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        export_automl_search_history(model_study, automl_output_dir, "model_search", dataset_file=file)  # Export model search history

        if stacking_study is not None:  # If stacking study exists
            export_automl_search_history(stacking_study, automl_output_dir, "stacking_search", dataset_file=file)  # Export stacking search history

        export_automl_best_config(
            best_model_name, best_params, individual_metrics, stacking_config, automl_output_dir, feature_names, dataset_file=file
        )  # Export best configuration to file

        log_training_phase("AutoML", best_model_name, "Model export", "Started")  # Mark best individual model export separately from training and metrics.
        export_automl_best_model(
            best_individual_model, scaler, automl_output_dir, best_model_name, feature_names, dataset_file=file
        )  # Export best individual model to file
        log_training_phase("AutoML", best_model_name, "Model export", "Completed")  # Mark best individual model export completion.

        if stacking_config is not None and stacking_metrics is not None:  # If stacking was successful
            log_training_phase("AutoML", "AutoML_Stacking", "Model preparation", "Started")  # Mark final stacking artifact reconstruction separately.
            best_stacking_model_final = build_automl_stacking_model(stacking_config, config=config)  # Rebuild stacking model for export
            log_training_phase("AutoML", "AutoML_Stacking", "Model preparation", "Completed")  # Mark final stacking artifact preparation before its required fit.
            log_training_phase("AutoML", "AutoML_Stacking", "Training", "Started")  # Mark the existing full-data export fit separately.
            sys.stdout.flush()  # Flush stdout before stacking training to ensure logs are visible under nohup
            fit_classifier_with_progress(best_stacking_model_final, X_train_scaled, y_train_arr, "AutoML", "AutoML_Stacking", config=config)  # Preserve the existing single full-data stacking fit with heartbeat reporting.
            log_training_phase("AutoML", "AutoML_Stacking", "Training", "Completed")  # Mark export fit completion before model persistence.
            log_training_phase("AutoML", "AutoML_Stacking", "Model export", "Started")  # Mark final stacking model export separately.
            export_automl_best_model(
                best_stacking_model_final, scaler, automl_output_dir, "AutoML_Stacking", feature_names, dataset_file=file
            )  # Export best stacking model to file
            log_training_phase("AutoML", "AutoML_Stacking", "Model export", "Completed")  # Mark final stacking model export completion.
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_automl_model_search_and_eval(X_train_scaled, y_train_arr, X_test_scaled, y_test_arr, file):
    """
    Executes AutoML phase 1 model search, instantiates the best model, and evaluates it on the test set.

    :param X_train_scaled: Scaled training feature matrix
    :param y_train_arr: Training target labels as numpy array
    :param X_test_scaled: Scaled test feature matrix
    :param y_test_arr: Test target labels as numpy array
    :param file: Path to the dataset file for logging context
    :return: Tuple (best_model_name, best_params, model_study, best_individual_model, individual_metrics) or None if search fails
    """

    try:
        best_model_name, best_params, model_study = run_automl_model_search(X_train_scaled, y_train_arr, file)  # Run Optuna-based model search to find best model and hyperparameters

        if best_model_name is None:  # If model search found no valid model
            print(
                f"{BackgroundColors.RED}AutoML pipeline aborted: model search failed.{Style.RESET_ALL}"
            )  # Output failure message to terminal
            return None  # Signal caller to abort pipeline

        best_individual_model = create_model_from_params(best_model_name, best_params)  # Instantiate best model using found parameters

        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Evaluating AutoML best individual model on test set...{Style.RESET_ALL}"
        )  # Output evaluation start message

        individual_metrics = evaluate_automl_model_on_test(
            best_individual_model, best_model_name, X_train_scaled, y_train_arr, X_test_scaled, y_test_arr
        )  # Evaluate the instantiated best individual model on the held-out test set

        return (best_model_name, best_params, model_study, best_individual_model, individual_metrics)  # Return all search and evaluation artifacts
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def prepare_automl_training_data(df, config=None):
    """
    Extracts features and target from DataFrame, validates class count, scales and splits data for AutoML.

    :param df: Preprocessed DataFrame with numeric features and a target in the last column
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (X_train_scaled, X_test_scaled, y_train_arr, y_test_arr, scaler) or None if target has fewer than 2 classes
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        X_full = df.select_dtypes(include=np.number).iloc[:, :-1]  # Extract all numeric columns except the last as features
        y = df.iloc[:, -1]  # Extract the last column as the target

        if len(np.unique(y)) < 2:  # If target has fewer than 2 unique classes
            print(
                f"{BackgroundColors.RED}AutoML: Target has only one class. Skipping.{Style.RESET_ALL}"
            )  # Output single-class error message
            return None  # Signal caller to abort the pipeline

        X_train_scaled, X_test_scaled, y_train, y_test, scaler, _ = scale_and_split(X_full, y, config=config)  # Scale features and split into train/test sets

        y_train_arr = np.asarray(y_train)  # Convert training target to numpy array for model compatibility
        y_test_arr = np.asarray(y_test)  # Convert test target to numpy array for model compatibility

        return (X_train_scaled, X_test_scaled, y_train_arr, y_test_arr, scaler)  # Return prepared training data tuple
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def print_automl_pipeline_header(file):
    """
    Prints the formatted header block for the AutoML pipeline execution.

    :param file: Path to the dataset file whose basename is shown in the header
    :return: None
    """

    try:
        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.CYAN}{'='*80}{Style.RESET_ALL}"
        )  # Print top separator line
        print(
            f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}AutoML Pipeline - {BackgroundColors.CYAN}{os.path.basename(file)}{Style.RESET_ALL}"
        )  # Print pipeline title with dataset filename
        print(
            f"{BackgroundColors.BOLD}{BackgroundColors.CYAN}{'='*80}{Style.RESET_ALL}\n"
        )  # Print bottom separator line
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_automl_pipeline(file, df, feature_names, data_source_label="Original", config=None):
    """
    Runs the complete AutoML pipeline: model search, stacking optimization, evaluation, and export.

    :param file: Path to the dataset file being processed
    :param df: Preprocessed DataFrame with features and target
    :param feature_names: List of feature column names
    :param data_source_label: Label identifying the data source
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dictionary containing AutoML results, or None on failure
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        print_automl_pipeline_header(file)  # Print AutoML pipeline header with dataset filename

        automl_start = time.time()  # Record pipeline start time

        log_training_phase("AutoML", "AutoML", "Model preparation", "Started")  # Mark AutoML split and scaling preparation separately from trials.
        training_data = prepare_automl_training_data(df, config=config)  # Prepare scaled training and test splits, returns None for single-class targets
        if training_data is None:  # If preparation failed due to insufficient classes
            log_training_phase("AutoML", "AutoML", "Model preparation", "Skipped (insufficient classes)")  # Close the preparation phase truthfully before early return.
            return None  # Abort pipeline early

        X_train_scaled, X_test_scaled, y_train_arr, y_test_arr, scaler = training_data  # Unpack prepared training data tuple
        log_training_phase("AutoML", "AutoML", "Model preparation", "Completed")  # Mark AutoML preparation completion before trial execution.

        send_telegram_message(TELEGRAM_BOT, f"Starting AutoML pipeline for {os.path.basename(file)}")  # Notify via Telegram

        search_result = run_automl_model_search_and_eval(X_train_scaled, y_train_arr, X_test_scaled, y_test_arr, file)  # Run model search and evaluate the best individual model
        if search_result is None:  # If model search or evaluation failed
            return None  # Abort pipeline

        best_model_name, best_params, model_study, best_individual_model, individual_metrics = search_result  # Unpack search and evaluation results

        stacking_config, stacking_metrics, stacking_study = run_automl_stacking_phase(
            X_train_scaled, y_train_arr, X_test_scaled, y_test_arr, model_study, file, config=config
        )  # Phase 2: Run stacking search and evaluation if enabled

        dataset_root = resolve_dataset_root_path(str(file))  # Resolve AutoML artifact root from file or directory input.
        automl_output_dir = str(dataset_root / "Feature_Analysis" / "AutoML")  # Build AutoML output directory from dataset root.

        export_automl_pipeline_artifacts(
            model_study, stacking_study, stacking_config, stacking_metrics,
            best_model_name, best_params, individual_metrics, best_individual_model,
            scaler, file, feature_names, X_train_scaled, y_train_arr, automl_output_dir, config=config,
        )  # Export all AutoML artifacts (search history, config, models)

        results_list = build_automl_results_list(
            best_model_name, best_params, individual_metrics, stacking_metrics, stacking_config,
            file, feature_names, len(y_train_arr), len(y_test_arr), config=config
        )  # Build results list for CSV

        save_automl_results(file, results_list, config=config)  # Save AutoML results to CSV
        log_training_phase("AutoML", "AutoML", "Cache persistence", "Skipped (AutoML uses result export)")  # Record that AutoML has no classifier resume-cache write path.
        log_training_phase("AutoML", "AutoML", "Explainability", "Skipped (not used by AutoML)")  # Record that this AutoML pipeline has no explainability phase.

        automl_elapsed = time.time() - automl_start  # Calculate total AutoML pipeline time

        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}AutoML pipeline completed in {BackgroundColors.CYAN}{calculate_execution_time(0, automl_elapsed)}{Style.RESET_ALL}"
        )  # Output completion message

        send_telegram_message(
            TELEGRAM_BOT, f"AutoML pipeline completed for {os.path.basename(file)} in {calculate_execution_time(0, automl_elapsed)}. Best model: {best_model_name} (weighted F1: {individual_metrics['weighted_f1_score']})"
        )  # Send Telegram notification with authoritative weighted F1.

        return {  # Return AutoML results summary
            "best_model_name": best_model_name,  # Best model name
            "best_params": best_params,  # Best parameters
            "individual_metrics": individual_metrics,  # Individual model metrics
            "stacking_config": stacking_config,  # Stacking configuration
            "stacking_metrics": stacking_metrics,  # Stacking metrics
        }  # Return results dictionary
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def sanitize_and_verify_feature_selections(ga_selected_features, rfe_selected_features, extra_trees_selected_features, feature_names, config=None):  # Sanitize selector artifacts before matrix slicing
    """
    Sanitize and verify GA, RFE, and Extra Trees feature selections against available features.

    :param ga_selected_features: Features selected by genetic algorithm
    :param rfe_selected_features: Features selected by RFE
    :param extra_trees_selected_features: Features selected by Extra Trees
    :param feature_names: List of available feature names
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple of (sanitized_ga_features, sanitized_rfe_features, sanitized_extra_trees_features)
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        if ga_selected_features:  # If GA features are provided
            ga_selected_features = sanitize_feature_names(ga_selected_features)  # Sanitize GA feature names
        if rfe_selected_features:  # If RFE features are provided
            rfe_selected_features = sanitize_feature_names(rfe_selected_features)  # Sanitize RFE feature names
        if extra_trees_selected_features:  # If Extra Trees features are provided
            extra_trees_selected_features = sanitize_feature_names(extra_trees_selected_features)  # Sanitize Extra Trees feature names

        try:  # Verify GA features exist in dataset
            if ga_selected_features:  # If GA features remain after sanitization
                ga_selected_features = verify_selected_features_exist(ga_selected_features, feature_names, "GA")  # Verify GA features exist
        except ValueError as e:  # All GA features missing from dataset
            verbose_output(str(e), config=config)  # Log warning about missing GA features
            ga_selected_features = []  # Reset GA features to empty list

        try:  # Verify RFE features exist in dataset
            if rfe_selected_features:  # If RFE features remain after sanitization
                rfe_selected_features = verify_selected_features_exist(rfe_selected_features, feature_names, "RFE")  # Verify RFE features exist
        except ValueError as e:  # All RFE features missing from dataset
            verbose_output(str(e), config=config)  # Log warning about missing RFE features
            rfe_selected_features = []  # Reset RFE features to empty list

        try:  # Verify Extra Trees features exist in dataset
            if extra_trees_selected_features:  # If Extra Trees features remain after sanitization
                extra_trees_selected_features = verify_selected_features_exist(extra_trees_selected_features, feature_names, "Extra Trees")  # Verify Extra Trees features exist
        except ValueError as e:  # All Extra Trees features missing from dataset
            verbose_output(str(e), config=config)  # Log warning about missing Extra Trees features
            extra_trees_selected_features = []  # Reset Extra Trees features to empty list

        return ga_selected_features, rfe_selected_features, extra_trees_selected_features  # Return cleaned and verified feature selections
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def prepare_evaluation_data_splits(df, config=None, include_lstm_metadata: bool = False, lstm_source_file: str = "single_file"):
    """Delegate to :func:`preprocessing_pipeline.prepare_evaluation_data_splits` with the active runtime."""
    _owned_df = [df]
    del df
    return preprocessing_pipeline.prepare_evaluation_data_splits(
        _owned_df, config, include_lstm_metadata, lstm_source_file, _runtime=sys.modules[__name__],
    )


def build_evaluation_stacking_model(base_models, config=None):
    """
    Build a StackingClassifier from base models excluding SVM.

    :param base_models: Dictionary of base models
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: StackingClassifier instance
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        estimators = [
            (name, model) for name, model in base_models.items() if name != "SVM"
        ]  # Define estimators list excluding SVM which is incompatible with stacking
        random_state = config.get("evaluation", {}).get("random_state", 42)  # Use the active run seed for stacking internals.

        stacking_model = StackingClassifier(
            estimators=estimators,
            final_estimator=classifier_catalog.module_for("Random Forest").create(n_estimators=50, random_state=random_state, n_jobs=config.get("evaluation", {}).get("n_jobs", 1)),
            cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=random_state),
            n_jobs=config.get("evaluation", {}).get("n_jobs", 1),
        )  # Define the Stacking Classifier model with sequential CV folds to prevent nested loky deadlock

        return stacking_model  # Return the constructed stacking model
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def assemble_feature_sets(X_train_scaled, X_test_scaled, feature_names, ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features, file, feature_sets_config=None, config=None):  # Build enabled feature representations
    """
    Build feature sets dictionary from configurable feature selection strategies.

    Supports an additive explicit feature set alongside independent per-strategy
    toggles (full, GA, PCA, RFE, Extra Trees). When explicit_features is non-empty it is
    included as an additional entry; all strategy toggles remain fully independent.
    To evaluate ONLY the explicit feature set the caller must disable all toggles.

    :param X_train_scaled: Scaled training features
    :param X_test_scaled: Scaled test features
    :param feature_names: List of all feature names
    :param ga_selected_features: GA selected features
    :param pca_n_components: Number of PCA components
    :param rfe_selected_features: RFE selected features
    :param extra_trees_selected_features: Extra Trees selected features
    :param file: Path to dataset file (for PCA artifact lookup)
    :param feature_sets_config: Optional dict controlling which strategies to use
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Sorted dictionary mapping feature set names to (X_train, X_test, feature_names) tuples
    """

    try:
        return feature_sets.assemble_feature_sets(
            X_train_scaled,
            X_test_scaled,
            feature_names,
            ga_selected_features,
            pca_n_components,
            rfe_selected_features,
            extra_trees_selected_features,
            file,
            feature_sets_config,
            config,
            BackgroundColors=BackgroundColors,
            CONFIG=CONFIG,
            Style=Style,
            apply_pca_transformation=apply_pca_transformation,
            assert_predictive_feature_schema=assert_predictive_feature_schema,
            get_feature_subset=get_feature_subset,
            sanitize_feature_name=sanitize_feature_name,
            verbose_output=verbose_output,
        )
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def iterate_feature_sets_sequentially(feature_source_arrays: dict, feature_names: List[Any], ga_selected_features: Any, pca_n_components: Any, rfe_selected_features: Any, extra_trees_selected_features: Any, file: str, feature_sets_config: dict, config: Optional[dict], scaler: Any = None, source_files: Optional[List[str]] = None, pca_cache_context: Optional[dict] = None, pca_input_feature_names: Optional[List[Any]] = None, target_feature_mode: Optional[str] = None, pca_fit_row_count: Optional[int] = None) -> Any:  # Yield feature matrices while carrying exact PCA cache provenance.
    """Delegate to :func:`dataset_evaluation.iterate_feature_sets_sequentially` with the active runtime."""
    yield from dataset_evaluation.iterate_feature_sets_sequentially(
        feature_source_arrays, feature_names, ga_selected_features, pca_n_components, rfe_selected_features,
        extra_trees_selected_features, file, feature_sets_config, config, scaler, source_files,
        pca_cache_context, pca_input_feature_names, target_feature_mode, pca_fit_row_count,
        _runtime=sys.modules[__name__],
    )


def build_classifier_result_entry(model_class, file, execution_mode_str, attack_types_combined, feature_set_name, classifier_type, model_name, data_source_label, experiment_id, experiment_mode, augmentation_ratio, n_features, n_samples_train, n_samples_test, metrics_tuple, subset_feature_names, hyperparams_map=None, hyperparameters_enabled=False, effective_hyperparameters=None, experiment_run=1, phase_runtime_fields: Optional[dict] = None):  # Build a standardized classifier result entry.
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
    :param metrics_tuple: Tuple preserving (accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR, elapsed, predictions) with macro and per-class F1 appended.
    :param subset_feature_names: List of feature names used
    :param hyperparams_map: Dictionary mapping model names to hyperparameters
    :param effective_hyperparameters: Effective parameters read from the estimator evaluated for this row
    :param experiment_run: One-based repeated experiment run index
    :param phase_runtime_fields: Phase-separated runtime fields in seconds
    :return: Dictionary containing the result entry
    """

    try:
        return result_serialization.build_classifier_result_entry(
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
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def build_telegram_combination_header(name, model_name, augmentation_ratio=None, hyperparameters_enabled=False, include_model=True, experiment_run=None):
    """
    Build a Telegram combination header reflecting the current evaluation configuration.

    :param name: Feature set name for the current evaluation.
    :param model_name: Model name being evaluated.
    :param augmentation_ratio: Augmentation ratio float or None when augmentation is not active.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active for this run.
    :param include_model: Whether to append the classifier name to the header.
    :param experiment_run: Optional one-based repeated experiment run index.
    :return: Human-readable combination header string.
    """
    
    return notifications.build_telegram_combination_header(
        name,
        model_name,
        augmentation_ratio,
        hyperparameters_enabled,
        include_model,
        experiment_run,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
    )


def build_cached_telegram_result_messages(cached_result, feature_set_name, model_name, augmentation_ratio, hyperparameters_enabled, execution_mode_str):  # Build established cache summary and Telegram text from one persisted result
    """
    Build the established cached-result console summary and Telegram message.

    :param cached_result: Persisted result row recovered without recomputation.
    :param feature_set_name: Active feature-set display name.
    :param model_name: Active classifier display name.
    :param augmentation_ratio: Active augmentation ratio or None.
    :param hyperparameters_enabled: Whether optimized hyperparameters are active.
    :param execution_mode_str: Runtime execution mode fallback.
    :return: Tuple containing console summary and Telegram message.
    """

    return notifications.build_cached_telegram_result_messages(
        cached_result,
        feature_set_name,
        model_name,
        augmentation_ratio,
        hyperparameters_enabled,
        execution_mode_str,
        BackgroundColors=BackgroundColors,
        Style=Style,
        build_telegram_combination_header=build_telegram_combination_header,
        calculate_execution_time=calculate_execution_time,
        format_result_value=format_result_value,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def find_metric_comparison_baselines(task: dict, cache_dict: dict) -> list:
    """Find exact-run comparison rows, preferring the same-hyperparameter original test and default-parameter test."""
    if not isinstance(cache_dict, dict):
        return []
    ratio = task.get("augmentation_ratio")
    hp = bool(task.get("hyperparameters_enabled"))
    candidates = []
    if ratio is not None:
        candidates.append(("Original test", None, hp))
    if hp:
        candidates.append(("Default hyperparameters", ratio, False))
    matches = []
    for label, target_ratio, target_hp in candidates:
        for entry in cache_dict.values():
            if not isinstance(entry, dict):
                continue
            if entry.get("experiment_run") != task.get("experiment_run") or entry.get("feature_set") != task.get("feature_set") or entry.get("model_name") != task.get("classifier_name"):
                continue
            if os.path.normpath(str(entry.get("dataset"))) != os.path.normpath(str(task.get("dataset"))) or str(entry.get("execution_mode")) != str(task.get("execution_mode")):  # Normalize equivalent dataset directory paths before comparing baseline identities.
                continue
            if (entry.get("hyperparameter_mode") == "Optimized Hyperparameters") != target_hp:
                continue
            actual_ratio = resolve_persisted_augmentation_ratio(entry.get("experiment_mode"), entry.get("augmentation_ratio"))
            expected_ratio = resolve_persisted_augmentation_ratio("original_only" if target_ratio is None else "original_training_augmented_training", target_ratio)
            if actual_ratio != expected_ratio:
                continue
            f1 = resolve_result_metric_float(entry, "weighted_f1_score")
            try:
                seconds = float(entry.get("elapsed_time_s"))
            except (TypeError, ValueError):
                seconds = float("nan")
            if f1 is None or not math.isfinite(seconds) or seconds < 0:
                continue
            matches.append((label, f1, seconds))
            break
    return matches


def format_metric_comparison_suffix(f1: Any, seconds: Any, baselines: Any) -> str:
    """Format signed weighted-F1 and elapsed-time differences without substituting missing measurements."""
    try:
        current_f1, current_time = float(f1), float(seconds)
    except (TypeError, ValueError):
        return ""
    if not (math.isfinite(current_f1) and math.isfinite(current_time)):
        return ""
    comparisons = []
    for label, baseline_f1, baseline_time in baselines or []:
        delta_time = current_time - baseline_time
        sign = "+" if delta_time >= 0 else "-"
        duration = calculate_execution_time(0, abs(delta_time))
        comparisons.append(f"vs {label}: Weighted F1: {current_f1 - baseline_f1:+.6f} / Execution Time: {sign}{duration}")
    return f" ({'; '.join(comparisons)})" if comparisons else ""


def resolve_result_metric_float(result_entry: dict, metric_name: str) -> Optional[float]:
    """
    Resolve one finite numeric metric from a result entry.

    :param result_entry: Result entry containing persisted metric values.
    :param metric_name: Metric field name to read.
    :return: Finite float value or None when unavailable.
    """

    try:  # Contain malformed legacy scalar values.
        legacy_aliases = {"weighted_precision": "precision", "weighted_recall": "recall", "weighted_f1_score": "f1_score"}  # Define read-only aliases for historical stacking rows.
        metric_value = result_entry.get(metric_name, None)  # Prefer the canonical metric value.
        if metric_value is None or bool(cast(Any, pd.isna(metric_value))):  # Detect a missing canonical value before legacy fallback.
            metric_value = result_entry.get(legacy_aliases.get(metric_name, ""), None)  # Read the historical weighted alias when available.
        if metric_value is None or bool(cast(Any, pd.isna(metric_value))):  # Reject null and pandas missing scalars.
            return None  # Return no comparable value.
        metric_float = float(metric_value)  # Convert numeric strings and numpy scalars.
        if not math.isfinite(metric_float):  # Reject NaN and infinite values.
            return None  # Return no comparable value.
        return metric_float  # Return the finite comparable value.
    except Exception:  # Treat malformed values as unavailable.
        return None  # Return no comparable value.


def resolve_result_dataset_identity(result_entry: dict) -> Optional[str]:
    """
    Resolve dataset identity from the persisted result row.

    :param result_entry: Result entry containing dataset metadata.
    :return: Dataset identity string or None when unavailable.
    """

    dataset_value = result_entry.get("dataset", None)  # Read the code-defined result dataset field.
    if dataset_value is None or bool(cast(Any, pd.isna(dataset_value))):  # Reject missing dataset values.
        return None  # Return no comparable dataset identity.
    dataset_text = str(dataset_value).strip()  # Normalize textual dataset identity without inventing grouping.
    if not dataset_text:  # Reject empty dataset identities.
        return None  # Return no comparable dataset identity.
    return dataset_text  # Return exact result-row dataset identity.


def format_result_value(value: Any) -> str:
    """
    Format one result value for logs and Telegram messages.

    :param value: Result value to format.
    :return: Compact string representation.
    """

    metric_float = resolve_result_metric_float({"value": value}, "value")  # Reuse finite numeric parsing for scalars.
    if metric_float is not None:  # Format finite numbers consistently.
        return f"{metric_float:.6g}"  # Return compact numeric text.
    if value is None or (not isinstance(value, (list, dict, tuple, set)) and bool(cast(Any, pd.isna(value)))):  # Detect missing scalar values.
        return "N/A"  # Return explicit missing marker.
    return str(value)  # Return textual fallback for identity fields.


def build_result_identity_lines(result_entry: dict) -> List[str]:
    """
    Build available experiment identity lines from a result row.

    :param result_entry: Result entry containing experiment identity metadata.
    :return: Ordered identity lines.
    """

    identity_fields = [("Experiment ID", "experiment_id"), ("Experiment run", "experiment_run"), ("Dataset", "dataset"), ("Execution mode", "execution_mode"), ("Data source", "data_source"), ("Experiment mode", "experiment_mode"), ("Attack types", "attack_types_combined"), ("Augmentation ratio", "augmentation_ratio"), ("Feature set", "feature_set"), ("Hyperparameter mode", "hyperparameter_mode"), ("Classifier type", "classifier_type"), ("Model name", "model_name"), ("Model", "model"), ("Features", "n_features"), ("Train samples", "n_samples_train"), ("Test samples", "n_samples_test")]  # Preserve actual result-row identity fields.
    lines = []  # Accumulate available identity text.
    for label, field_name in identity_fields:  # Iterate stable identity fields.
        value = result_entry.get(field_name, None)  # Read one identity value.
        if value is None or (not isinstance(value, (list, dict, tuple, set)) and bool(cast(Any, pd.isna(value)))):  # Skip unavailable identity values.
            continue  # Move to the next field.
        lines.append(f"{label}: {format_result_value(value)}")  # Add formatted identity line.
    return lines  # Return all available identity lines.


def metric_improvement_direction(metric_name: str) -> Optional[str]:
    """
    Resolve whether a metric improves upward or downward.

    :param metric_name: Metric field name.
    :return: Direction label or None when metric semantics are unknown.
    """

    lower_metrics = {"fpr", "fnr", "elapsed_time_s"}  # Define lower-is-better metrics recorded by this framework.
    higher_metrics = {"accuracy", "weighted_precision", "weighted_recall", "weighted_f1_score", "macro_f1_score"}  # Define higher-is-better canonical metrics.
    if metric_name in lower_metrics or metric_name.endswith("_time_s") or metric_name.endswith("time_s"):  # Treat recorded second-based runtime metrics as lower-is-better.
        return "lower"  # Return downward improvement direction.
    if metric_name in higher_metrics:  # Match classifier quality metrics calculated in this file.
        return "higher"  # Return upward improvement direction.
    return None  # Return unknown semantics for nonmetric metadata.


def list_comparable_result_metrics(previous_result: dict, new_result: dict) -> List[str]:
    """
    List comparable numeric metrics available in both result rows.

    :param previous_result: Previous best result entry.
    :param new_result: New result entry.
    :return: Ordered metric field names.
    """

    ordered_metrics = ["weighted_f1_score", "macro_f1_score", "accuracy", "weighted_precision", "weighted_recall", "fpr", "fnr", "elapsed_time_s"]  # Start with canonical framework metrics.
    configured_metrics = [field for field in get_stacking_results_csv_columns(CONFIG) if metric_improvement_direction(str(field)) is not None]  # Add configured meaningful metrics with known direction.
    metric_names = list(dict.fromkeys(ordered_metrics + configured_metrics))  # Preserve order while removing duplicates.
    return [metric for metric in metric_names if resolve_result_metric_float(previous_result, metric) is not None and resolve_result_metric_float(new_result, metric) is not None]  # Keep metrics comparable in both rows.


def build_metric_comparison_lines(previous_result: dict, new_result: dict) -> List[str]:
    """
    Build metric comparison lines between previous and new results.

    :param previous_result: Previous best result entry.
    :param new_result: New result entry.
    :return: Ordered comparison lines.
    """

    lines = []  # Accumulate metric comparison text.
    for metric_name in list_comparable_result_metrics(previous_result, new_result):  # Iterate comparable known metrics.
        previous_value = cast(float, resolve_result_metric_float(previous_result, metric_name))  # Read previous finite value.
        new_value = cast(float, resolve_result_metric_float(new_result, metric_name))  # Read new finite value.
        difference = new_value - previous_value  # Calculate absolute new-minus-previous difference.
        direction = metric_improvement_direction(metric_name)  # Resolve metric direction.
        improved = difference > 0.0 if direction == "higher" else difference < 0.0 if direction == "lower" else None  # Interpret change using metric semantics.
        status = "improvement" if improved is True else "regression" if improved is False and difference != 0.0 else "tie"  # Name semantic outcome.
        percent_text = "N/A" if previous_value == 0.0 else f"{(difference / abs(previous_value)) * 100.0:+.2f}%"  # Avoid meaningless division by zero.
        lines.append(f"{metric_name}: previous={previous_value:.6g} | new={new_value:.6g} | diff={difference:+.6g} | change={percent_text} | {status}")  # Add complete metric comparison.
    return lines  # Return metric comparisons.


def build_new_best_result_message(new_result: dict, previous_result: Optional[dict]) -> str:
    """
    Build a dataset-specific new-best result notification.

    :param new_result: Newly completed result entry.
    :param previous_result: Previous dataset-best result entry or None.
    :return: Notification message body.
    """

    dataset_identity = resolve_result_dataset_identity(new_result) or "unknown"  # Resolve display dataset identity.
    f1_value = resolve_result_metric_float(new_result, "weighted_f1_score")  # Read authoritative weighted F1 value.
    lines = [f"[NEW DATASET BEST WEIGHTED F1] Dataset: {dataset_identity}", f"New weighted F1-Score: {format_result_value(f1_value)}"]  # Start notification with explicit averaging semantics.
    lines.extend(["New experiment:", *build_result_identity_lines(new_result)])  # Add complete available new experiment identity.
    lines.append("New metrics:")  # Add new metric section heading.
    for metric_name in [metric for metric in get_stacking_results_csv_columns(CONFIG) if resolve_result_metric_float(new_result, str(metric)) is not None]:  # Include all recorded numeric framework metrics.
        lines.append(f"{metric_name}: {format_result_value(resolve_result_metric_float(new_result, str(metric_name)))}")  # Add one canonical or legacy-compatible metric value.
    if previous_result is None:  # Handle first valid row for this dataset.
        lines.append("Previous best: none; initial benchmark established.")  # Report initial benchmark explicitly.
    else:  # Compare against displaced dataset best.
        lines.extend(["Previous best experiment:", *build_result_identity_lines(previous_result), "Metric comparison:"])  # Add previous identity and comparison heading.
        lines.extend(build_metric_comparison_lines(previous_result, new_result))  # Add comparable metric deltas.
    return "\n".join(lines)  # Return complete notification text.


def sanitize_best_artifact_component(value: Any) -> str:  # Build one filesystem-safe artifact directory component.
    """
    Sanitize one best-result artifact directory component.

    :param value: Runtime value used in the directory name.
    :return: Filesystem-safe component preserving safe characters.
    """

    component = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", str(value).strip())  # Replace control and cross-platform path-unsafe characters only.
    component = component.rstrip(". ")  # Remove Windows-unsafe trailing dots and spaces.
    if component in {"", ".", ".."}:  # Reject empty and traversal components after sanitization.
        raise ValueError(f"Invalid best-result artifact component: {value!r}")  # Surface unsafe runtime identity instead of inventing a name.
    return component  # Return deterministic sanitized text.


def build_best_artifact_directory_name(result_entry: dict) -> str:  # Build the deterministic scientific artifact directory name.
    """
    Build a deterministic directory name from one new-best result.

    :param result_entry: Persisted result row containing experiment identity.
    :return: Deterministic artifact directory name.
    """

    f1_value = resolve_result_metric_float(result_entry, "weighted_f1_score")  # Resolve authoritative finite weighted F1 with legacy read fallback.
    if f1_value is None:  # Reject rows that cannot participate in existing best-result semantics.
        raise ValueError("New-best artifact result has no finite weighted F1 score")  # Prevent ambiguous artifact naming.
    execution_mode = result_entry.get("execution_mode")  # Read structured execution mode from authoritative persisted row.
    if execution_mode not in {"combined_files", "separate_files"}:  # Reject unsupported modes instead of mislabeling scientific evidence.
        raise ValueError(f"Unsupported best-result execution mode: {execution_mode}")  # Surface missing or ambiguous evaluation semantics.
    evaluation_mode = "Multiclass" if execution_mode == "combined_files" else "Binary"  # Map established combined and separate modes to scientific labels.
    hyperparameter_mode = "OptimizedHyperparameters" if result_entry.get("hyperparameter_mode") == "Optimized Hyperparameters" else "DefaultHyperparameters"  # Map persisted mode to required deterministic token.
    augmentation_mode = "DataAugment" if bool(result_entry.get("data_augmentation_enabled", False)) else "NoDataAugment"  # Derive augmentation state from normalized persisted metadata.
    run_number = parse_persisted_experiment_run_value(result_entry.get("experiment_run", 1), "artifact experiment_run")  # Resolve run identity to prevent rounded-F1 directory collisions across runs.
    components = [f"{f1_value:.6f}".replace(".", ","), evaluation_mode, result_entry.get("model_name"), result_entry.get("feature_set"), hyperparameter_mode, augmentation_mode, f"Run{run_number}"]  # Preserve required runtime identity in stable order.
    return "-".join(sanitize_best_artifact_component(component) for component in components)  # Join sanitized components without altering safe characters.


def sanitize_confusion_matrix_artifact_token(value: Any) -> str:
    """
    Build one deterministic cross-platform filename token.

    :param value: Structured experiment value represented in a filename.
    :return: Filesystem-safe token with meaningful alphanumeric text preserved.
    """

    token = re.sub(r"\s+", "_", str(value).strip())  # Replace locale-independent whitespace with one visible separator.
    token = re.sub(r"[^A-Za-z0-9._-]", "_", token)  # Replace path separators, control characters, and platform-unsafe punctuation.
    token = re.sub(r"_+", "_", token).strip("._-")  # Collapse replacement runs and prevent traversal components.
    if not token or token in {".", ".."}:  # Reject settings that contain no safe meaningful text.
        raise ValueError(f"Invalid confusion-matrix artifact token: {value!r}")  # Surface missing structured identity.
    return token  # Return deterministic filesystem-safe text.


def build_confusion_matrix_artifact_prefix(result_entry: dict) -> str:
    """
    Build one readable collision-resistant experiment filename prefix.

    :param result_entry: Persisted result row containing authoritative experiment identity.
    :return: Deterministic filename prefix for the experiment's confusion matrices.
    """

    model_token = sanitize_confusion_matrix_artifact_token(result_entry.get("model_name"))  # Preserve configured model identity.
    feature_token = sanitize_confusion_matrix_artifact_token(result_entry.get("feature_set"))  # Preserve feature-set identity.
    hyperparameter_token = sanitize_confusion_matrix_artifact_token(result_entry.get("hyperparameter_mode"))  # Preserve default or optimized mode.
    augmentation_enabled = resolve_persisted_data_augmentation_enabled(result_entry.get("experiment_mode"), result_entry.get("augmentation_ratio"), result_entry.get("data_augmentation_enabled"))  # Resolve authoritative augmentation state.
    augmentation_token = "Data_Augmentation" if augmentation_enabled else "No_Data_Augmentation"  # Build the readable augmentation mode token.
    components = [model_token, feature_token, hyperparameter_token, augmentation_token]  # Start with the required human-readable experiment settings.
    if augmentation_enabled:  # Distinguish multiple supported augmentation ratios in one run.
        ratio = resolve_persisted_augmentation_ratio(result_entry.get("experiment_mode"), result_entry.get("augmentation_ratio"))  # Resolve the canonical persisted ratio.
        if ratio is None or not math.isfinite(float(ratio)):  # Refuse ambiguous augmented experiment naming.
            raise ValueError("Augmented confusion-matrix artifact lacks a finite ratio")  # Prevent cross-ratio overwrites.
        ratio_token = sanitize_confusion_matrix_artifact_token(repr(float(ratio)).replace(".", "_"))  # Serialize the shortest exact round-trip ratio without locale dependence.
        components.append(f"Ratio_{ratio_token}")  # Append only the required augmented-ratio dimension.
    identity_fields = ("dataset", "execution_mode", "attack_types_combined", "feature_set", "classifier_type", "model_name", "model", "hyperparameter_mode", "experiment_id", "experiment_run", "experiment_mode", "augmentation_ratio", "data_source", "n_features", "n_samples_train", "n_samples_test", "hyperparameters", "features_list")  # Bind remaining dimensions that can distinguish experiments sharing readable settings.
    identity_payload = {field: normalize_artifact_identity_value(result_entry.get(field)) for field in identity_fields}  # Normalize structured CSV and runtime values consistently.
    identity_digest = hashlib.sha256(json.dumps(identity_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()[:16]  # Add compact deterministic collision protection.
    components.append(f"Identity_{identity_digest}")  # Prevent distinct datasets, modes, scopes, parameters, or experiment IDs from overwriting one another.
    return "-".join(components)  # Return the smallest readable prefix with complete collision identity.


def write_confusion_matrix_artifact_files(destination: Path, filename_prefix: str, raw_matrix: np.ndarray, normalized_matrix: np.ndarray, class_names: List[str], normalized_float_format: str = "%.17g") -> List[Path]:
    """
    Write four machine-readable and visual confusion-matrix files.

    :param destination: Existing staging directory receiving the complete file set.
    :param filename_prefix: Optional filename prefix including its trailing delimiter.
    :param raw_matrix: Exact integer count matrix in validated class order.
    :param normalized_matrix: True-class row-normalized matrix in the same order.
    :param class_names: Readable class labels in validated order.
    :param normalized_float_format: CSV floating-point serialization format.
    :return: Paths of the four completely written staged files.
    """

    raw_csv = destination / f"{filename_prefix}confusion_matrix_raw.csv"  # Resolve raw count CSV path.
    raw_png = destination / f"{filename_prefix}confusion_matrix_raw.png"  # Resolve raw count PNG path.
    normalized_csv = destination / f"{filename_prefix}confusion_matrix_normalized_true.csv"  # Resolve normalized CSV path.
    normalized_png = destination / f"{filename_prefix}confusion_matrix_normalized_true.png"  # Resolve normalized PNG path.
    raw_frame = pd.DataFrame(raw_matrix, index=class_names, columns=class_names)  # Label raw true and predicted axes in validated order.
    normalized_frame = pd.DataFrame(normalized_matrix, index=class_names, columns=class_names)  # Label normalized true and predicted axes identically.
    raw_frame.to_csv(raw_csv, index_label="true_label")  # Persist exact integer counts as the scientific source.
    normalized_frame.to_csv(normalized_csv, index_label="true_label", float_format=normalized_float_format)  # Preserve caller-selected scientific serialization precision.
    plot_specs = ((raw_matrix, "Raw confusion matrix", raw_png, "d"), (normalized_matrix, "True-class row-normalized confusion matrix", normalized_png, ".3f"))  # Define consistent raw and normalized visualizations.
    for matrix, title, output_path, value_format in plot_specs:  # Render both required PNG files from the unchanged matrices.
        figure, axis = plt.subplots(figsize=(max(8, len(class_names) * 0.8), max(6, len(class_names) * 0.65)))  # Scale the figure with class count.
        try:  # Guarantee figure closure after successful or failed rendering.
            sns.heatmap(matrix, annot=True, fmt=value_format, cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axis)  # Render matrix values in validated order.
            axis.set_xlabel("Predicted class")  # Label the column axis.
            axis.set_ylabel("True class")  # Label the row axis.
            axis.set_title(title)  # State raw or true-class normalization semantics.
            figure.tight_layout()  # Keep long class labels inside the canvas.
            figure.savefig(output_path, dpi=300, bbox_inches="tight")  # Write the complete staged PNG.
        finally:  # Release matplotlib state for high-volume experiment runs.
            plt.close(figure)  # Close the exact figure created for this file.
    for output_path in (raw_csv, raw_png, normalized_csv, normalized_png):  # Synchronize all staged bytes before publication.
        with open(output_path, "rb") as output_file:  # Open one completed artifact without modifying it.
            os.fsync(output_file.fileno())  # Flush file contents to the same filesystem used for atomic replacement.
    return [raw_csv, raw_png, normalized_csv, normalized_png]  # Return the complete staged bundle in publication order.


def confusion_matrix_artifact_set_is_current(run_directory: Path, filename_prefix: str, raw_matrix: np.ndarray, normalized_matrix: np.ndarray, class_names: List[str]) -> bool:
    """
    Return whether one complete published artifact set matches exact matrix evidence.

    :param run_directory: Authoritative Run-{Index}-Confusion-Matrix directory.
    :param filename_prefix: Deterministic experiment prefix without its trailing delimiter.
    :param raw_matrix: Expected exact count matrix.
    :param normalized_matrix: Expected true-class normalized matrix.
    :param class_names: Expected readable axis labels.
    :return: True only for four complete matching artifacts.
    """

    prefix = f"{filename_prefix}-"  # Build the shared final filename prefix.
    raw_csv = run_directory / f"{prefix}confusion_matrix_raw.csv"  # Resolve expected raw CSV.
    raw_png = run_directory / f"{prefix}confusion_matrix_raw.png"  # Resolve expected raw PNG.
    normalized_csv = run_directory / f"{prefix}confusion_matrix_normalized_true.csv"  # Resolve expected normalized CSV.
    normalized_png = run_directory / f"{prefix}confusion_matrix_normalized_true.png"  # Resolve expected normalized PNG.
    if not all(path.is_file() and path.stat().st_size > 0 for path in (raw_csv, raw_png, normalized_csv, normalized_png)):  # Require the complete nonempty four-file set.
        return False  # Treat incomplete publication as eligible for safe regeneration.
    try:  # Reject malformed or foreign files at this deterministic identity.
        raw_frame = pd.read_csv(raw_csv, index_col="true_label")  # Read exact persisted raw counts.
        normalized_frame = pd.read_csv(normalized_csv, index_col="true_label", float_precision="round_trip")  # Read normalized values without parser precision loss.
        raw_frame.index = raw_frame.index.map(str)  # Normalize CSV label text.
        raw_frame.columns = raw_frame.columns.map(str)  # Normalize predicted-label text.
        normalized_frame.index = normalized_frame.index.map(str)  # Normalize normalized-row label text.
        normalized_frame.columns = normalized_frame.columns.map(str)  # Normalize normalized-column label text.
        labels_match = raw_frame.index.tolist() == class_names and raw_frame.columns.tolist() == class_names and normalized_frame.index.tolist() == class_names and normalized_frame.columns.tolist() == class_names  # Require identical validated axis ordering.
        matrices_match = np.array_equal(raw_frame.to_numpy(dtype=float), raw_matrix.astype(float)) and np.array_equal(normalized_frame.to_numpy(dtype=float), normalized_matrix)  # Require exact count and round-trip normalized values.
        plt.imread(raw_png)  # Parse the raw image to reject truncated files without creating a figure.
        plt.imread(normalized_png)  # Parse the normalized image under the same rule.
        return labels_match and matrices_match  # Reuse only a scientifically identical complete set.
    except Exception:  # Treat unreadable, malformed, or mismatched artifacts as incomplete.
        return False  # Permit replacement only while exact evidence is in memory.


def persist_per_run_confusion_matrix_counts(result_entry: dict, raw_matrix: Any, class_names: List[str], cache_directory: Path) -> str:
    """Delegate to :func:`model_artifacts.persist_per_run_confusion_matrix_counts` with the active runtime."""
    return model_artifacts.persist_per_run_confusion_matrix_counts(
        result_entry, raw_matrix, class_names, cache_directory, _runtime=sys.modules[__name__],
    )


def persist_per_run_confusion_matrix_artifacts(result_entry: dict, y_true: Any, y_pred: Any, label_classes: Any, cache_ref_file: str, config: dict) -> str:
    """Delegate to :func:`model_artifacts.persist_per_run_confusion_matrix_artifacts` with the active runtime."""
    return model_artifacts.persist_per_run_confusion_matrix_artifacts(
        result_entry, y_true, y_pred, label_classes, cache_ref_file, config, _runtime=sys.modules[__name__],
    )


def persist_per_run_confusion_matrix_artifacts_safely(result_entry: dict, y_true: Any, y_pred: Any, label_classes: Any, cache_ref_file: str, config: dict) -> Optional[str]:
    """
    Persist per-run confusion matrices without changing durable experiment success.

    :param result_entry: Persisted result row containing authoritative experiment identity.
    :param y_true: Exact true labels used by metric calculation.
    :param y_pred: Exact predictions already generated by the experiment.
    :param label_classes: Original class names in fitted encoder order.
    :param cache_ref_file: Dataset reference used by existing cache placement.
    :param config: Active runtime configuration dictionary.
    :return: Published filename prefix, or None after a visible artifact failure.
    """

    try:  # Isolate observational artifact failure from the authoritative persisted result.
        return persist_per_run_confusion_matrix_artifacts(result_entry, y_true, y_pred, label_classes, cache_ref_file, config)  # Reuse exact in-memory vectors once.
    except Exception as artifact_error:  # Preserve successful experiment persistence while reporting missing evidence.
        print(f"{BackgroundColors.YELLOW}[WARNING] Per-run confusion-matrix persistence failed: {artifact_error}{Style.RESET_ALL}")  # Emit visible local diagnostics.
        send_exception_via_telegram(type(artifact_error), artifact_error, artifact_error.__traceback__)  # Reuse established remote error reporting.
        return None  # Report auxiliary artifact failure without mutating the result.


def persist_best_result_artifacts(result_entry: dict, y_true: Any, y_pred: Any, label_classes: Any, cache_ref_file: str, config: dict) -> str:  # Atomically persist one new-best scientific artifact bundle.
    """Delegate to :func:`model_artifacts.persist_best_result_artifacts` with the active runtime."""
    return model_artifacts.persist_best_result_artifacts(
        result_entry, y_true, y_pred, label_classes, cache_ref_file, config, _runtime=sys.modules[__name__],
    )


class ArtifactFingerprintMismatch(ValueError):
    """Signal materially different scientific artifact aggregates."""


def load_exact_artifact_json(file_path: Path) -> Any:
    """
    Load JSON evidence while rejecting duplicate object keys.

    :param file_path: Exact scientific artifact path.
    :return: Parsed JSON value.
    """

    def reject_duplicate_keys(pairs: list) -> dict:
        """
        Build one JSON object while rejecting ambiguous duplicate keys.

        :param pairs: Ordered key-value pairs emitted by JSON decoder.
        :return: Parsed mapping with unique keys.
        """

        parsed = {}  # Accumulate unique JSON fields.
        for key, value in pairs:  # Process source keys in persisted order.
            if key in parsed:  # Reject ambiguous evidence instead of choosing one value.
                raise ValueError(f"Duplicate JSON key in {file_path}: {key}")  # Surface exact malformed artifact.
            parsed[key] = value  # Preserve unique artifact field.
        return parsed  # Return unambiguous JSON object.

    with open(file_path, "r", encoding="utf-8") as artifact_file:  # Open exact persisted evidence read-only.
        return json.load(artifact_file, object_pairs_hook=reject_duplicate_keys)  # Parse with duplicate-key rejection.


def normalize_artifact_identity_value(value: Any) -> Any:
    """
    Normalize one persisted identity value for semantic comparison.

    :param value: CSV or JSON identity value.
    :return: Deterministic JSON-compatible value.
    """

    if isinstance(value, str):  # Decode structured CSV fields without altering ordinary text.
        stripped_value = value.strip()  # Remove serialization-only surrounding whitespace.
        if stripped_value.startswith(("[", "{")):  # Limit JSON parsing to structured fields.
            try:  # Parse canonical serialized collections.
                value = json.loads(stripped_value)  # Recover list or mapping semantics.
            except Exception:  # Preserve malformed text so identity comparison fails safely.
                value = value  # Retain exact source text.
    return normalize_metadata_for_json(value)  # Reuse deterministic metadata normalization.


def validate_saved_artifact_identity(result_entry: dict, artifact_directory: Path, metadata: Any) -> None:
    """
    Prove one scientific artifact bundle belongs to one persisted result row.

    :param result_entry: Canonical historical result row.
    :param artifact_directory: Deterministic candidate artifact directory.
    :param metadata: Parsed experiment metrics metadata.
    :return: None.
    """

    if not isinstance(metadata, dict):  # Require structured provenance metadata.
        raise ValueError("experiment_metrics_metadata.json is not an object")  # Reject unprovable provenance.
    artifact_identity = metadata.get("artifact_identity")  # Read strongest persisted bundle identity.
    if not isinstance(artifact_identity, dict):  # Require full artifact identity object.
        raise ValueError("Artifact metadata lacks artifact_identity")  # Reject weak filename-only association.
    directory_name = artifact_identity.get("directory_name")  # Read identity-bound directory name.
    if directory_name != artifact_directory.name:  # Require metadata to bind exact resolved directory.
        raise ValueError("Artifact identity directory does not match candidate directory")  # Reject mixed bundles.
    artifact_result = artifact_identity.get("result")  # Read full result snapshot used during publication.
    experiment = metadata.get("experiment")  # Read explicit scientific experiment identity.
    if not isinstance(artifact_result, dict) or not isinstance(experiment, dict):  # Require both identity layers.
        raise ValueError("Artifact metadata lacks result or experiment identity")  # Reject incomplete provenance.

    identity_fields = (  # List every experiment field persisted in artifact metadata.
        "dataset", "execution_mode", "attack_types_combined", "feature_set", "classifier_type", "model_name",
        "model", "hyperparameter_mode", "experiment_id", "experiment_run", "experiment_mode", "augmentation_ratio",
        "data_augmentation_enabled", "n_features", "n_samples_train", "n_samples_test", "cv_method",
        "hyperparameters", "features_list",
    )  # Finish exact persisted experiment identity fields.
    required_sources = (experiment, artifact_result, result_entry)  # Group three identity layers.
    for field in identity_fields:  # Validate every recorded experiment dimension.
        if any(field not in source for source in required_sources):  # Require field in all three sources.
            raise ValueError(f"Artifact identity lacks required field: {field}")  # Reject incomplete exact association.
        row_value = normalize_artifact_identity_value(result_entry.get(field))  # Normalize CSV identity value.
        experiment_value = normalize_artifact_identity_value(experiment.get(field))  # Normalize metadata value.
        artifact_value = normalize_artifact_identity_value(artifact_result.get(field))  # Normalize full snapshot value.
        if row_value != experiment_value or row_value != artifact_value:  # Require exact three-way semantic identity.
            raise ValueError(f"Artifact identity mismatch for {field}")  # Reject foreign experiment evidence.

    identity_row = dict(artifact_result)  # Copy artifact result before cache identity normalization.
    attack_scope = identity_row.get("attack_types_combined")  # Read native artifact attack scope.
    if isinstance(attack_scope, (list, dict)):  # Adapt native metadata to cache identity reader.
        identity_row["attack_types_combined"] = json.dumps(attack_scope, sort_keys=True)  # Serialize attack scope.
    row_identity = build_cache_identity_from_row(result_entry)  # Build production historical identity.
    artifact_cache_identity = build_cache_identity_from_row(identity_row)  # Build production artifact identity.
    if row_identity != artifact_cache_identity:  # Require production resume identity match.
        raise ValueError("Artifact cache identity does not match historical row")  # Reject cross-experiment evidence.

    metadata_metrics = metadata.get("metrics")  # Read aggregate fingerprint stored beside exact evidence.
    if not isinstance(metadata_metrics, dict):  # Require aggregate provenance data.
        raise ValueError("Artifact metadata lacks aggregate metrics")  # Reject incomplete bundle metadata.
    aggregate_names = (  # List authoritative aggregates.
        "accuracy", "weighted_precision", "weighted_recall", "weighted_f1_score", "fpr", "fnr",
    )  # Finish aggregate names.
    for metric_name in aggregate_names:  # Validate authoritative aggregates.
        row_metric = resolve_result_metric_float(result_entry, metric_name)  # Read historical authoritative value.
        artifact_metric = resolve_result_metric_float(metadata_metrics, metric_name)  # Read artifact value.
        if row_metric is None or artifact_metric is None:  # Require complete aggregate fingerprint.
            raise ValueError(f"Artifact aggregate fingerprint lacks {metric_name}")  # Reject incomplete association.
        if not math.isclose(row_metric, artifact_metric, rel_tol=1e-12, abs_tol=1e-12):  # Allow CSV noise only.
            message = f"Artifact aggregate fingerprint mismatch for {metric_name}"  # Build rejection detail.
            raise ArtifactFingerprintMismatch(message)  # Reject materially different result.


def load_saved_artifact_class_order(artifact_directory: Path) -> List[str]:
    """
    Load and validate original class order from scientific artifact metadata.

    :param artifact_directory: Exact scientific artifact directory.
    :return: Validated original class labels in encoder order.
    """

    mapping_path = artifact_directory / "class_label_mapping.json"  # Resolve exact label evidence.
    mapping = load_exact_artifact_json(mapping_path)  # Read exact label evidence.
    if not isinstance(mapping, dict):  # Require structured class mapping.
        raise ValueError("class_label_mapping.json is not an object")  # Reject uninterpretable labels.
    report_order = mapping.get("classification_report_order")  # Read report label order.
    matrix_order = mapping.get("confusion_matrix_order")  # Read raw-matrix label order.
    encoded_mapping = mapping.get("encoded_to_class")  # Read encoder position mapping.
    if not isinstance(report_order, list) or not report_order:  # Require deterministic nonempty report order.
        raise ValueError("Artifact classification report order is missing")  # Reject guessed class labels.
    if report_order != matrix_order:  # Require one order across saved exact artifacts.
        raise ValueError("Artifact report and confusion-matrix class orders differ")  # Reject mixed evidence.
    labels_are_strings = all(isinstance(label, str) for label in report_order)  # Validate original label type.
    labels_are_unique = len(set(report_order)) == len(report_order)  # Validate unique report keys.
    if not labels_are_strings or not labels_are_unique:  # Require unique original labels.
        raise ValueError("Artifact class labels are invalid or duplicated")  # Reject ambiguous labels.
    if not isinstance(encoded_mapping, list) or len(encoded_mapping) != len(report_order):  # Require full mapping.
        raise ValueError("Artifact encoded class mapping is incomplete")  # Reject incomplete class interpretation.
    mapping_rows = zip(range(len(report_order)), report_order, encoded_mapping)  # Align encoder positions and labels.
    for encoded_label, class_label, mapping_entry in mapping_rows:  # Validate each encoder slot.
        if not isinstance(mapping_entry, dict):  # Require structured mapping entry.
            raise ValueError("Artifact encoded class mapping entry is invalid")  # Reject malformed evidence.
        encoded_matches = mapping_entry.get("encoded_label") == encoded_label  # Validate encoded position.
        class_matches = mapping_entry.get("class_label") == class_label  # Validate original label.
        if not encoded_matches or not class_matches:  # Require exact positional mapping.
            raise ValueError("Artifact encoded class mapping order is inconsistent")  # Reject reordered labels.
    return report_order  # Return proven original class order.


def finite_artifact_number(value: Any, field_name: str) -> float:
    """
    Parse one finite numeric value from exact evaluation evidence.

    :param value: Persisted numeric value.
    :param field_name: Diagnostic field name.
    :return: Finite float value.
    """

    number = float(value)  # Parse JSON or CSV numeric scalar.
    if not math.isfinite(number):  # Reject NaN and infinity.
        raise ValueError(f"Artifact metric is not finite: {field_name}")  # Prevent fake or undefined recovery.
    return number  # Return validated finite evidence.


def load_classification_report_recovery(report_path: Path, class_order: List[str]) -> Tuple[float, str, dict]:
    """
    Recover missing F1 metrics and aggregate fingerprint from one saved report.

    :param report_path: JSON or CSV classification report path.
    :param class_order: Validated original class order.
    :return: Macro F1, deterministic per-class JSON, and comparable aggregate fingerprint.
    """

    if report_path.suffix.lower() == ".json":  # Parse preferred lossless JSON report.
        report = load_exact_artifact_json(report_path)  # Load strict report object.
        if not isinstance(report, dict):  # Require sklearn report mapping.
            raise ValueError("classification_report.json is not an object")  # Reject malformed report evidence.
    else:  # Parse tabular report fallback.
        report_frame = pd.read_csv(report_path, index_col="label")  # Load report rows without image inference.
        report_frame.index = report_frame.index.map(str)  # Normalize class label text.
        if report_frame.index.has_duplicates:  # Reject ambiguous class or aggregate rows.
            raise ValueError("classification_report.csv contains duplicate labels")  # Prevent silent row selection.
        report = report_frame.to_dict(orient="index")  # Convert CSV rows to report mapping.
        if "accuracy" in report:  # Restore sklearn JSON scalar shape from tabular expansion.
            report["accuracy"] = report["accuracy"].get("f1-score")  # Use persisted accuracy scalar.

    reserved_labels = {"accuracy", "macro avg", "weighted avg", "micro avg", "samples avg"}  # Aggregate keys.
    if reserved_labels.intersection(class_order):  # Reject class names indistinguishable from aggregate report rows.
        raise ValueError("Artifact class label collides with report aggregate key")  # Prevent guessed row meaning.
    required_keys = set(class_order) | {"accuracy", "macro avg", "weighted avg"}  # Require complete report.
    if not required_keys.issubset(report):  # Reject partial report before recovery.
        raise ValueError("Classification report is incomplete")  # Allow caller to try next exact artifact type.

    per_class_rows = []  # Accumulate validated class metrics in mapped order.
    per_class_f1 = []  # Accumulate F1 values for consistency validation.
    supports = []  # Accumulate exact class support.
    precisions = []  # Accumulate per-class precision.
    recalls = []  # Accumulate per-class recall.
    for class_label in class_order:  # Read each class in validated encoder order.
        class_metrics = report.get(class_label)  # Resolve exact class report row.
        if not isinstance(class_metrics, dict):  # Require structured class metrics.
            raise ValueError(f"Classification report row is invalid: {class_label}")  # Reject incomplete row.
        precision_name = f"{class_label}.precision"  # Build precise report field name.
        recall_name = f"{class_label}.recall"  # Build precise report field name.
        f1_name = f"{class_label}.f1-score"  # Build precise report field name.
        support_name = f"{class_label}.support"  # Build precise report field name.
        precision = finite_artifact_number(class_metrics.get("precision"), precision_name)  # Read precision.
        recall = finite_artifact_number(class_metrics.get("recall"), recall_name)  # Read recall.
        class_f1 = finite_artifact_number(class_metrics.get("f1-score"), f1_name)  # Read F1.
        support = finite_artifact_number(class_metrics.get("support"), support_name)  # Read support.
        if support < 0.0 or not support.is_integer():  # Require exact nonnegative sample counts.
            raise ValueError(f"Classification report support is invalid: {class_label}")  # Reject non-count evidence.
        precisions.append(precision)  # Preserve class precision for aggregate validation.
        recalls.append(recall)  # Preserve class recall for aggregate validation.
        per_class_f1.append(class_f1)  # Preserve exact class F1.
        supports.append(support)  # Preserve exact class support.
        per_class_rows.append({"class_label": class_label, "f1_score": class_f1})  # Build Task 1 shape.

    total_support = float(sum(supports))  # Resolve aggregate denominator.
    if total_support <= 0.0:  # Reject empty evaluation evidence.
        raise ValueError("Classification report has no class support")  # Prevent undefined aggregate recovery.
    macro_row = report.get("macro avg")  # Read direct macro aggregate row.
    weighted_row = report.get("weighted avg")  # Read direct weighted aggregate row.
    if not isinstance(macro_row, dict) or not isinstance(weighted_row, dict):  # Require aggregate mappings.
        raise ValueError("Classification report aggregate rows are invalid")  # Reject partial evidence.
    macro_f1 = finite_artifact_number(macro_row.get("f1-score"), "macro avg.f1-score")  # Recover Macro F1.
    fingerprint = {  # Read direct aggregate report fingerprint.
        "accuracy": finite_artifact_number(report.get("accuracy"), "accuracy"),  # Read report accuracy.
        "weighted_precision": finite_artifact_number(  # Read weighted precision.
            weighted_row.get("precision"), "weighted avg.precision"  # Pass exact report field.
        ),  # Finish weighted precision parsing.
        "weighted_recall": finite_artifact_number(  # Read weighted recall.
            weighted_row.get("recall"), "weighted avg.recall"  # Pass exact report field.
        ),  # Finish weighted recall parsing.
        "weighted_f1_score": finite_artifact_number(  # Read weighted F1.
            weighted_row.get("f1-score"), "weighted avg.f1-score"  # Pass exact report field.
        ),  # Finish weighted F1 parsing.
    }  # Finish report aggregate fingerprint.
    derived_values = {  # Derive internal report consistency values from exact class rows.
        "accuracy": sum(recall * support for recall, support in zip(recalls, supports)) / total_support,
        "weighted_precision": sum(  # Derive support-weighted precision.
            precision * support for precision, support in zip(precisions, supports)  # Weight each class.
        ) / total_support,  # Normalize by total support.
        "weighted_recall": sum(recall * support for recall, support in zip(recalls, supports)) / total_support,
        "weighted_f1_score": sum(  # Derive support-weighted F1.
            class_f1 * support for class_f1, support in zip(per_class_f1, supports)  # Weight each class.
        ) / total_support,  # Normalize by total support.
        "macro_f1_score": sum(per_class_f1) / len(per_class_f1),
    }  # Finish exact consistency derivation.
    for metric_name, derived_value in derived_values.items():  # Validate direct aggregates against class rows.
        is_macro = metric_name == "macro_f1_score"  # Identify derived Macro F1.
        reported_value = macro_f1 if is_macro else fingerprint[metric_name]  # Select report value.
        if not math.isclose(reported_value, derived_value, rel_tol=1e-12, abs_tol=1e-12):  # Allow noise only.
            message = f"Classification report is internally inconsistent for {metric_name}"  # Build detail.
            raise ArtifactFingerprintMismatch(message)  # Reject corrupted report.
    per_class_json = json.dumps(  # Match Task 1 deterministic format.
        per_class_rows, sort_keys=True, separators=(",", ":"), allow_nan=False  # Serialize exact class order.
    )  # Finish deterministic per-class JSON.
    return macro_f1, per_class_json, fingerprint  # Return exact recoverable metrics and aggregate evidence.


def load_validated_confusion_matrix_counts(matrix_path: Path, class_order: List[str]) -> np.ndarray:
    """
    Load exact raw confusion-matrix counts in validated class order.

    :param matrix_path: Raw confusion-matrix CSV path.
    :param class_order: Validated original class order.
    :return: Nonnegative integer count matrix.
    """

    matrix_frame = pd.read_csv(matrix_path, index_col="true_label")  # Load machine-readable counts only.
    matrix_frame.index = matrix_frame.index.map(str)  # Normalize persisted row labels.
    matrix_frame.columns = matrix_frame.columns.map(str)  # Normalize persisted prediction labels.
    row_order_matches = matrix_frame.index.tolist() == class_order  # Validate true-label order.
    column_order_matches = matrix_frame.columns.tolist() == class_order  # Validate prediction order.
    if not row_order_matches or not column_order_matches:  # Require exact mapped axes.
        raise ValueError("Raw confusion-matrix axes do not match validated class order")  # Reject guessed ordering.
    matrix: np.ndarray = matrix_frame.to_numpy(dtype=float)  # Convert exact numeric counts for validation.
    matrix_is_finite = np.isfinite(matrix).all()  # Reject undefined counts.
    matrix_is_nonnegative = not (matrix < 0.0).any()  # Reject negative counts.
    matrix_is_integral = np.equal(matrix, np.floor(matrix)).all()  # Reject normalized values.
    if not matrix_is_finite or not matrix_is_nonnegative or not matrix_is_integral:  # Require exact counts.
        raise ValueError("Raw confusion matrix contains invalid counts")  # Reject non-count data.
    integer_matrix: np.ndarray = matrix.astype(np.int64)  # Preserve exact counts in their scientific representation.
    if int(integer_matrix.sum()) <= 0:  # Reject empty evaluation evidence.
        raise ValueError("Raw confusion matrix contains no samples")  # Prevent undefined recovery.
    return integer_matrix  # Return validated exact counts.


def load_confusion_matrix_recovery(matrix_path: Path, class_order: List[str]) -> Tuple[float, str, dict]:
    """
    Derive missing F1 metrics and aggregate fingerprint from exact raw counts.

    :param matrix_path: Raw confusion-matrix CSV path.
    :param class_order: Validated original class order.
    :return: Macro F1, deterministic per-class JSON, and full aggregate fingerprint.
    """

    matrix: np.ndarray = load_validated_confusion_matrix_counts(matrix_path, class_order).astype(float)  # Reuse strict raw count and axis validation.
    total = float(matrix.sum())  # Resolve evaluation sample count.

    true_positive = np.diag(matrix)  # Read per-class true positives.
    support = matrix.sum(axis=1)  # Read true-class support.
    predicted = matrix.sum(axis=0)  # Read predicted-class totals.
    precision = np.divide(  # Derive class precision.
        true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0.0  # Guard zero totals.
    )  # Finish class precision.
    recall = np.divide(  # Derive class recall.
        true_positive, support, out=np.zeros_like(true_positive), where=support > 0.0  # Guard zero support.
    )  # Finish class recall.
    f1_denominator = precision + recall  # Resolve class F1 denominators.
    per_class_f1 = np.divide(  # Derive class F1.
        2.0 * precision * recall,  # Use harmonic-mean numerator.
        f1_denominator,  # Use precision-plus-recall denominator.
        out=np.zeros_like(true_positive),  # Match sklearn zero division.
        where=f1_denominator > 0.0,  # Divide only valid classes.
    )  # Finish class F1.
    macro_f1 = float(per_class_f1.mean())  # Match sklearn explicit-label macro averaging.
    weighted_precision = float(np.average(precision, weights=support))  # Match sklearn support-weighted precision.
    weighted_recall = float(np.average(recall, weights=support))  # Match sklearn support-weighted recall.
    weighted_f1 = float(np.average(per_class_f1, weights=support))  # Match sklearn support-weighted F1.
    accuracy = float(true_positive.sum() / total)  # Match existing accuracy calculation.

    supported_classes = np.flatnonzero(support > 0.0)  # Recover unique true-label positions.
    if len(supported_classes) == 2:  # Preserve existing binary confusion-matrix semantics.
        observed_classes = np.flatnonzero((support + predicted) > 0.0)  # Recover sklearn label union.
        if len(observed_classes) != 2:  # Existing binary path could not have produced a scalar result otherwise.
            raise ValueError("Raw confusion matrix is incompatible with binary FPR/FNR semantics")  # Reject evidence.
        binary_matrix = matrix[np.ix_(observed_classes, observed_classes)]  # Match sklearn encoded labels.
        binary_values = binary_matrix.ravel()  # Flatten binary counts.
        true_negative, false_positive, false_negative, true_positive_binary = binary_values  # Decompose counts.
        fpr_denominator = false_positive + true_negative  # Resolve binary negative support.
        fnr_denominator = false_negative + true_positive_binary  # Resolve binary positive support.
        fpr = float(false_positive / fpr_denominator) if fpr_denominator > 0.0 else 0.0  # Match binary FPR guard.
        fnr = float(false_negative / fnr_denominator) if fnr_denominator > 0.0 else 0.0  # Match binary FNR guard.
    else:  # Preserve support-weighted multiclass one-vs-rest semantics.
        false_positive = predicted - true_positive  # Derive one-vs-rest false positives.
        false_negative = support - true_positive  # Derive one-vs-rest false negatives.
        true_negative = total - (true_positive + false_positive + false_negative)  # Derive true negatives.
        fpr_denominator = false_positive + true_negative  # Resolve class FPR denominators.
        fnr_denominator = false_negative + true_positive  # Resolve class FNR denominators.
        fpr_per_class = np.divide(  # Derive class FPR.
            false_positive, fpr_denominator, out=np.zeros_like(true_positive), where=fpr_denominator > 0.0
        )  # Finish class FPR.
        fnr_per_class = np.divide(  # Derive class FNR.
            false_negative, fnr_denominator, out=np.zeros_like(true_positive), where=fnr_denominator > 0.0
        )  # Finish class FNR.
        fpr = float(np.average(fpr_per_class, weights=support))  # Match support-weighted multiclass FPR.
        fnr = float(np.average(fnr_per_class, weights=support))  # Match support-weighted multiclass FNR.

    per_class_rows = [  # Build deterministic Task 1 serialization shape.
        {"class_label": class_label, "f1_score": float(class_f1)}  # Preserve label and derived F1.
        for class_label, class_f1 in zip(class_order, per_class_f1)  # Traverse validated order.
    ]  # Finish per-class metric list.
    per_class_json = json.dumps(  # Match new-result serialization.
        per_class_rows, sort_keys=True, separators=(",", ":"), allow_nan=False  # Preserve mapped order.
    )  # Finish deterministic per-class JSON.
    fingerprint = {  # Return every aggregate derivable from counts.
        "accuracy": accuracy, "weighted_precision": weighted_precision, "weighted_recall": weighted_recall,
        "weighted_f1_score": weighted_f1, "fpr": fpr, "fnr": fnr,
    }  # Finish full aggregate fingerprint.
    return macro_f1, per_class_json, fingerprint  # Return exact derived recovery values and fingerprint.


def validate_recovered_aggregate_fingerprint(
    result_entry: dict, fingerprint: dict, allow_missing: bool = False
) -> None:
    """
    Validate artifact-derived aggregates against authoritative historical metrics.

    :param result_entry: Canonical historical result row.
    :param fingerprint: Aggregate metrics derived or read from exact evidence.
    :param allow_missing: Permit absent aggregate fields only when other aggregates still prove the row.
    :return: None.
    """

    compared = 0  # Require at least one historical aggregate when filling missing model-recovered metrics.
    for metric_name, artifact_value in fingerprint.items():  # Compare aggregates supported by evidence.
        historical_value = resolve_result_metric_float(result_entry, metric_name)  # Read historical value.
        if historical_value is None:  # Require enough row evidence for exact association.
            if allow_missing:  # Permit exact model recovery to fill this absent aggregate.
                continue  # Preserve validation of every remaining historical aggregate.
            raise ValueError(f"Historical row lacks aggregate fingerprint metric: {metric_name}")  # Reject recovery.
        compared += 1  # Count an independently persisted aggregate used for fingerprint validation.
        if not math.isclose(historical_value, artifact_value, rel_tol=1e-12, abs_tol=1e-12):  # Allow noise only.
            message = f"Aggregate fingerprint mismatch for {metric_name}"  # Build rejection detail.
            raise ArtifactFingerprintMismatch(message)  # Reject materially different artifact.
    if not compared:  # Reject rows with no historical aggregate to validate against predictions.
        raise ValueError("Historical row lacks aggregate fingerprint metrics")  # Refuse unproven model association.


def recover_saved_evaluation_metrics(result_entry: dict, artifact_root: Path) -> Optional[Tuple[float, str]]:
    """
    Recover missing Macro and per-class F1 from one exact artifact bundle.

    :param result_entry: Canonical historical result row.
    :param artifact_root: Cache-results directory containing scientific bundles.
    :return: Recovered Macro F1 and per-class JSON, or None when no exact bundle exists.
    """

    artifact_root = artifact_root.resolve()  # Normalize symlinked temporary and production roots.
    directory_name = build_best_artifact_directory_name(result_entry)  # Resolve row artifact candidate.
    artifact_directory = artifact_root / directory_name  # Build candidate beside authoritative result storage.
    validate_output_path(str(artifact_root), str(artifact_directory.resolve()))  # Contain candidate path.
    metadata_path = artifact_directory / "experiment_metrics_metadata.json"  # Require identity-bearing metadata.
    mapping_path = artifact_directory / "class_label_mapping.json"  # Require original deterministic class labels.
    identity_files_exist = metadata_path.is_file() and mapping_path.is_file()  # Require both identity files.
    if not artifact_directory.is_dir() or not identity_files_exist:  # Skip incomplete or absent bundles.
        return None  # Refuse filename-only association.

    metadata = load_exact_artifact_json(metadata_path)  # Load exact bundle provenance.
    validate_saved_artifact_identity(result_entry, artifact_directory, metadata)  # Prove experiment association first.
    class_order = load_saved_artifact_class_order(artifact_directory)  # Prove original class ordering.
    report_json = artifact_directory / "classification_report.json"  # Resolve preferred report evidence.
    report_csv = artifact_directory / "classification_report.csv"  # Resolve report fallback evidence.
    matrix_csv = artifact_directory / "confusion_matrix_raw.csv"  # Resolve exact-count fallback evidence.
    candidates = (report_json, report_csv, matrix_csv)  # Define required recovery priority.
    evidence_paths = [path for path in candidates if path.is_file()]  # Keep available evidence in priority order.
    if not evidence_paths:  # Reject bundles without numeric machine-readable evidence.
        return None  # Leave historical metrics empty.
    last_error = None  # Preserve incomplete artifact diagnostics across fallbacks.
    for evidence_path in evidence_paths:  # Attempt exact evidence in required priority order.
        try:  # Isolate malformed evidence while allowing lower-priority complete evidence.
            if evidence_path.name == "confusion_matrix_raw.csv":  # Derive metrics only from raw exact counts.
                recovered = load_confusion_matrix_recovery(evidence_path, class_order)  # Recover from counts.
            else:  # Read direct sklearn report evidence.
                recovered = load_classification_report_recovery(evidence_path, class_order)  # Recover report metrics.
            macro_f1, per_class_json, fingerprint = recovered  # Unpack chosen exact evidence.
            validate_recovered_aggregate_fingerprint(result_entry, fingerprint)  # Require historical aggregate match.
            return macro_f1, per_class_json  # Accept first complete, matching evidence source.
        except ArtifactFingerprintMismatch:  # Reject whole bundle after any materially different aggregate evidence.
            raise  # Do not accept a lower-priority representation from mismatched bundle.
        except Exception as exc:  # Preserve diagnostic and try next exact representation.
            last_error = exc  # Retain strongest available rejection reason.
    if last_error is not None:  # Emit clear diagnostic after every exact representation fails.
        raise ValueError(str(last_error))  # Reject bundle for this row without mutation.
    return None  # Leave fields empty when no usable exact evidence exists.


def persist_saved_raw_confusion_matrix_if_available(result_entry: dict, artifact_root: Path) -> bool:
    """
    Publish a validated Task 3 raw matrix into the per-run artifact layout.

    :param result_entry: Canonical historical result row.
    :param artifact_root: Cache-results directory containing scientific bundles.
    :return: True when an exact raw matrix was validated and published or reused.
    """

    resolved_root = artifact_root.resolve()  # Normalize the authoritative Cache_Results directory.
    artifact_directory = resolved_root / build_best_artifact_directory_name(result_entry)  # Resolve the identity-bearing Task 3 bundle.
    validate_output_path(str(resolved_root), str(artifact_directory.resolve()))  # Contain historical artifact lookup within Cache_Results.
    metadata_path = artifact_directory / "experiment_metrics_metadata.json"  # Resolve strongest persisted experiment identity.
    mapping_path = artifact_directory / "class_label_mapping.json"  # Resolve validated original class ordering.
    matrix_path = artifact_directory / "confusion_matrix_raw.csv"  # Resolve exact count evidence only.
    if not artifact_directory.is_dir() or not metadata_path.is_file() or not mapping_path.is_file() or not matrix_path.is_file():  # Require a complete identity-bound raw matrix source.
        return False  # Never infer a matrix from classification reports or aggregate metrics.
    metadata = load_exact_artifact_json(metadata_path)  # Load exact bundle provenance.
    validate_saved_artifact_identity(result_entry, artifact_directory, metadata)  # Prove row-to-artifact association.
    class_order = load_saved_artifact_class_order(artifact_directory)  # Preserve exact fitted encoder order.
    _, _, fingerprint = load_confusion_matrix_recovery(matrix_path, class_order)  # Derive validation aggregates from exact counts.
    validate_recovered_aggregate_fingerprint(result_entry, fingerprint)  # Require authoritative historical agreement.
    raw_matrix = load_validated_confusion_matrix_counts(matrix_path, class_order)  # Retain exact integer counts for publication.
    persist_per_run_confusion_matrix_counts(result_entry, raw_matrix, class_order, resolved_root)  # Publish without prediction or invented values.
    return True  # Report exact historical matrix availability.


def per_class_f1_value_is_valid(value: Any) -> bool:
    """
    Return whether one persisted per-class F1 payload is complete and finite.

    :param value: Persisted JSON text or decoded value.
    :return: True when value follows Task 1 per-class metric schema.
    """

    if not has_serialized_value(value):  # Reject empty payloads.
        return False  # Mark value eligible for exact recovery.
    try:  # Contain malformed historical JSON.
        parsed_value = json.loads(value) if isinstance(value, str) else value  # Decode CSV JSON text.
        if not isinstance(parsed_value, list) or not parsed_value:  # Require nonempty class entries.
            return False  # Reject wrong payload shape.
        labels = []  # Track labels to reject ambiguous duplicates.
        for entry in parsed_value:  # Validate every persisted class metric.
            if not isinstance(entry, dict) or "class_label" not in entry or "f1_score" not in entry:  # Require fields.
                return False  # Reject incomplete entry.
            score = float(entry["f1_score"])  # Parse numeric F1 value.
            if not math.isfinite(score):  # Reject NaN and infinity.
                return False  # Mark invalid metric eligible for recovery.
            label_identity = json.dumps(entry["class_label"], sort_keys=True, allow_nan=False)  # Normalize label.
            labels.append(label_identity)  # Track class identity.
        return len(labels) == len(set(labels))  # Accept only unique deterministic class labels.
    except Exception:  # Treat malformed JSON or values as invalid.
        return False  # Allow exact artifact recovery to replace invalid payload.


def backfill_saved_evaluation_metrics(result_df: pd.DataFrame, artifact_root: Path) -> Tuple[pd.DataFrame, int]:
    """
    Fill missing historical Macro and per-class F1 from exact saved artifacts.

    :param result_df: Canonical cache or final-result DataFrame.
    :param artifact_root: Cache-results directory containing scientific bundles.
    :return: Updated DataFrame and number of rows recovered.
    """

    recovered_df = result_df.copy()  # Preserve caller-owned snapshot.
    recovered_count = 0  # Count rows changed by exact evidence.
    for row_index, row in recovered_df.iterrows():  # Inspect canonical rows without changing order.
        row_entry = row.to_dict()  # Build mapping for existing identity and metric readers.
        try:  # Keep one unavailable or mismatched matrix from blocking unrelated historical rows.
            persist_saved_raw_confusion_matrix_if_available(row_entry, artifact_root)  # Reuse exact Task 3 raw counts even when metrics are already complete.
        except Exception as exc:  # Reject unproven matrix publication without changing metric recovery priority.
            experiment_id = row_entry.get("experiment_id", "unknown")  # Identify the affected historical row.
            print(f"{BackgroundColors.YELLOW}[CONFUSION MATRIX RECOVERY REJECTED] {experiment_id}: {exc}{Style.RESET_ALL}")  # Emit clear scientific evidence rejection.
        macro_missing = resolve_result_metric_float(row_entry, "macro_f1_score") is None  # Detect missing Macro F1.
        per_class_value = row_entry.get("per_class_f1_scores")  # Read persisted per-class payload.
        per_class_missing = not per_class_f1_value_is_valid(per_class_value)  # Detect absent or invalid per-class F1.
        if not macro_missing and not per_class_missing:  # Preserve complete rows without artifact parsing.
            continue  # Move to next historical row.
        try:  # Keep one rejected artifact from blocking other rows.
            recovered_metrics = recover_saved_evaluation_metrics(row_entry, artifact_root)  # Attempt exact recovery.
        except Exception as exc:  # Reject identity or aggregate mismatches without mutation.
            experiment_id = row_entry.get("experiment_id", "unknown")  # Identify rejected historical row.
            message = f"[ARTIFACT RECOVERY REJECTED] {experiment_id}: {exc}"  # Build clear diagnostic.
            print(f"{BackgroundColors.YELLOW}{message}{Style.RESET_ALL}")  # Emit rejection.
            continue  # Leave missing fields empty.
        if recovered_metrics is None:  # Leave rows without complete exact evidence untouched.
            continue  # Move to next row.
        macro_f1, per_class_json = recovered_metrics  # Unpack exact recovered metrics.
        if macro_missing:  # Fill only absent Macro F1.
            recovered_df.at[row_index, "macro_f1_score"] = macro_f1  # Preserve any existing valid value.
        if per_class_missing:  # Fill only absent per-class F1.
            if recovered_df["per_class_f1_scores"].dtype != "object":  # Prepare string storage only after recovery.
                per_class_column = recovered_df["per_class_f1_scores"].astype("object")  # Convert column safely.
                recovered_df["per_class_f1_scores"] = per_class_column  # Store JSON-compatible dtype.
            recovered_df.at[row_index, "per_class_f1_scores"] = per_class_json  # Preserve existing JSON.
        recovered_count += 1  # Record one successfully changed row.
    return recovered_df, recovered_count  # Return atomic-writer input and recovery count.


def extract_stacking_model_artifact_context(metadata: dict) -> dict:
    """
    Extract the identity-bound classifier context from companion metadata.

    :param metadata: Parsed classifier companion metadata.
    :return: Exact schema-version-one artifact context.
    """

    context_fields = ("artifact_type", "schema_version", "training_data", "experiment_run", "dataset_path", "source_files", "execution_mode", "attack_types", "target_column", "input_feature_names", "model_feature_names", "feature_set", "hyperparameter_mode", "model_name", "model_class", "model_params", "scaler_class", "scaler_params", "label_encoder_class", "label_classes", "transformer", "pre_split_feature_removal", "test_size", "random_state", "stratified", "sklearn_version", "numpy_version")  # Define every field hashed by the current persisted classifier schema.
    if any(field not in metadata for field in context_fields):  # Require the complete compatibility identity.
        raise ValueError("Classifier metadata lacks required artifact-context fields")  # Reject incomplete provenance.
    return {field: metadata[field] for field in context_fields}  # Preserve exact persisted values used by the artifact hash.


def discover_stacking_model_artifacts(csv_path: str, config: dict, artifact_metadata_cache: Optional[dict] = None) -> List[Tuple[Path, dict, dict]]:
    """
    Discover identity-bearing classifier metadata for one stacking result reference.

    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param config: Runtime configuration dictionary.
    :param artifact_metadata_cache: Optional dataset-local metadata candidate cache.
    :return: Metadata path, full metadata, and artifact context tuples.
    """

    cache_key = str(Path(str(csv_path)).expanduser().resolve())  # Identify one result family for shared metadata discovery.
    if artifact_metadata_cache is not None and cache_key in artifact_metadata_cache:  # Reuse candidates across cache and final storage.
        return artifact_metadata_cache[cache_key]  # Return previously parsed companion metadata.
    models_root = Path(get_stacking_output_dir(csv_path, config)) / "Models"  # Restrict discovery to the existing dataset-local model area.
    if not models_root.is_dir():  # Leave rows untouched when no model area exists.
        if artifact_metadata_cache is not None:  # Cache empty discovery for this maintenance pass.
            artifact_metadata_cache[cache_key] = []  # Avoid repeated directory access.
        return []  # Report no identity-bearing candidates.
    resolved_dataset_path = str(Path(str(csv_path)).expanduser().resolve())  # Resolve the exact result reference once.
    artifacts: List[Tuple[Path, dict, dict]] = []  # Accumulate readable contexts for this dataset reference.
    for metadata_path in sorted(models_root.glob("*/*_meta.json")):  # Inspect only established model companion locations.
        try:  # Preserve unrelated or malformed metadata conservatively.
            metadata = load_exact_artifact_json(metadata_path)  # Parse without ambiguous duplicate keys.
            if not isinstance(metadata, dict):  # Require a structured companion document.
                continue  # Ignore unrelated JSON content.
            context = extract_stacking_model_artifact_context(metadata)  # Recover the exact hashed identity.
            if context.get("dataset_path") != resolved_dataset_path:  # Exclude artifacts for other dataset references.
                continue  # Keep discovery scoped to this result family.
            artifacts.append((metadata_path, metadata, context))  # Retain identity-bearing evidence without loading a model.
        except Exception:
            continue  # Leave unreadable artifacts untouched and unavailable for recovery.
    if artifact_metadata_cache is not None:  # Share parsed candidates with subsequent provenance and metric recovery.
        artifact_metadata_cache[cache_key] = artifacts  # Cache deterministic metadata evidence only.
    return artifacts  # Return deterministic metadata order.


def parse_historical_feature_names(result_entry: dict) -> Optional[List[str]]:
    """
    Parse the ordered feature schema persisted by one historical result row.

    :param result_entry: Canonical historical result row.
    :return: Ordered feature names, or None when provenance is unusable.
    """

    return result_serialization.parse_historical_feature_names(result_entry, ast=ast, json=json)


def format_historical_model_recovery_identity(result_entry: dict) -> str:
    """
    Format one historical recovery target with its distinguishing fields.

    :param result_entry: Canonical historical result row.
    :return: Concise run, model, feature, hyperparameter, and experiment identity.
    """

    run_value = result_entry.get("experiment_run", "unknown")  # Read authoritative persisted run.
    model_name = result_entry.get("model_name", "unknown")  # Read logical classifier identity.
    feature_set = result_entry.get("feature_set", "unknown")  # Read feature-set identity.
    hyperparameter_mode = resolve_hyperparameter_mode_from_row(result_entry)  # Normalize persisted hyperparameter mode.
    experiment_id = result_entry.get("experiment_id", "unknown")  # Read diagnostic experiment identifier.
    return f"Run {run_value} | {model_name} | {feature_set} | {hyperparameter_mode} | Experiment ID: {experiment_id}"  # Distinguish combinations sharing one experiment identifier.


def describe_stacking_model_context_mismatch(result_entry: dict, csv_path: str, metadata: dict, context: dict) -> Optional[str]:
    """
    Describe the first decisive incompatibility between one row and artifact context.

    :param result_entry: Canonical historical result row.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param metadata: Complete classifier companion metadata.
    :param context: Exact hashed artifact context.
    :return: Deterministic incompatibility reason, or None for an exact match.
    """

    return artifact_context.describe_stacking_model_context_mismatch(
        result_entry,
        csv_path,
        metadata,
        context,
        LabelEncoder=LabelEncoder,
        PCA=PCA,
        Path=Path,
        StandardScaler=StandardScaler,
        hashlib=hashlib,
        json=json,
        math=math,
        normalize_artifact_identity_value=normalize_artifact_identity_value,
        normalize_metadata_for_json=normalize_metadata_for_json,
        parse_historical_feature_names=parse_historical_feature_names,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        resolve_result_metric_float=resolve_result_metric_float,
        stacking_model_context_matches_result=stacking_model_context_matches_result,
    )


def stacking_model_context_matches_result(result_entry: dict, csv_path: str, metadata: dict, context: dict) -> bool:
    """
    Return whether classifier metadata proves compatibility with one historical row.

    :param result_entry: Canonical historical result row.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param metadata: Complete classifier companion metadata.
    :param context: Exact hashed artifact context.
    :return: True only for a complete row-to-model identity match.
    """

    return artifact_context.stacking_model_context_matches_result(
        result_entry,
        csv_path,
        metadata,
        context,
        LabelEncoder=LabelEncoder,
        PCA=PCA,
        Path=Path,
        StandardScaler=StandardScaler,
        hashlib=hashlib,
        json=json,
        math=math,
        normalize_artifact_identity_value=normalize_artifact_identity_value,
        normalize_metadata_for_json=normalize_metadata_for_json,
        parse_historical_feature_names=parse_historical_feature_names,
        parse_persisted_experiment_run_value=parse_persisted_experiment_run_value,
        resolve_canonical_dataset_identity=resolve_canonical_dataset_identity,
        resolve_persisted_augmentation_ratio=resolve_persisted_augmentation_ratio,
        resolve_persisted_data_augmentation_enabled=resolve_persisted_data_augmentation_enabled,
        resolve_result_metric_float=resolve_result_metric_float,
    )


def resolve_historical_stacking_model_artifact(result_entry: dict, csv_path: str, config: dict, artifacts: Optional[List[Tuple[Path, dict, dict]]] = None, artifact_metadata_cache: Optional[dict] = None) -> Tuple[Path, dict, dict, str]:
    """Delegate to :func:`model_artifacts.resolve_historical_stacking_model_artifact` with the active runtime."""
    return model_artifacts.resolve_historical_stacking_model_artifact(
        result_entry, csv_path, config, artifacts, artifact_metadata_cache, _runtime=sys.modules[__name__],
    )


def backfill_exported_model_filenames(result_df: pd.DataFrame, csv_path: str, config: dict, artifact_metadata_cache: Optional[dict] = None) -> Tuple[pd.DataFrame, dict]:
    """
    Fill missing historical model basenames from exact companion metadata.

    :param result_df: Canonical cache or final-result DataFrame.
    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param config: Runtime configuration dictionary.
    :param artifact_metadata_cache: Optional shared dataset-local metadata candidate cache.
    :return: Updated DataFrame and provenance recovery outcome counts.
    """

    recovered_df = result_df.copy()  # Preserve caller-owned storage snapshot.
    outcomes = {"recovered": 0, "no_exact_artifact": 0, "incompatible": 0, "ambiguous": 0}  # Count metadata-only maintenance outcomes.
    pending_rows = [(row_index, row.to_dict()) for row_index, row in recovered_df.iterrows() if not has_serialized_value(row.get("exported_model_filename"))]  # Select rows with unknown artifact provenance only.
    if not pending_rows:  # Avoid filesystem discovery for already populated storage.
        return recovered_df, outcomes  # Preserve idempotent content without artifact work.
    for row_index, row_entry in pending_rows:  # Attempt each unknown historical association independently.
        try:  # Keep one unavailable artifact from blocking unrelated rows.
            _, _, _, model_filename = resolve_historical_stacking_model_artifact(row_entry, csv_path, config, artifact_metadata_cache=artifact_metadata_cache)  # Prove unique full-context association and pair integrity.
        except FileNotFoundError as exc:
            outcomes["no_exact_artifact"] += 1  # Count rows lacking exact compatible metadata.
            verbose_output(f"{BackgroundColors.YELLOW}[MODEL PROVENANCE SKIPPED] {format_historical_model_recovery_identity(row_entry)} | Reason: {exc}{Style.RESET_ALL}", config=config)  # Emit combination-specific absence diagnostic.
            continue  # Preserve genuinely empty filename.
        except RuntimeError as exc:
            outcomes["ambiguous"] += 1  # Count identities with multiple exact candidates.
            print(f"{BackgroundColors.YELLOW}[MODEL PROVENANCE AMBIGUOUS] {format_historical_model_recovery_identity(row_entry)} | Reason: {exc}{Style.RESET_ALL}")  # Emit combination-specific ambiguity diagnostic.
            continue  # Refuse arbitrary candidate selection.
        except Exception as exc:
            outcomes["incompatible"] += 1  # Count malformed, missing, stale, or integrity-failed pairs.
            print(f"{BackgroundColors.YELLOW}[MODEL PROVENANCE REJECTED] {format_historical_model_recovery_identity(row_entry)} | Reason: {exc}{Style.RESET_ALL}")  # Emit combination-specific rejection reason.
            continue  # Leave unknown provenance empty.
        if recovered_df["exported_model_filename"].dtype != "object":  # Prepare basename storage only after exact recovery.
            recovered_df["exported_model_filename"] = recovered_df["exported_model_filename"].astype("object")  # Preserve string values without coercion.
        recovered_df.at[row_index, "exported_model_filename"] = model_filename  # Update only provenance metadata.
        outcomes["recovered"] += 1  # Count one successfully changed historical row.
    return recovered_df, outcomes  # Return existing atomic-writer input and factual counts.


def reconstruct_historical_test_population(context: dict, loaded_bundle: dict, evaluation_df: pd.DataFrame, evaluation_source_files: List[str], evaluation_attack_types: Any) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Reconstruct one exact historical test partition from the loaded evaluation population.

    :param context: Validated classifier artifact context.
    :param loaded_bundle: Strictly validated fitted classifier bundle.
    :param evaluation_df: Already-loaded production evaluation DataFrame.
    :param evaluation_source_files: Ordered source files used to build the loaded DataFrame.
    :param evaluation_attack_types: Loaded combined-files attack scope, or None for separate files.
    :return: Test row indices, encoded test labels, and training sample count.
    """

    sklearn_module = sys.modules.get("sklearn")  # Resolve active library version used by split code.
    if context.get("sklearn_version") != str(getattr(sklearn_module, "__version__", "unknown")) or context.get("numpy_version") != str(np.__version__):  # Require the same split implementation versions.
        raise ValueError("Current sklearn or NumPy version differs from classifier provenance")  # Refuse an unproven historical split.
    test_size_value = context.get("test_size")  # Read the persisted split fraction.
    if context.get("pre_split_feature_removal") is not False or context.get("stratified") is not True or not isinstance(test_size_value, (int, float)) or isinstance(test_size_value, bool) or float(test_size_value) != 0.2:  # Require supported production split semantics.
        raise ValueError("Classifier provenance uses unsupported split semantics")  # Refuse approximate reconstruction.
    source_metadata = context.get("source_files")  # Read ordered original source provenance.
    if not isinstance(source_metadata, list) or not source_metadata:  # Require exact source population metadata.
        raise ValueError("Classifier provenance lacks ordered source files")  # Refuse missing data identity.
    source_files: List[str] = []  # Accumulate exact source paths in persisted order.
    for source_index, source_entry in enumerate(source_metadata):  # Validate every source before loading data.
        if not isinstance(source_entry, dict) or source_entry.get("index") != source_index:  # Require deterministic ordering.
            raise ValueError("Classifier source ordering is invalid")  # Reject reordered provenance.
        source_path = Path(str(source_entry.get("path", ""))).expanduser().resolve()  # Resolve persisted source.
        if not source_path.is_file():  # Require original bytes to remain available.
            raise FileNotFoundError(f"Classifier source file is unavailable: {source_path}")  # Refuse substituted data.
        source_stat = source_path.stat()  # Read current provenance properties.
        if int(source_entry.get("size", -1)) != int(source_stat.st_size) or int(source_entry.get("mtime_ns", -1)) != int(source_stat.st_mtime_ns):  # Require unchanged source identity.
            raise ValueError(f"Classifier source provenance changed: {source_path}")  # Refuse altered datasets.
        source_files.append(str(source_path))  # Preserve validated source order.
    active_source_files = [str(Path(str(source_file)).expanduser().resolve()) for source_file in evaluation_source_files]  # Normalize the already-loaded source order.
    if source_files != active_source_files:  # Require the active in-memory population to use exact persisted sources and ordering.
        raise ValueError("Loaded evaluation source ordering differs from classifier provenance")  # Refuse another population without disk fallback.
    execution_mode = context.get("execution_mode")  # Read established population construction mode.
    if execution_mode == "combined_files":  # Validate the supplied combined-files population scope.
        if normalize_metadata_for_json(evaluation_attack_types) != context.get("attack_types"):  # Require identical loaded class scope.
            raise ValueError("Loaded combined attack scope differs from classifier provenance")  # Reject another combined population.
    elif execution_mode != "separate_files" or len(source_files) != 1 or evaluation_attack_types is not None:  # Require exact separate-file population semantics.
        raise ValueError("Loaded evaluation population is incompatible with classifier execution mode")  # Refuse uncertain population use.
    target_column = str(context.get("target_column", ""))  # Read target identity from proven artifact context.
    if evaluation_df is None or evaluation_df.empty or target_column not in evaluation_df.columns or str(evaluation_df.columns[-1]) != target_column:  # Require exact target placement and identity.
        raise ValueError("Historical target schema differs from classifier provenance")  # Reject changed preprocessing output.
    persisted_input_feature_names = [str(feature) for feature in context.get("input_feature_names", [])]  # Read identity-bound historical feature metadata.
    input_feature_names = [str(feature) for feature in feature_columns_without_lstm_metadata(persisted_input_feature_names)]  # Reproduce numeric scaling semantics by excluding only reserved nonnumeric sequence provenance.
    current_feature_names = [str(column) for column, dtype in evaluation_df.dtypes.items() if str(column) != target_column and not is_lstm_metadata_column(column) and pd.api.types.is_numeric_dtype(dtype)]  # Rebuild numeric schema without copying active rows.
    if not input_feature_names or current_feature_names != input_feature_names:  # Require exact feature ordering.
        raise ValueError("Historical input feature schema differs from classifier provenance")  # Reject reordered or removed inputs.
    target_values = evaluation_df[target_column].to_numpy(copy=False)  # Recover original target values without fitting an encoder.
    label_encoder = loaded_bundle["label_encoder"]  # Reuse the persisted fitted label mapping.
    if normalize_metadata_for_json(np.unique(target_values)) != context.get("label_classes"):  # Require the complete original class universe.
        raise ValueError("Historical target classes differ from classifier provenance")  # Reject changed labels.
    sample_indices: np.ndarray = np.arange(target_values.shape[0], dtype=np.int64)  # Reproduce index-based production splitting.
    train_idx, test_idx = train_test_split(sample_indices, test_size=float(context["test_size"]), random_state=int(context["random_state"]), stratify=target_values)  # Reproduce exact historical stratified split.
    y_test = np.asarray(label_encoder.transform(target_values[test_idx]), dtype=np.int64)  # Transform with persisted encoder only.
    return np.asarray(test_idx, dtype=np.int64), y_test, len(train_idx)  # Cache only lightweight split evidence, never a model-sized test matrix.


@contextmanager
def report_historical_recovery_stage(
    result_entry: dict, progress: str, stage: str, config: dict,
    start_detail: str = "", completed_detail: str = "", heartbeat: bool = True,
) -> Iterator[None]:
    """
    Report one historical recovery stage with scoped periodic activity.

    :param result_entry: Authoritative cached experiment row.
    :param progress: Position within the current historical recovery pass.
    :param stage: Current blocking recovery operation.
    :param config: Active run configuration containing the progress interval.
    :param start_detail: Optional factual operation details for the start record.
    :param completed_detail: Optional factual result details after success.
    :param heartbeat: Whether this stage can require periodic activity records.
    :return: Context scope that preserves the wrapped operation's outcome.
    """

    def emit(message: str) -> None:  # Keep stage output failures from changing recovery outcomes.
        try:  # Preserve the wrapped operation when the output stream is unavailable.
            print(message, flush=True)  # Publish one complete line to the existing logger.
        except Exception:  # Isolate logging failures from scientific execution.
            pass  # Leave the original recovery outcome unchanged.

    def format_eta(elapsed_seconds: float) -> str:  # Describe remaining time from the available historical timing.
        if prediction_estimate is None:  # Require a recorded duration before estimating completion.
            return "unavailable (no historical timing)"  # Avoid inventing estimator progress.
        remaining_seconds = prediction_estimate[0] - elapsed_seconds  # Subtract prediction stage time.
        if remaining_seconds <= 0:  # Avoid a false zero ETA after the historical duration expires.
            return "unavailable (historical duration exceeded)"  # Avoid a false deadline.
        return f"~{calculate_execution_time(remaining_seconds)} ({prediction_estimate[1]})"  # Name source.

    def format_stage_heartbeat(elapsed_label: str) -> str:  # Add prediction ETA to the existing stage heartbeat.
        message = f"{prefix} | Still running | Elapsed: {elapsed_label}"  # Show stage and elapsed time.
        if stage == "Prediction":  # Show an estimate only for the requested opaque prediction stage.
            message += f" | ETA: {format_eta(time.monotonic() - started)}"  # Use the same monotonic stage clock.
        return message  # Leave every other stage heartbeat unchanged.

    prefix = (  # Bind immutable experiment and stage identity.
        f"[MODEL RECOVERY {progress}] "  # Include the current recovery position.
        f"{format_historical_model_recovery_identity(result_entry)} | Stage: {stage}"  # Include the cached experiment.
    )  # Finish the stage identity.
    prediction_estimate: Optional[Tuple[float, str]] = None  # Keep prediction ETA absent for other recovery stages.
    if stage == "Prediction":  # Read only the active cached row's recorded runtime evidence.
        inference_seconds = resolve_runtime_elapsed_seconds(result_entry.get("inference_time_s"))  # Use inference time.
        if inference_seconds is not None:  # Use the comparable historical prediction phase when available.
            prediction_estimate = (inference_seconds, "historical inference time")  # Preserve its provenance in logs.
        else:  # Older cache rows may predate prediction-only phase timing.
            total_seconds = resolve_runtime_elapsed_seconds(result_entry.get("elapsed_time_s"))  # Read full-run time.
            if total_seconds is not None:  # Offer a rough reference without presenting it as prediction timing.
                prediction_estimate = (total_seconds, "historical full run; includes training")  # Explain the fallback.
    configured_minutes = config.get("evaluation", {}).get(  # Read the shared progress interval.
        "training_progress_interval_minutes", DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES  # Reuse its fallback.
    )  # Finish interval selection.
    interval_minutes = validate_training_progress_interval_minutes(configured_minutes)  # Reuse its validated minutes.
    monitor = TrainingProgress(  # Reuse the existing scoped timer and stop event.
        None, "Historical recovery", calculate_execution_time,  # Keep training-specific fields absent.
        output_stream=sys.stdout, heartbeat=heartbeat,  # Emit stage activity to the active logger.
        report_interval_seconds=interval_minutes * 60.0,  # Use the configured cadence.
        heartbeat_message_formatter=format_stage_heartbeat,  # Include stage and optional ETA.
    )  # Finish the scoped monitor.
    started = time.monotonic()  # Time this stage without relying on wall-clock adjustments.
    eta_suffix = f" | ETA: {format_eta(0.0)}" if stage == "Prediction" else ""  # Show the initial prediction estimate.
    emit(f"{prefix} | Starting{start_detail}{eta_suffix}")  # Announce the operation before it blocks.
    try:  # Preserve the operation's original success or failure.
        with monitor:  # Stop the heartbeat before the next stage can begin.
            yield  # Execute the existing recovery operation unchanged.
    except BaseException as exc:  # Identify the failing stage without changing its exception.
        elapsed = calculate_execution_time(time.monotonic() - started)  # Format elapsed failure time.
        emit(f"{prefix} | FAILED after {elapsed} | Error: {exc}")  # Report the original failure.
        raise  # Preserve the original recovery failure.
    else:  # Report only stages that finished successfully.
        elapsed = calculate_execution_time(time.monotonic() - started)  # Format elapsed completion time.
        emit(f"{prefix} | Completed in {elapsed}{completed_detail}")  # Report completed stage.


def recover_metrics_from_stacking_model(
    result_entry: dict, csv_path: str, config: dict,
    artifacts: Optional[List[Tuple[Path, dict, dict]]], evaluation_data_cache: dict,
    evaluation_df: pd.DataFrame, evaluation_source_files: List[str], evaluation_attack_types: Any,
    progress: str, missing_metric_fields: List[str],
    artifact_metadata_cache: Optional[dict] = None,
) -> Tuple[dict, str]:
    """Delegate to :func:`model_artifacts.recover_metrics_from_stacking_model` with the active runtime."""
    return model_artifacts.recover_metrics_from_stacking_model(
        result_entry, csv_path, config, artifacts, evaluation_data_cache, evaluation_df,
        evaluation_source_files, evaluation_attack_types, progress, missing_metric_fields,
        artifact_metadata_cache, _runtime=sys.modules[__name__],
    )


def backfill_saved_model_metrics(
    result_df: pd.DataFrame, csv_path: str, config: dict, evaluation_df: pd.DataFrame,
    evaluation_source_files: List[str], evaluation_attack_types: Any, cache_dict: dict,
    model_metric_cache: Optional[dict] = None, evaluation_data_cache: Optional[dict] = None,
    artifact_metadata_cache: Optional[dict] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Delegate to :func:`model_artifacts.backfill_saved_model_metrics` with the active runtime."""
    return model_artifacts.backfill_saved_model_metrics(
        result_df, csv_path, config, evaluation_df, evaluation_source_files, evaluation_attack_types,
        cache_dict, model_metric_cache, evaluation_data_cache, artifact_metadata_cache,
        _runtime=sys.modules[__name__],
    )


def synchronize_historical_recovery_to_final(csv_path: str, result_entry: dict, config: dict) -> None:
    """
    Copy recovered cache provenance and metrics into an existing matching final row.

    :param csv_path: Dataset file or directory identity used by stacking storage.
    :param result_entry: Fully normalized recovered cache row.
    :param config: Run-specific runtime configuration dictionary.
    :return: None.
    """

    run_index = get_current_experiment_run(config)  # Resolve the exact logical run represented by the recovered cache row.
    final_path = str(get_stacking_results_file_path(csv_path, config=config, experiment_run=run_index, legacy=False))  # Resolve the corresponding run-specific final file.
    backup_path = get_cache_backup_path(final_path)  # Resolve its synchronized backup.
    if not os.path.isfile(final_path) and not os.path.isfile(backup_path):  # Leave absent final storage for normal later export.
        return  # Avoid creating a final-result file from cache maintenance alone.
    with cache_file_lock(final_path, exclusive=True):  # Hold the final lock only for short read, merge, and atomic publication.
        primary_df = None  # Track validated primary content.
        backup_df = None  # Track validated backup content.
        if os.path.isfile(final_path):  # Read existing primary when present.
            try:  # Exclude invalid primary content from authoritative merging.
                primary_df = read_validated_final_results_file(final_path, config=config, expected_experiment_run=run_index)  # Normalize the current primary.
            except Exception:  # Preserve existing recovery behavior through the backup.
                primary_df = None  # Mark primary unavailable.
        if os.path.isfile(backup_path):  # Read existing backup when present.
            try:  # Exclude invalid backup content from authoritative merging.
                backup_df = read_validated_final_results_file(backup_path, config=config, expected_experiment_run=run_index)  # Normalize the current backup.
            except Exception:  # Preserve valid primary content when backup is unusable.
                backup_df = None  # Mark backup unavailable.
        frames = [frame for frame in (backup_df, primary_df) if frame is not None]  # Preserve primary precedence over backup duplicates.
        if not frames:  # Leave unusable final storage untouched.
            return  # Avoid fabricating a replacement without validated rows.
        merged_df = normalize_final_results_dataframe(pd.concat(frames, ignore_index=True), config, run_index, final_path)  # Build authoritative final snapshot.
        target_identity = build_cache_identity_from_row(result_entry)  # Reuse production result identity.
        changed = False  # Track whether matching final content gains recovery data.
        for row_index, row in merged_df.iterrows():  # Locate exact matching final representation.
            if build_cache_identity_from_row(row) != target_identity:  # Ignore every unrelated experiment row.
                continue  # Advance without mutation.
            for column in (  # Copy only proven missing metrics and provenance.
                "accuracy", "weighted_precision", "weighted_recall", "weighted_f1_score",  # Add aggregates.
                "fpr", "fnr", "macro_f1_score", "per_class_f1_scores", "exported_model_filename",  # Add others.
            ):  # Visit each recoverable field.
                recovered_value = result_entry.get(column)  # Read cache-authoritative recovered value.
                if column == "per_class_f1_scores":  # Validate structured per-class final content.
                    current_valid = per_class_f1_value_is_valid(row.get(column))  # Preserve valid JSON.
                elif column == "exported_model_filename":  # Validate portable provenance content.
                    current_valid = has_serialized_value(row.get(column))  # Preserve existing basename.
                else:  # Validate numeric final content.
                    current_valid = resolve_result_metric_float(row, column) is not None  # Preserve finite values.
                if has_serialized_value(recovered_value) and not current_valid:  # Fill only absent final values.
                    if (  # Prepare text only for JSON and model basenames.
                        column in {"per_class_f1_scores", "exported_model_filename"}  # Select text fields.
                        and merged_df[column].dtype != "object"  # Exclude existing text columns.
                    ):  # Finish text conversion condition.
                        merged_df[column] = merged_df[column].astype("object")  # Preserve JSON and basename text.
                    merged_df.at[row_index, column] = recovered_value  # Reuse recovery without another model operation.
                    changed = True  # Mark final snapshot for publication.
            break  # Stop after the unique production identity.
        if changed:  # Publish only when an existing final row gained data.
            persist_final_results_dataframe_atomically(final_path, merged_df, primary_df, backup_df, config=config, expected_experiment_run=run_index)  # Keep primary and backup transactionally consistent.


def recover_loaded_cache_model_metrics(csv_path: str, evaluation_df: pd.DataFrame, evaluation_source_files: List[str], evaluation_attack_types: Any, config: dict, run_numbers: Optional[List[int]] = None) -> dict:
    """Delegate to :func:`model_artifacts.recover_loaded_cache_model_metrics` with the active runtime."""
    return model_artifacts.recover_loaded_cache_model_metrics(
        csv_path, evaluation_df, evaluation_source_files, evaluation_attack_types, config, run_numbers,
        _runtime=sys.modules[__name__],
    )


def persist_best_result_artifacts_safely(result_entry: dict, y_true: Any, y_pred: Any, label_classes: Any, cache_ref_file: str, config: dict) -> Optional[str]:  # Persist artifacts without changing durable experiment success.
    """
    Persist new-best artifacts while isolating artifact failures from cache state.

    :param result_entry: Persisted result row containing metrics and identity.
    :param y_true: Exact true labels used by metric calculation.
    :param y_pred: Exact predictions used by metric calculation.
    :param label_classes: Original class names in fitted encoder order.
    :param cache_ref_file: Dataset reference used by existing cache placement.
    :param config: Active runtime configuration dictionary.
    :return: Artifact directory path or None when persistence fails.
    """

    try:  # Isolate observational artifact persistence from authoritative cache success.
        artifact_path = persist_best_result_artifacts(result_entry, y_true, y_pred, label_classes, cache_ref_file, config)  # Persist exact evaluation evidence atomically.
        print(f"{BackgroundColors.GREEN}[NEW BEST ARTIFACTS] Saved scientific evaluation bundle: {BackgroundColors.CYAN}{artifact_path}{Style.RESET_ALL}")  # Report successful bundle publication.
        return artifact_path  # Return published path to callers needing confirmation.
    except Exception as artifact_error:  # Preserve valid cached result when auxiliary artifact writing fails.
        print(f"{BackgroundColors.YELLOW}[WARNING] New-best scientific artifact persistence failed: {artifact_error}{Style.RESET_ALL}")  # Make artifact failure visible in production logs.
        send_exception_via_telegram(type(artifact_error), artifact_error, artifact_error.__traceback__)  # Reuse established remote failure reporting.
        return None  # Report artifact failure without altering metrics or cache state.


def register_known_best_result(result_entry: dict) -> None:
    """
    Register one known result without sending notifications.

    :param result_entry: Result entry already known to the execution.
    :return: None.
    """

    dataset_identity = resolve_result_dataset_identity(result_entry)  # Resolve exact result-row dataset identity.
    f1_value = resolve_result_metric_float(result_entry, "weighted_f1_score")  # Resolve comparable weighted F1 value with legacy read fallback.
    if dataset_identity is None or f1_value is None:  # Ignore rows without comparable dataset and F1.
        return  # Leave best state unchanged.
    current_best = NEW_BEST_RESULTS_BY_DATASET.get(dataset_identity)  # Read current dataset best state.
    current_f1 = resolve_result_metric_float(current_best, "weighted_f1_score") if isinstance(current_best, dict) else None  # Resolve current best weighted F1.
    if current_f1 is None or f1_value > current_f1:  # Use strict F1 improvement for state updates.
        NEW_BEST_RESULTS_BY_DATASET[dataset_identity] = copy.deepcopy(result_entry)  # Store an isolated copy of the authoritative row.


def initialize_new_best_result_state(reference_path: str, cache_dict: Optional[dict], config: Optional[dict] = None) -> None:
    """
    Initialize dataset best state from authoritative loaded result sources.

    :param reference_path: Dataset file or directory path used by active result storage.
    :param cache_dict: Cache mapping loaded by the active execution flow.
    :param config: Runtime configuration dictionary.
    :return: None.
    """

    if config is None:  # Preserve established configuration fallback.
        config = CONFIG  # Use global configuration.
    with NEW_BEST_RESULTS_LOCK:  # Serialize initialization with result completion notifications.
        for known_result in (cache_dict or {}).values():  # Seed from cache rows the active flow loaded.
            if isinstance(known_result, dict):  # Accept only result mappings.
                register_known_best_result(known_result)  # Register without notification.
        for final_path in (get_stacking_results_file_path(reference_path, config=config), Path(get_cache_backup_path(str(get_stacking_results_file_path(reference_path, config=config))))):  # Include active final result and backup when present.
            if not final_path.is_file():  # Skip absent final sources.
                continue  # Move to the next source.
            try:  # Keep legacy final read failures nonfatal.
                final_df = read_validated_final_results_file(str(final_path), config=config)  # Read through production final-result validation.
                for final_result in deserialize_cache_dataframe(normalize_cache_dataframe(final_df, config=config)).values():  # Convert final rows into production result entries.
                    register_known_best_result(final_result)  # Register without notification.
            except Exception as exc:  # Report unusable final source without blocking experiments.
                print(f"{BackgroundColors.YELLOW}Warning: New-best initialization skipped final result source {BackgroundColors.CYAN}{final_path}{BackgroundColors.YELLOW}: {exc}{Style.RESET_ALL}")  # Log skipped historical source.


def notify_new_best_result_if_applicable(result_entry: dict, y_true: Any = None, y_pred: Any = None, label_classes: Any = None, cache_ref_file: Optional[str] = None, config: Optional[dict] = None) -> bool:  # Compare through existing semantics and optionally persist exact evaluation evidence.
    """
    Notify when one new result establishes a dataset-specific best F1.

    :param result_entry: Newly completed and persisted result entry.
    :param y_true: Exact true labels used by metric calculation, when locally available.
    :param y_pred: Exact predictions used by metric calculation, when locally available.
    :param label_classes: Original class names in fitted encoder order, when locally available.
    :param cache_ref_file: Dataset reference used by existing cache placement, when locally available.
    :param config: Active runtime configuration dictionary, when locally available.
    :return: True when a new-best notification was emitted or attempted.
    """

    dataset_identity = resolve_result_dataset_identity(result_entry)  # Resolve exact result-row dataset identity.
    f1_value = resolve_result_metric_float(result_entry, "weighted_f1_score")  # Resolve comparable weighted F1 value with legacy read fallback.
    if dataset_identity is None or f1_value is None:  # Ignore incomplete or malformed rows.
        return False  # Report no notification.
    with NEW_BEST_RESULTS_LOCK:  # Make comparison and update atomic within this process.
        previous_best = NEW_BEST_RESULTS_BY_DATASET.get(dataset_identity)  # Read prior dataset best before current update.
        previous_f1 = resolve_result_metric_float(previous_best, "weighted_f1_score") if isinstance(previous_best, dict) else None  # Resolve prior weighted F1.
        if previous_f1 is not None and f1_value <= previous_f1:  # Enforce strict F1 improvement only.
            return False  # Report no notification for lower or tied F1.
        message = build_new_best_result_message(result_entry, previous_best if isinstance(previous_best, dict) else None)  # Build notification before state mutation.
        NEW_BEST_RESULTS_BY_DATASET[dataset_identity] = copy.deepcopy(result_entry)  # Update best state exactly once for this completed row.
    print(f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}{message}{Style.RESET_ALL}")  # Emit clear terminal notification with existing colors.
    try:  # Isolate Telegram transport from experiment execution.
        send_telegram_message(TELEGRAM_BOT, message)  # Reuse established Telegram mechanism.
    except Exception as telegram_error:  # Preserve existing failure-handling style for notification transport.
        print(f"{BackgroundColors.YELLOW}New-best Telegram notification failed: {telegram_error}{Style.RESET_ALL}")  # Log transport failure without corrupting execution.
    if y_true is not None and y_pred is not None and label_classes is not None and cache_ref_file is not None:  # Persist artifacts only when exact local evaluation data accompanies a genuine new best.
        persist_best_result_artifacts_safely(result_entry, y_true, y_pred, label_classes, cache_ref_file, config if isinstance(config, dict) else CONFIG)  # Preserve evidence after authoritative cache persistence and comparison.
    return True  # Report notification attempt.


def build_feature_process_notification_result(result_entry: dict) -> dict:  # Reduce one persisted result to small Telegram fields
    """
    Build a matrix-free notification result from one persisted cache row.

    :param result_entry: Persisted classifier result entry.
    :return: Small scalar-only notification result mapping.
    """

    fields = ("dataset", "feature_set", "experiment_run", "hyperparameter_mode", "model_name", "execution_mode", "experiment_mode", "augmentation_ratio", "accuracy", "weighted_precision", "weighted_recall", "weighted_f1_score", "macro_f1_score", "per_class_f1_scores", "fpr", "fnr", "elapsed_time_s")  # List only fields required for identity, completion, and cache notifications.
    notification_result = {field: result_entry.get(field) for field in fields}  # Exclude estimators, matrices, predictions, probabilities, and feature lists.
    for metric_name in ("weighted_precision", "weighted_recall", "weighted_f1_score"):  # Populate canonical weighted metrics from legacy rows.
        notification_result[metric_name] = resolve_result_metric_float(result_entry, metric_name)  # Apply read-only compatibility aliases.
    return notification_result  # Return canonical scalar notification fields.


def describe_process_exit_signal(exitcode: Optional[int]) -> Optional[str]:  # Resolve a multiprocessing negative exit code to a signal name
    """
    Resolve a negative multiprocessing exit code to a signal name.

    :param exitcode: Child process exit code, or None when unavailable.
    :return: Signal name when determinable, otherwise None.
    """

    if exitcode is None or int(exitcode) >= 0:  # Reject absent or non-signal exits.
        return None  # Return no signal name.
    try:  # Resolve the POSIX signal number through the standard library.
        return signal.Signals(abs(int(exitcode))).name  # Return canonical signal name such as SIGKILL.
    except ValueError:  # Preserve reporting when Python does not know the signal number.
        return f"Signal {abs(int(exitcode))}"  # Return numeric signal fallback.


def capture_stacking_resource_diagnostics(context: Optional[dict] = None) -> dict:  # Capture failure-time memory, swap, process, and cgroup facts
    """
    Capture failure-time resource diagnostics from the coordinator process.

    :param context: Optional failure metadata gathered by the coordinator.
    :return: Resource diagnostic mapping with only facts available to this process.
    """

    context = context or {}  # Normalize absent context to an empty mapping.
    failure = context.get("failure") or {}  # Read child failure metadata when available.
    diagnostics = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "coordinator_pid": os.getpid(), "child_pid": failure.get("pid") or failure.get("child_pid") or context.get("child_pid")}  # Start with process identities available after child death.
    try:  # Read current system RAM counters through psutil.
        virtual_memory = psutil.virtual_memory()  # Capture current virtual-memory state.
        diagnostics["system_memory"] = {"total": int(getattr(virtual_memory, "total", 0)), "available": int(getattr(virtual_memory, "available", 0)), "used": int(getattr(virtual_memory, "used", 0)), "percent": float(getattr(virtual_memory, "percent", 0.0))}  # Store compact RAM counters.
    except Exception as exc:  # Preserve resource diagnostics when psutil memory reading fails.
        diagnostics["system_memory_error"] = str(exc)  # Store psutil RAM failure text.
    try:  # Read current swap counters through psutil.
        swap_memory = psutil.swap_memory()  # Capture current swap state.
        diagnostics["system_swap"] = {"total": int(getattr(swap_memory, "total", 0)), "used": int(getattr(swap_memory, "used", 0)), "free": int(getattr(swap_memory, "free", 0)), "percent": float(getattr(swap_memory, "percent", 0.0))}  # Store compact swap counters.
    except Exception as exc:  # Preserve resource diagnostics when psutil swap reading fails.
        diagnostics["system_swap_error"] = str(exc)  # Store psutil swap failure text.
    try:  # Read coordinator process counters still available after child death.
        process_memory = psutil.Process(os.getpid()).memory_info()  # Capture coordinator RSS and VMS.
        diagnostics["coordinator_memory"] = {"rss": int(getattr(process_memory, "rss", 0)), "vms": int(getattr(process_memory, "vms", 0))}  # Store compact coordinator counters.
    except Exception as exc:  # Preserve resource diagnostics when process reading fails.
        diagnostics["coordinator_memory_error"] = str(exc)  # Store process counter failure text.
    cgroup_dirs = []  # Collect Linux cgroup directories visible from this process.
    try:  # Resolve cgroup v2 directory from /proc when available.
        with open("/proc/self/cgroup", "r", encoding="utf-8") as cgroup_file:  # Open current process cgroup membership.
            for line in cgroup_file:  # Parse every membership line.
                relative_path = line.strip().split(":")[-1].lstrip("/")  # Extract the cgroup-relative path.
                cgroup_dir = Path("/sys/fs/cgroup") / relative_path if relative_path else Path("/sys/fs/cgroup")  # Resolve the visible cgroup directory.
                if cgroup_dir not in cgroup_dirs:  # Avoid duplicate cgroup directory reads.
                    cgroup_dirs.append(cgroup_dir)  # Record one cgroup directory.
    except Exception as exc:  # Preserve resource diagnostics when /proc cgroup data is unavailable.
        diagnostics["cgroup_membership_error"] = str(exc)  # Store cgroup membership failure text.
    if Path("/sys/fs/cgroup").is_dir() and Path("/sys/fs/cgroup") not in cgroup_dirs:  # Include the root cgroup directory when visible.
        cgroup_dirs.append(Path("/sys/fs/cgroup"))  # Record the root cgroup directory.
    cgroup_values = {}  # Collect readable cgroup memory and process limit files.
    for cgroup_dir in cgroup_dirs:  # Read every visible cgroup directory.
        for filename in ("memory.current", "memory.max", "memory.high", "memory.events", "memory.events.local", "memory.swap.current", "memory.swap.max", "pids.current", "pids.max"):  # Limit reads to small diagnostic files.
            file_path = cgroup_dir / filename  # Resolve the cgroup diagnostic file path.
            if not file_path.is_file():  # Skip files absent from this cgroup version.
                continue  # Move to the next diagnostic file.
            try:  # Read one small cgroup diagnostic file.
                cgroup_values[f"{cgroup_dir}:{filename}"] = file_path.read_text(encoding="utf-8", errors="replace").strip()  # Store exact cgroup file content.
            except Exception as exc:  # Preserve other readable cgroup facts if one file fails.
                cgroup_values[f"{cgroup_dir}:{filename}:error"] = str(exc)  # Store per-file read failure text.
    if cgroup_values:  # Include cgroup data only when at least one fact is available.
        diagnostics["cgroup"] = cgroup_values  # Store visible cgroup counters and events.
    return diagnostics  # Return available diagnostics without inferring a root cause.


def build_stacking_failure_notification(category: str, exception: Optional[BaseException], context: Optional[dict] = None) -> str:  # Build one contextual Telegram failure report
    """
    Build one contextual stacking failure notification.

    :param category: Failure category owned by the reporting layer.
    :param exception: Original exception object when available.
    :param context: Optional failure metadata gathered by the reporter.
    :return: Human-readable Telegram message body.
    """

    context = context or {}  # Normalize missing context to an empty mapping.
    failure = context.get("failure") or {}  # Read worker failure metadata when available.
    task = context.get("task") or {}  # Read task metadata when available.
    process_payload = context.get("process_payload") or {}  # Read scheduler payload metadata when available.
    status_snapshot = context.get("status_snapshot")  # Read coordinator status when available.
    exception_type = failure.get("exception_type") or (type(exception).__name__ if exception is not None else None)  # Resolve most specific exception class.
    exception_message = failure.get("error") or (str(exception) if exception is not None else None)  # Resolve most specific failure text.
    exitcode = failure.get("exitcode")  # Read child exit code when available.
    signal_name = failure.get("signal_name") or describe_process_exit_signal(exitcode)  # Resolve POSIX signal name for negative exits.
    traceback_text = failure.get("traceback") or context.get("traceback")  # Read serialized traceback supplied by worker or reporter.
    if traceback_text is None and exception is not None:  # Format traceback only when the object carries one.
        traceback_text = "".join(traceback.format_exception(type(exception), exception, exception.__traceback__))  # Preserve original traceback text.
    feature_set_name = context.get("feature_set") or failure.get("feature_set") or task.get("feature_set")  # Resolve feature-set identity from richest source.
    classifier_name = context.get("classifier") or failure.get("classifier") or task.get("classifier_name")  # Resolve classifier identity when available.
    hyperparameter_mode = context.get("hyperparameter_mode") or failure.get("hyperparameter_mode") or ("Optimized Hyperparameters" if task.get("hyperparameters_enabled") else ("Default Hyperparameters" if "hyperparameters_enabled" in task else None))  # Resolve HP mode without inventing absent task metadata.
    run_index = context.get("run_index") or failure.get("run_index") or task.get("experiment_run") or get_current_experiment_run(process_payload.get("config")) if (context.get("run_index") or failure.get("run_index") or task.get("experiment_run") or process_payload.get("config")) else None  # Resolve run index from explicit context or config.
    global_id = context.get("global_id") or failure.get("global_id") or task.get("global_id")  # Resolve global combination identity.
    local_id = context.get("local_id") or failure.get("local_id") or task.get("feature_local_position")  # Resolve local combination identity.
    local_total = task.get("feature_local_total")  # Resolve local denominator when available.
    dataset_value = context.get("dataset_path") or context.get("dataset") or process_payload.get("file") or process_payload.get("cache_ref_file")  # Resolve dataset identity from payload or caller.
    execution_mode = context.get("execution_mode") or process_payload.get("execution_mode") or (process_payload.get("config") or {}).get("execution", {}).get("execution_mode")  # Resolve execution mode from payload or config.
    resource_diagnostics = context.get("resource_diagnostics")  # Read failure-time resource facts when supplied by the coordinator.
    oom_restart = context.get("oom_restart") or {}  # Read OOM restart decision metadata when supplied by the coordinator.
    lines = ["[STACKING FAILURE]", f"Failure category: {category}"]  # Start report using existing plain Telegram text style.
    combination_detail_lines = format_failure_combination_details(task)  # Format complete failing-combination metadata when available.
    lines.extend(combination_detail_lines)  # Add complete failing-combination metadata when available.
    fallback_combination_fields = [] if combination_detail_lines else [("Feature set", feature_set_name), ("Classifier", classifier_name), ("Hyperparameter mode", hyperparameter_mode), ("Run index", run_index), ("Global combination ID", global_id), ("Local combination ID", f"{local_id}/{local_total}" if local_id is not None and local_total is not None else local_id)]  # Use legacy partial fields only when no task exists.
    oom_restart_fields = [("Confirmed OOM", oom_restart.get("confirmed_oom")), ("Generated exact skip rule", oom_restart.get("generated_skip_rule")), ("Automatic restart enabled", oom_restart.get("auto_restart_enabled")), ("Restart scheduled", oom_restart.get("restart_scheduled")), ("Restart reason", oom_restart.get("restart_reason")), ("Previous skip-rule count", oom_restart.get("previous_skip_count")), ("Updated skip-rule count", oom_restart.get("updated_skip_count")), ("Command source", oom_restart.get("command_source")), ("Restart attempt", oom_restart.get("restart_attempt"))] if isinstance(oom_restart, dict) else []  # Collect restart fields without exposing shell commands.
    optional_fields = [("Exception class", exception_type), ("Exception message", exception_message), ("Child exit code", exitcode), ("Signal", signal_name), ("Child PID", failure.get("pid") or failure.get("child_pid") or context.get("child_pid")), *fallback_combination_fields, *oom_restart_fields, ("Dataset", dataset_value), ("Execution mode", execution_mode), ("Coordinator status", status_snapshot.get("global") if isinstance(status_snapshot, dict) else None), ("Per-feature status", status_snapshot.get("features") if isinstance(status_snapshot, dict) else None), ("Resource diagnostics", resource_diagnostics), ("Transport exception", context.get("transport_exception"))]  # Collect factual fields only.
    lines.extend(f"{name}: {value}" for name, value in optional_fields if value is not None)  # Add only metadata actually available.
    lines.append(f"Host: {platform.node() or 'unknown'}")  # Add current host identity.
    lines.append(f"Operating system: {platform.platform()}")  # Add current operating-system identity.
    lines.append(f"Timestamp: {datetime.datetime.now().isoformat(timespec='seconds')}")  # Add local wall-clock failure timestamp.
    if traceback_text:  # Include traceback when available.
        lines.extend(["Traceback:", str(traceback_text)])  # Preserve traceback body after structured metadata.
    return "\n".join(lines)  # Return a single Telegram body.


def build_failure_combination_details(task: Optional[dict]) -> dict:  # Build full failing-combination details from authoritative task metadata.
    """
    Build full failing-combination details from authoritative task metadata.

    :param task: Authoritative feature-process task descriptor.
    :return: Human-readable combination detail mapping.
    """

    if not isinstance(task, dict):  # Reject absent task metadata.
        return {}  # Return no combination details.
    augmentation_ratio = normalize_plan_augmentation_ratio(task.get("augmentation_ratio"))  # Normalize ratio exactly like skip-combination rules.
    return {"Feature set": task.get("feature_set"), "Classifier": task.get("classifier_name"), "Hyperparameter mode": "Optimized Hyperparameters" if task.get("hyperparameters_enabled") else "Default Hyperparameters", "Data augmentation": "Off" if augmentation_ratio == 0 else "On", "Data augmentation ratio": augmentation_ratio, "Run index": task.get("experiment_run"), "Global combination ID": f"{task.get('global_id')}/{task.get('canonical_total') or task.get('total_combinations')}" if task.get("global_id") is not None else None, "Local combination ID": f"{task.get('feature_local_position')}/{task.get('feature_local_total')}" if task.get("feature_local_position") is not None and task.get("feature_local_total") is not None else task.get("feature_local_position")}  # Return complete display fields.


def format_failure_combination_details(task: Optional[dict]) -> List[str]:  # Format full failing-combination details.
    """
    Format full failing-combination details.

    :param task: Authoritative feature-process task descriptor.
    :return: Detail lines for logs and Telegram.
    """

    details = build_failure_combination_details(task)  # Build normalized detail mapping.
    return [f"{name}: {value}" for name, value in details.items() if value is not None]  # Return populated lines only.


def canonicalize_skip_rule_text(rule_text: str) -> str:  # Canonicalize one skip rule through the existing parser.
    """
    Canonicalize one skip rule through the existing parser.

    :param rule_text: Raw skip rule text.
    :return: Canonical skip rule text.
    """

    alias_lookup = build_alias_lookup(SKIP_RULE_FEATURE_ALIASES, SKIP_RULE_CLASSIFIER_ALIASES, SKIP_RULE_HYPERPARAMETER_ALIASES)  # Build parser aliases from runtime registries.
    return compile_skip_combination_rules([rule_text], "OOM restart", alias_lookup)[0].canonical  # Return parser canonical form.


def schedule_oom_restart_if_needed(failure: dict, task: Optional[dict], process_payload: dict, failure_context: dict) -> dict:  # Schedule one exact OOM restart when safe.
    """
    Schedule one exact OOM restart when safe.

    :param failure: Worker failure metadata.
    :param task: Authoritative failed task metadata.
    :param process_payload: Persistent worker coordinator payload.
    :param failure_context: Failure context sent to Telegram.
    :return: OOM restart decision metadata.
    """

    global OOM_RESTART_SCHEDULED  # Enforce one restart per coordinator.
    config = process_payload.get("config", {}) if isinstance(process_payload, dict) else {}  # Read runtime config from coordinator payload.
    enabled = bool(config.get("stacking", {}).get("auto_restart_on_oom", True)) if isinstance(config, dict) else True  # Resolve config toggle.
    decision = {"confirmed_oom": "No", "generated_skip_rule": "unavailable", "auto_restart_enabled": "Yes" if enabled else "No", "restart_scheduled": "No", "restart_reason": "not evaluated", "previous_skip_count": len(tuple(config.get("stacking", {}).get("compiled_skip_combinations", ()))) if isinstance(config, dict) else 0, "updated_skip_count": None, "command_source": "unavailable", "restart_attempt": "unavailable"}  # Start complete decision payload.
    exitcode = failure.get("exitcode")  # Read exact process exit code.
    signal_name = failure.get("signal_name")  # Read resolved signal name.
    if not enabled:  # Respect disabled auto-restart setting.
        decision["restart_reason"] = "automatic OOM restart disabled"  # Store no-restart reason.
    elif OOM_RESTART_SCHEDULED:  # Prevent duplicate scheduling from repeated failure paths.
        decision["restart_reason"] = "restart already scheduled by this coordinator"  # Store no-restart reason.
    elif failure.get("intentional_shutdown"):  # Reject worker exits caused by intentional coordinator shutdown.
        decision["restart_reason"] = "worker shutdown was intentional"  # Store no-restart reason.
    elif not (exitcode == -9 or signal_name == "SIGKILL"):  # Require conclusive kill signal before OOM evidence.
        decision["restart_reason"] = "worker exit was not SIGKILL"  # Store no-restart reason.
    else:  # Continue only for killed persistent worker.
        oom_delta = oom_kill_delta(process_payload.get("oom_kill_baseline"))  # Compare fresh cgroup OOM counters against baseline.
        decision["confirmed_oom"] = "Yes" if oom_delta.get("confirmed") else "No"  # Record OOM confirmation.
        decision["oom_delta"] = oom_delta  # Preserve counter evidence for local logs.
        if not oom_delta.get("confirmed"):  # Reject stale or absent OOM evidence.
            decision["restart_reason"] = "no fresh cgroup oom_kill delta"  # Store no-restart reason.
        else:  # Continue only after fresh OOM evidence.
            rule_result = build_exact_oom_skip_rule(task, SKIP_RULE_FEATURE_ALIASES, SKIP_RULE_CLASSIFIER_ALIASES, SKIP_RULE_HYPERPARAMETER_ALIASES)  # Build exact four-dimensional skip rule.
            if not rule_result.get("ok"):  # Abort when required fields are missing.
                decision["restart_reason"] = f"missing required rule field(s): {', '.join(rule_result.get('missing', []))}"  # Store missing metadata reason.
            else:  # Continue with exact generated rule.
                generated_rule = str(rule_result["rule"])  # Read exact generated rule.
                generated_canonical = canonicalize_skip_rule_text(generated_rule)  # Canonicalize generated rule through existing parser.
                decision["generated_skip_rule"] = generated_rule  # Store exact generated rule.
                existing_rules = tuple(config.get("stacking", {}).get("compiled_skip_combinations", ())) if isinstance(config, dict) else ()  # Read effective compiled rules.
                existing_canonical = {rule.canonical for rule in existing_rules}  # Build canonical duplicate set.
                command_result = process_payload.get("launch_command") if isinstance(process_payload.get("launch_command"), dict) else {"ok": False, "reason": "launch command not captured"}  # Read pre-worker command recovery.
                decision["command_source"] = command_result.get("source")  # Store command source.
                if not command_result.get("ok"):  # Abort when no exact command is available.
                    decision["restart_reason"] = command_result.get("reason") or "launch command unavailable"  # Store command failure reason.
                else:  # Transform recovered command.
                    transform = transform_command_with_skip_rule(str(command_result["command"]), generated_rule, list(config.get("stacking", {}).get("skip_combinations", [])) if isinstance(config, dict) else [], generated_canonical, existing_canonical, canonicalize_skip_rule_text)  # Append exact rule while preserving existing rules.
                    decision["previous_skip_count"] = transform.get("previous_skip_count")  # Store previous count.
                    decision["updated_skip_count"] = transform.get("updated_skip_count")  # Store updated count.
                    decision["only_skip_args_changed"] = transform.get("only_skip_args_changed")  # Store transformation proof.
                    if not transform.get("ok"):  # Abort unsafe or duplicate transformation.
                        decision["restart_reason"] = transform.get("reason")  # Store transform reason.
                    else:  # Schedule detached restart.
                        repository_root = str(Path(__file__).resolve().parent)  # Resolve repository root from this script.
                        attempt = int(os.environ.get(AUTO_RESTART_ATTEMPT_ENV, "0") or "0") + 1  # Increment restart attempt count.
                        print(f"[OOM RESTART COMMAND ORIGINAL] {command_result['command']}")  # Log original exact command locally once.
                        print(f"[OOM RESTART COMMAND UPDATED] {transform['updated_command']}")  # Log transformed exact command locally once.
                        scheduled = schedule_detached_restart(str(transform["updated_command"]), repository_root, attempt)  # Launch detached waiter.
                        OOM_RESTART_SCHEDULED = True  # Prevent duplicate scheduling by this coordinator.
                        decision["restart_scheduled"] = "Yes"  # Report successful scheduling.
                        decision["restart_reason"] = "scheduled"  # Store successful reason.
                        decision["restart_attempt"] = scheduled.get("attempt")  # Store attempt number.
                        decision["launcher_pid"] = scheduled.get("pid")  # Store detached launcher PID.
    decision["updated_skip_count"] = decision["updated_skip_count"] if decision["updated_skip_count"] is not None else decision["previous_skip_count"]  # Fill updated count for no-restart paths.
    failure_context["oom_restart"] = decision  # Attach decision to Telegram failure context.
    log_labels = {"confirmed_oom": "Confirmed OOM", "generated_skip_rule": "Generated exact skip rule", "auto_restart_enabled": "Automatic restart enabled", "restart_scheduled": "Restart scheduled", "restart_reason": "Restart reason", "previous_skip_count": "Previous skip-rule count", "updated_skip_count": "Updated skip-rule count", "command_source": "Command source", "restart_attempt": "Restart attempt"}  # Preserve user-facing restart field names.
    for label, display_name in log_labels.items():  # Emit required local restart fields.
        print(f"[OOM RESTART] {display_name}: {decision.get(label)}")  # Log one restart decision field.
    return decision  # Return decision metadata.


def report_stacking_execution_failure(category: str, exception: Optional[BaseException] = None, context: Optional[dict] = None) -> bool:  # Send one deduplicated stacking failure notification
    """
    Report one unexpected stacking execution failure through Telegram.

    :param category: Failure category owned by the reporting layer.
    :param exception: Original exception object when available.
    :param context: Optional failure metadata gathered by the reporter.
    :return: True when this process attempted Telegram delivery for this failure.
    """

    if isinstance(exception, SystemExit) and getattr(exception, "code", None) in (None, 0):  # Skip successful CLI exits such as --help.
        return False  # Preserve expected SystemExit success flow.
    context = context or {}  # Normalize absent context.
    existing_identity = getattr(exception, "stacking_failure_telegram_identity", None) if exception is not None else None  # Reuse identity attached during an earlier re-raise.
    raw_identity = repr((category, type(exception).__name__ if exception is not None else None, str(exception) if exception is not None else None, context.get("failure"), context.get("global_id"), context.get("feature_set"), context.get("classifier"), context.get("child_pid")))  # Build stable factual failure identity.
    failure_identity = existing_identity or hashlib.sha256(raw_identity.encode("utf-8", errors="replace")).hexdigest()  # Hash bulky context into compact de-duplication identity.
    if failure_identity in STACKING_FAILURE_TELEGRAM_IDENTITIES:  # Suppress the same exception bubbling through outer layers.
        return False  # Report no new delivery attempt.
    STACKING_FAILURE_TELEGRAM_IDENTITIES.add(failure_identity)  # Reserve identity before external Telegram I/O.
    if exception is not None:  # Persist identity on the exception object for re-raise layers in this process.
        try:  # Some BaseException instances may reject attribute assignment.
            setattr(exception, "stacking_failure_telegram_identity", failure_identity)  # Mark this exact exception as already reported.
        except Exception:  # Preserve failure propagation when attribute assignment is unavailable.
            pass  # Continue with process-local set de-duplication.
    try:  # Isolate Telegram transport from the original stacking failure.
        send_telegram_message(TELEGRAM_BOT, build_stacking_failure_notification(category, exception, context))  # Reuse the existing Telegram delivery path.
    except Exception as telegram_error:  # Preserve the original error when patched or alternate senders raise.
        print(f"{BackgroundColors.YELLOW}Telegram failure notification failed: {telegram_error}{Style.RESET_ALL}")  # Log Telegram transport failure without replacing the primary error.
    return True  # Report that this failure consumed its local delivery attempt.


def build_feature_process_training_start_message(task: dict, dynamic_total: int, eta_label: str, resource_snapshot: Optional[dict] = None) -> str:  # Build one classifier training-start Telegram message.
    """
    Build one persistent-process classifier training-start Telegram message.

    :param task: Authoritative feature-process task descriptor.
    :param dynamic_total: Actual evaluation-plan length.
    :param eta_label: Factual initial ETA label.
    :param resource_snapshot: Already-collected resource snapshot.
    :return: Human-readable Telegram message body.
    """

    combination_header = build_telegram_combination_header(task["feature_set"], task["classifier_name"], task["augmentation_ratio"], task["hyperparameters_enabled"], include_model=False, experiment_run=task["experiment_run"])  # Build configuration identity without trailing classifier.
    local_position = task.get("feature_local_position")  # Read feature-local plan position when present.
    local_total = task.get("feature_local_total")  # Read feature-local plan total when present.
    local_label = f"{local_position}/{local_total}" if local_position is not None and local_total is not None else "unavailable"  # Format local position without inventing missing data.
    previous_duration_label = str(task.get("previous_run_duration_label", "unavailable") or "unavailable")  # Read resolved historical duration label.
    eta_pending_label = str(task.get("eta_pending_run_experiments_label", "unavailable") or "unavailable")  # Read pending-run historical duration label.
    resource_suffix = f"{format_active_workers_suffix(task.get('active_workers'), task.get('runnable_workers'))}{format_training_resource_suffix(resource_snapshot, allow_worker_cpu=False)}"  # Format start-time worker and resource suffix.
    return f"[TRAINING START] Started {task['classifier_name']} classifier training | {combination_header} | Local combination: {local_label} | Global combination: {int(task['global_id'])}/{int(dynamic_total)} | Initial ETA: {eta_label} | Previous Run Duration: {previous_duration_label} | ETA Pending Run Experiments: {eta_pending_label}{resource_suffix}"  # Return compact start notification.


def build_feature_process_training_eta_message(task: dict, dynamic_total: int, eta_label: str, resource_snapshot: Optional[dict] = None) -> str:  # Build one classifier training-ETA Telegram message
    """
    Build one persistent-process classifier training-ETA Telegram message.

    :param task: Authoritative feature-process task descriptor.
    :param dynamic_total: Actual evaluation-plan length.
    :param eta_label: Factual ETA label from the training progress reporter.
    :param resource_snapshot: Already-collected resource snapshot.
    :return: Human-readable Telegram message body.
    """

    combination_prefix = format_training_combination_prefix(task.get("feature_local_position"), task.get("feature_local_total"))  # Reuse the feature-local combination prefix shown in detached training logs.
    combination_header = build_telegram_combination_header(task["feature_set"], task["classifier_name"], task["augmentation_ratio"], task["hyperparameters_enabled"], include_model=False, experiment_run=task["experiment_run"])  # Build configuration identity without trailing classifier.
    local_position = task.get("feature_local_position")  # Read feature-local plan position when present.
    local_total = task.get("feature_local_total")  # Read feature-local plan total when present.
    local_label = f"{local_position}/{local_total}" if local_position is not None and local_total is not None else "unavailable"  # Format local position without inventing missing data.
    previous_duration_label = str(task.get("previous_run_duration_label", "unavailable") or "unavailable")  # Read resolved historical duration label.
    eta_pending_label = str(task.get("eta_pending_run_experiments_label", "unavailable") or "unavailable")  # Read pending-run historical duration label.
    resource_suffix = f"{format_active_workers_suffix(task.get('active_workers'), task.get('runnable_workers'))}{format_training_resource_suffix(resource_snapshot, allow_worker_cpu=True)}{str(task.get('estimated_finish_time') or '')}"  # Format active worker, ETA resource suffix, and finish timestamp from already-collected data.
    return f"{combination_prefix} [TRAINING ETA] {task['classifier_name']} training ETA is now available | {combination_header} | Local combination: {local_label} | Global combination: {int(task['global_id'])}/{int(dynamic_total)} | ETA: {eta_label} | Previous Run Duration: {previous_duration_label} | ETA Pending Run Experiments: {eta_pending_label}{resource_suffix}" if combination_prefix else f"[TRAINING ETA] {task['classifier_name']} training ETA is now available | {combination_header} | Local combination: {local_label} | Global combination: {int(task['global_id'])}/{int(dynamic_total)} | ETA: {eta_label} | Previous Run Duration: {previous_duration_label} | ETA Pending Run Experiments: {eta_pending_label}{resource_suffix}"  # Return compact ETA notification.


def send_feature_process_training_start_notification(status: dict, tasks_by_global_id: dict, dynamic_total: int, notified_training_start_global_ids: set, training_start_unavailable_global_ids: set, notification_acknowledgements: dict) -> bool:  # Send one coordinator-owned classifier training-start notification
    """
    Send one coordinator-owned classifier training-start notification.

    :param status: Worker lifecycle event from the multiprocessing queue.
    :param tasks_by_global_id: Authoritative evaluation-plan task mapping.
    :param dynamic_total: Actual evaluation-plan length.
    :param notified_training_start_global_ids: Coordinator-owned training-start identity set.
    :param training_start_unavailable_global_ids: Coordinator-owned identities whose start ETA was unavailable.
    :param notification_acknowledgements: Per-feature shared acknowledgement values.
    :return: True when a training-start event was handled.
    """

    feature_set_name = status.get("feature_set")  # Resolve reporting feature worker identity.
    global_id = status.get("global_id")  # Resolve original global task identity.
    acknowledgement = notification_acknowledgements.get(feature_set_name)  # Resolve this feature worker's shared acknowledgement.
    try:  # Guarantee worker release even when Telegram transport is unavailable.
        task = tasks_by_global_id.get(global_id)  # Resolve event through authoritative dynamic plan.
        if task is None or task.get("feature_set") != feature_set_name:  # Reject unknown or cross-feature start events.
            return True  # Treat malformed start event as handled for deterministic worker release.
        if global_id in notified_training_start_global_ids:  # Suppress duplicate start events inside one coordinator.
            return True  # Avoid a second start delivery attempt for one combination.
        notified_training_start_global_ids.add(global_id)  # Reserve the sole start delivery attempt before external I/O.
        eta_label = str(status.get("initial_eta") or "unavailable")  # Use only worker-supplied factual ETA text.
        if eta_label == "unavailable":  # Record that this attempt needs one later factual ETA update.
            training_start_unavailable_global_ids.add(global_id)  # Track only combinations whose start notification lacked ETA.
        message_task = {**task, "active_workers": status.get("active_workers"), "runnable_workers": status.get("runnable_workers")}  # Add live worker count without mutating the plan.
        resource_snapshot = status.get("worker_resource_snapshot") or {}  # Read latest already-collected resource snapshot.
        telegram_msg = build_feature_process_training_start_message(message_task, dynamic_total, eta_label, resource_snapshot)  # Build message from authoritative task fields.
        try:  # Isolate Telegram transport from scientific training.
            send_telegram_message(TELEGRAM_BOT, telegram_msg)  # Send through the established coordinator-owned Telegram path.
        except Exception:  # Preserve existing Telegram failure isolation under patched senders.
            pass  # Keep training flow valid when notification delivery fails.
        return True  # Report handled start event.
    finally:  # Release exact feature worker after its start notification event is handled.
        if acknowledgement is not None and global_id is not None:  # Update only a production worker acknowledgement.
            with acknowledgement.get_lock():  # Serialize shared integer update across coordinator and child.
                acknowledgement.value = max(int(acknowledgement.value), int(global_id))  # Advance monotonically so stale events cannot block this task.


def send_feature_process_training_eta_notification(status: dict, tasks_by_global_id: dict, dynamic_total: int, notified_training_eta_global_ids: set, training_start_unavailable_global_ids: set) -> bool:  # Send one coordinator-owned classifier training-ETA notification
    """
    Send one coordinator-owned classifier training-ETA notification.

    :param status: Worker lifecycle event from the multiprocessing queue.
    :param tasks_by_global_id: Authoritative evaluation-plan task mapping.
    :param dynamic_total: Actual evaluation-plan length.
    :param notified_training_eta_global_ids: Coordinator-owned training-ETA identity set.
    :param training_start_unavailable_global_ids: Coordinator-owned identities whose start ETA was unavailable.
    :return: True when a training-ETA event was handled.
    """

    feature_set_name = status.get("feature_set")  # Resolve reporting feature worker identity.
    global_id = status.get("global_id")  # Resolve original global task identity.
    eta_label = str(status.get("eta") or "")  # Read the worker-supplied formatted ETA label.
    task = tasks_by_global_id.get(global_id)  # Resolve event through authoritative dynamic plan.
    if task is None or task.get("feature_set") != feature_set_name:  # Reject unknown or cross-feature ETA events.
        return True  # Treat malformed ETA event as handled without external notification.
    if global_id not in training_start_unavailable_global_ids:  # Send ETA only after a start notification reported unavailable.
        return True  # Suppress ETA when start already had factual ETA or no start was sent.
    if global_id in notified_training_eta_global_ids:  # Suppress duplicate ETA events inside one coordinator.
        return True  # Avoid a second ETA delivery attempt for one training attempt.
    if not eta_label or eta_label == "unavailable" or eta_label == "0s":  # Reject unavailable or completion-only ETA labels.
        return True  # Preserve one meaningful follow-up ETA only.
    notified_training_eta_global_ids.add(global_id)  # Reserve the sole ETA delivery attempt before external I/O.
    message_task = {**task, "active_workers": status.get("active_workers"), "runnable_workers": status.get("runnable_workers"), "estimated_finish_time": status.get("estimated_finish_time")}  # Add live worker count and ETA finish time without mutating the plan.
    resource_snapshot = status.get("worker_resource_snapshot") or {}  # Read latest already-collected resource snapshot.
    telegram_msg = build_feature_process_training_eta_message(message_task, dynamic_total, eta_label, resource_snapshot)  # Build message from authoritative task fields and factual ETA.
    try:  # Isolate Telegram transport from scientific training.
        send_telegram_message(TELEGRAM_BOT, telegram_msg)  # Send through the established coordinator-owned Telegram path.
    except Exception:  # Preserve existing Telegram failure isolation under patched senders.
        pass  # Keep training flow valid when notification delivery fails.
    return True  # Report handled ETA event.


def send_feature_process_result_notification(task: dict, result_entry: dict, event: str, dynamic_total: int, notified_global_ids: set, new_best_decision: Any = None) -> bool:  # Send one coordinator-owned result notification and publish its best-result decision.
    """
    Send one computed or cached persistent-process result notification.

    :param task: Authoritative evaluation-plan task descriptor.
    :param result_entry: Small fields copied from the persisted result row.
    :param event: Computed or cached terminal event.
    :param dynamic_total: Actual evaluation-plan length.
    :param notified_global_ids: Coordinator-owned notification identity set.
    :param new_best_decision: Optional shared signed global ID receiving the new-best decision.
    :return: True when this result consumed its sole notification attempt.
    """

    global_id = int(task["global_id"])  # Resolve the original global combination identity
    if event not in {"computed", "cached"}:  # Reject nonterminal notification events
        return False  # Leave unrelated lifecycle events untouched
    if global_id in notified_global_ids:  # Suppress a duplicate queue event in the single coordinator
        return False  # Preserve one application-level delivery attempt per combination
    expected_hyperparameter_mode = "Optimized Hyperparameters" if task["hyperparameters_enabled"] else "Default Hyperparameters"  # Resolve the authoritative plan mode
    expected_augmentation_ratio = resolve_persisted_augmentation_ratio(task["experiment_mode"], task["augmentation_ratio"])  # Resolve the authoritative persisted testing ratio
    actual_augmentation_ratio = resolve_persisted_augmentation_ratio(result_entry.get("experiment_mode"), result_entry.get("augmentation_ratio"))  # Normalize the completed result ratio
    exact_identity_matches = result_entry.get("experiment_run") == task["experiment_run"] and result_entry.get("feature_set") == task["feature_set"] and result_entry.get("model_name") == task["classifier_name"] and result_entry.get("hyperparameter_mode") == expected_hyperparameter_mode and result_entry.get("experiment_mode") == task["experiment_mode"] and actual_augmentation_ratio == expected_augmentation_ratio  # Verify fresh completion metadata against its persisted result
    legacy_cache_identity_matches = event == "cached" and result_entry.get("experiment_run") in {None, task["experiment_run"]} and result_entry.get("feature_set") in {None, task["feature_set"]} and result_entry.get("model_name") in {None, task["classifier_name"]} and result_entry.get("hyperparameter_mode") in {None, expected_hyperparameter_mode} and result_entry.get("experiment_mode") in {None, task["experiment_mode"]} and (result_entry.get("augmentation_ratio") is None or actual_augmentation_ratio == expected_augmentation_ratio)  # Preserve accepted legacy cache notification semantics
    identity_matches = (exact_identity_matches or legacy_cache_identity_matches) and 1 <= global_id <= int(dynamic_total)  # Require one authoritative dynamic plan identity for every notification
    if not identity_matches:  # Isolate malformed notification metadata from scientific completion
        return False  # Avoid sending stale or cross-feature result data
    notified_global_ids.add(global_id)  # Reserve the sole application-level delivery attempt before external I/O
    if event == "computed":  # Restore the historical fresh-completion wording
        combination_header = build_telegram_combination_header(task["feature_set"], task["classifier_name"], task["augmentation_ratio"], task["hyperparameters_enabled"], include_model=False, experiment_run=task["experiment_run"])  # Reuse the established sequential combination formatter without trailing classifier
        telegram_msg = f"Finished combination {global_id}/{int(dynamic_total)}: {task['classifier_name']} - {combination_header} with weighted F1: {resolve_result_metric_float(result_entry, 'weighted_f1_score')} in {calculate_execution_time(0, result_entry.get('elapsed_time_s', 0))}"  # Use authoritative weighted F1 with legacy read fallback.
        telegram_msg += str(result_entry.get("comparison_suffix") or "")  # Add measured comparison only when matching cached baselines exist.
    else:  # Preserve the established sequential cache-recovery semantics
        _, telegram_msg = build_cached_telegram_result_messages(result_entry, task["feature_set"], task["classifier_name"], task["augmentation_ratio"], task["hyperparameters_enabled"], task["execution_mode"])  # Reuse the existing cache message construction
    try:  # Isolate Telegram transport from completed scientific work
        send_telegram_message(TELEGRAM_BOT, telegram_msg)  # Send through the established host, OS, and script-prefixed utility
    except Exception:  # Preserve the utility's existing silent delivery-failure semantics under patched or alternate senders
        pass  # Keep persisted result, status, and future cache recovery valid
    is_new_best = False  # Default cached and noncomputed events to no artifact publication.
    if event == "computed":  # Limit new-best detection to newly completed worker results.
        is_new_best = notify_new_best_result_if_applicable(result_entry)  # Compare and notify from the coordinator after durable persistence.
    if new_best_decision is not None:  # Return authoritative comparison outcome through tiny shared state instead of transporting evaluation vectors.
        with new_best_decision.get_lock():  # Serialize decision publication with worker reads.
            new_best_decision.value = global_id if is_new_best else -global_id  # Encode positive new-best and negative non-best outcomes for this task.
    return True  # Report that this combination consumed its one notification attempt


def handle_feature_process_result_notification(status: dict, tasks_by_global_id: dict, dynamic_total: int, notified_global_ids: set, notification_acknowledgements: dict, new_best_decisions: Optional[dict] = None) -> bool:  # Handle one small worker result event and return authoritative best state.
    """
    Handle one persisted worker result event and release its feature worker.

    :param status: Worker lifecycle event from the multiprocessing queue.
    :param tasks_by_global_id: Authoritative evaluation-plan task mapping.
    :param dynamic_total: Actual evaluation-plan length.
    :param notified_global_ids: Coordinator-owned notification identity set.
    :param notification_acknowledgements: Per-feature shared acknowledgement values.
    :param new_best_decisions: Optional per-feature shared signed best-result decisions.
    :return: True when a notification result event was handled.
    """

    notification_result = status.get("notification_result")  # Read only the small persisted-result fields from the event
    if not isinstance(notification_result, dict):  # Ignore ordinary lifecycle records and focused probe events
        return False  # Leave events without notification data unchanged
    feature_set_name = status.get("feature_set")  # Resolve the reporting feature worker identity
    global_id = status.get("global_id")  # Resolve the original global task identity
    acknowledgement = notification_acknowledgements.get(feature_set_name)  # Resolve only this feature worker's shared acknowledgement
    new_best_decision = (new_best_decisions or {}).get(feature_set_name)  # Resolve this worker's compact best-result response channel.
    try:  # Guarantee worker release even when notification metadata or transport is unavailable
        task = tasks_by_global_id.get(global_id)  # Resolve the event through the authoritative dynamic plan
        if task is None or task.get("feature_set") != feature_set_name:  # Reject unknown or cross-feature result events
            return True  # Mark malformed notification event as deterministically handled
        notification_result["comparison_suffix"] = str(status.get("comparison_suffix") or "")  # Attach ephemeral comparison text for Telegram only.
        send_feature_process_result_notification(task, notification_result, status.get("event"), dynamic_total, notified_global_ids, new_best_decision)  # Send result and publish authoritative comparison outcome.
        return True  # Report completion-event handling regardless of Telegram delivery outcome
    finally:  # Release the exact feature worker after its notification event is handled
        if new_best_decision is not None and global_id is not None:  # Ensure malformed notification data cannot leave worker waiting indefinitely.
            with new_best_decision.get_lock():  # Serialize fallback decision publication with worker reads.
                if abs(int(new_best_decision.value)) != int(global_id):  # Preserve only an outcome already published for this exact task.
                    new_best_decision.value = -int(global_id)  # Release worker with non-best outcome when coordinator could not compare the row.
        if acknowledgement is not None and global_id is not None:  # Update only a production worker acknowledgement
            with acknowledgement.get_lock():  # Serialize the shared integer update across coordinator and child
                acknowledgement.value = max(int(acknowledgement.value), int(global_id))  # Advance monotonically so stale duplicate events cannot release a future task incorrectly


def submit_classifier_evaluations_to_pool(executor, individual_models, current_combination, name, X_train_df, y_train, X_test_df, y_test, file, scaler, subset_feature_names, total_steps, augmentation_ratio=None, hyperparameters_enabled=False):
    """
    Submit each individual classifier to the thread pool executor and return the futures map alongside the updated combination counter.

    :param executor: Active ThreadPoolExecutor instance to submit evaluation tasks to.
    :param individual_models: Dictionary mapping model names to model instances.
    :param current_combination: Current global combination counter before submission begins.
    :param name: Name of the current feature set being evaluated.
    :param X_train_df: Training feature DataFrame with named columns.
    :param y_train: Training target labels.
    :param X_test_df: Test feature DataFrame with named columns.
    :param y_test: Test target labels.
    :param file: Path to the dataset file used for evaluation.
    :param scaler: Fitted scaler for dataset preprocessing.
    :param subset_feature_names: List of feature names for the current subset.
    :param total_steps: Total number of evaluation steps for Telegram progress messages.
    :return: Tuple of (future_to_model, current_combination) where future_to_model maps each submitted future to its (model_name, model_class, combination_index) metadata.
    """

    future_to_model = {}  # Map futures to (model_name, model_class, combination_index)
    for model_name, model in individual_models.items():  # Iterate over each individual model
        artifact_feature_set = f"{name} - {'Optimized Hyperparameters' if hyperparameters_enabled else 'Default Hyperparameters'}"  # Keep exported/resumed model artifacts isolated by HP mode
        future = executor.submit(
            evaluate_individual_classifier,
            model,
            model_name,
            X_train_df.values,
            y_train,
            X_test_df.values,
            y_test,
            file,
            scaler,
            subset_feature_names,
            artifact_feature_set,
        )  # Submit evaluation task to thread pool using numpy arrays
        future_to_model[future] = (model_name, model.__class__.__name__, current_combination)  # Store future with metadata
        current_combination += 1  # Advance the global combination counter
    return future_to_model, current_combination  # Return futures map and updated combination counter


def collect_classifier_results_from_futures(future_to_model, individual_models, name, X_test_subset, X_train_n_cols, file, execution_mode_str, attack_types_combined, data_source_label, experiment_id, experiment_mode, augmentation_ratio, y_train, y_test, hyperparams_map, subset_feature_names, total_steps, progress_bar, config):
    """
    Collect results from completed classifier futures, build standardized result entries, and optionally run explainability for each model.

    :param future_to_model: Dictionary mapping futures to (model_name, model_class, combination_index) metadata.
    :param individual_models: Dictionary mapping model names to model instances, used for explainability retrieval.
    :param name: Name of the current feature set being evaluated.
    :param X_test_subset: Test feature array passed to the explainability pipeline.
    :param X_train_n_cols: Number of training columns used for result entry metadata.
    :param file: Path to the dataset file for result metadata and explainability output.
    :param execution_mode_str: Execution mode string ('separate_files' or 'combined_files').
    :param attack_types_combined: List of attack types for combined files evaluation, or None for separate files evaluation.
    :param data_source_label: Label identifying the data source for result traceability.
    :param experiment_id: Unique experiment identifier for traceability.
    :param experiment_mode: Experiment mode string ('original_only' or 'original_training_augmented_testing').
    :param augmentation_ratio: Augmentation ratio float, or None for original-only experiments.
    :param y_train: Training target labels used to compute training set size.
    :param y_test: Test target labels used for evaluation and size metadata.
    :param hyperparams_map: Dictionary mapping model names to their hyperparameter dictionaries.
    :param subset_feature_names: List of feature names for the current subset.
    :param total_steps: Total number of evaluation steps for Telegram progress messages.
    :param progress_bar: tqdm progress bar advanced after each completed future.
    :param config: Configuration dictionary used for explainability settings and verbose output.
    :return: Dictionary mapping (feature_set_name, model_name) tuples to standardized result entry dicts.
    """

    results_dict = {}  # Accumulate result entries for this feature set
    for future in concurrent.futures.as_completed(future_to_model):  # Process results as futures complete
        model_name, model_class, comb_idx = future_to_model[future]  # Retrieve model metadata for this future
        metrics = future.result()  # Collect metrics tuple from completed evaluation
        result_entry = build_classifier_result_entry(
            model_class, file, execution_mode_str, attack_types_combined, name, "Individual",
            model_name, data_source_label, experiment_id, experiment_mode, augmentation_ratio,
            X_train_n_cols, len(y_train), len(y_test), metrics, subset_feature_names,
            hyperparams_map=hyperparams_map, hyperparameters_enabled=bool(hyperparams_map),
            effective_hyperparameters=serialize_effective_estimator_parameters(individual_models[model_name]),
            experiment_run=get_current_experiment_run(config),  # Persist the active run on individual result rows.
        )  # Build standardized result entry for this individual classifier
        results_dict[(name, model_name)] = result_entry  # Store result keyed by (feature_set, model_name)
        progress_bar.update(1)  # Advance progress bar by one step

        if config.get("explainability", {}).get("enabled", False) and experiment_mode == "original_only":  # Only queue explainability on original data
            try:  # Attempt to dispatch explainability for this model.
                trained_model = individual_models[model_name]  # Retrieve trained model object for snapshotting
                schedule_explainability_job(trained_model, model_name, X_test_subset, y_test, subset_feature_names, file, name, execution_mode_str, config, experiment_mode, bool(hyperparams_map), training_ram_stats=None)  # Dispatch synchronous explainability when legacy future path lacks RAM statistics.
            except Exception as e:  # If explainability queueing fails
                verbose_output(
                    f"{BackgroundColors.YELLOW}Explainability failed for {model_name}: {e}{Style.RESET_ALL}",
                    config=config
                )  # Log explainability failure before propagation.
                raise  # Preserve explainability failure propagation.
    return results_dict  # Return accumulated result entries


def recover_cached_individual_classifier_result(cache_dict, execution_mode_str, data_source_label, experiment_mode, augmentation_ratio, attack_types_combined, feature_set_name, model_name, results_dict, current_combination, total_steps, progress_bar, hyperparameters_enabled=False, expected_n_features=None, expected_feature_names=None, expected_n_samples_train=None, expected_n_samples_test=None):  # Recover a cached classifier result only when its evaluated data shape matches.
    """Delegate to :func:`classifier_execution.recover_cached_individual_classifier_result` with the active runtime."""
    return classifier_execution.recover_cached_individual_classifier_result(
        cache_dict, execution_mode_str, data_source_label, experiment_mode, augmentation_ratio,
        attack_types_combined, feature_set_name, model_name, results_dict, current_combination, total_steps,
        progress_bar, hyperparameters_enabled, expected_n_features, expected_feature_names,
        expected_n_samples_train, expected_n_samples_test, _runtime=sys.modules[__name__],
    )


def schedule_cached_classifier_explainability(model_prototype, model_name, X_test, y_test, subset_feature_names, file, feature_set_name, execution_mode_str, attack_types_combined, experiment_mode, hyperparameters_enabled, config, source_files, target_column, input_feature_names, label_encoder, transformer):
    """Delegate to :func:`classifier_execution.schedule_cached_classifier_explainability` with the active runtime."""
    return classifier_execution.schedule_cached_classifier_explainability(
        model_prototype, model_name, X_test, y_test, subset_feature_names, file, feature_set_name,
        execution_mode_str, attack_types_combined, experiment_mode, hyperparameters_enabled, config,
        source_files, target_column, input_feature_names, label_encoder, transformer,
        _runtime=sys.modules[__name__],
    )


def run_individual_classifiers_for_feature_set(name, individual_models, X_train_df, y_train, X_test_df, y_test, X_test_subset, X_train_n_cols, file, execution_mode_str, attack_types_combined, data_source_label, experiment_id, experiment_mode, augmentation_ratio, hyperparams_map, scaler, label_encoder, transformer, input_feature_names, target_column, source_files, subset_feature_names, total_steps, current_combination, progress_bar, config=None, cache_dict=None, cache_ref_file=None, hyperparameters_enabled=False, train_row_metadata: Optional[pd.DataFrame] = None, test_row_metadata: Optional[pd.DataFrame] = None, preprocessing_time_s: Optional[float] = None, pending_run_duration_tasks: Optional[List[dict]] = None):
    """Delegate to :func:`classifier_execution.run_individual_classifiers_for_feature_set` with the active runtime."""
    return classifier_execution.run_individual_classifiers_for_feature_set(
        name, individual_models, X_train_df, y_train, X_test_df, y_test, X_test_subset, X_train_n_cols, file,
        execution_mode_str, attack_types_combined, data_source_label, experiment_id, experiment_mode,
        augmentation_ratio, hyperparams_map, scaler, label_encoder, transformer, input_feature_names,
        target_column, source_files, subset_feature_names, total_steps, current_combination, progress_bar,
        config, cache_dict, cache_ref_file, hyperparameters_enabled, train_row_metadata, test_row_metadata,
        preprocessing_time_s, pending_run_duration_tasks, _runtime=sys.modules[__name__],
    )


def run_stacking_evaluation_for_feature_set(name, stacking_model, X_train_df, y_train, X_test_df, y_test, X_test_subset, X_train_n_cols, file, execution_mode_str, attack_types_combined, data_source_label, experiment_id, experiment_mode, augmentation_ratio, scaler, label_encoder, transformer, input_feature_names, target_column, source_files, subset_feature_names, total_steps, current_combination, progress_bar, config=None, cache_dict=None, cache_ref_file=None, hyperparameters_enabled=False, preprocessing_time_s: Optional[float] = None, pending_run_duration_tasks: Optional[List[dict]] = None):
    """Delegate to :func:`classifier_execution.run_stacking_evaluation_for_feature_set` with the active runtime."""
    return classifier_execution.run_stacking_evaluation_for_feature_set(
        name, stacking_model, X_train_df, y_train, X_test_df, y_test, X_test_subset, X_train_n_cols, file,
        execution_mode_str, attack_types_combined, data_source_label, experiment_id, experiment_mode,
        augmentation_ratio, scaler, label_encoder, transformer, input_feature_names, target_column,
        source_files, subset_feature_names, total_steps, current_combination, progress_bar, config,
        cache_dict, cache_ref_file, hyperparameters_enabled, preprocessing_time_s,
        pending_run_duration_tasks, _runtime=sys.modules[__name__],
    )


def print_dataset_evaluation_header(data_source_label, evaluation_plan, execution_mode_str, attack_types_combined, cached_results=None, pending_by_feature=None, skip_summary=None):  # Print one cache-aware eligible-plan header.
    """Delegate to :func:`reporting_pipeline.print_dataset_evaluation_header` with the active runtime."""
    return reporting_pipeline.print_dataset_evaluation_header(
        data_source_label, evaluation_plan, execution_mode_str, attack_types_combined, cached_results,
        pending_by_feature, skip_summary, _runtime=sys.modules[__name__],
    )


def setup_feature_set_names(name, X_train_subset, subset_feature_names_list):
    """
    Determine the list of feature names for the given feature set, generating PCA names or generic labels when needed.

    :param name: Name of the current feature set.
    :param X_train_subset: Training feature array used to determine the number of features.
    :param subset_feature_names_list: Pre-computed feature names list, or None/empty for generic generation.
    :return: List of feature name strings for the current subset.
    """

    if name == "PCA Components":  # If the feature set is pca components
        return [f"PC{i+1}" for i in range(X_train_subset.shape[1])]  # Generate pca component names
    return (
        subset_feature_names_list if subset_feature_names_list else [f"feature_{i}" for i in range(X_train_subset.shape[1])]
    )  # Use actual feature names or generate generic ones


def align_feature_names_to_array(X_subset, feature_names, label):
    """
    Align a feature name list to match the number of columns in a feature array.

    :param X_subset: Feature array whose column count is the authoritative shape.
    :param feature_names: List of feature names to align against the array shape.
    :param label: Label string used in the warning message to identify which array is being aligned.
    :return: Feature name list whose length exactly matches X_subset.shape[1].
    """

    n_features_array = X_subset.shape[1]  # Get the number of columns in the feature array
    n_features_names = len(feature_names)  # Get the number of provided feature names

    if n_features_array == n_features_names:  # Verify if sizes already match
        return feature_names  # Return unchanged list when sizes are equal

    print(
        f"{BackgroundColors.YELLOW}[WARNING] Feature name/array mismatch in {label}: "
        f"array has {n_features_array} columns, names list has {n_features_names} entries. "
        f"Applying safe alignment.{Style.RESET_ALL}"
    )  # Log the mismatch details and alignment action

    if n_features_names > n_features_array:  # Verify if names list is longer than array columns
        return feature_names[:n_features_array]  # Truncate names list to match array column count

    extra_names = [f"feature_{i}" for i in range(n_features_names, n_features_array)]  # Generate synthetic names for missing indices
    return feature_names + extra_names  # Extend names list with synthetic entries to match array column count


def convert_subset_to_dataframes(X_train_subset, X_test_subset, subset_feature_names):
    """
    Convert training and test feature arrays to DataFrames using the provided feature name list.

    :param X_train_subset: Training feature array to wrap in a DataFrame.
    :param X_test_subset: Test feature array to wrap in a DataFrame.
    :param subset_feature_names: List of column names to assign to both DataFrames.
    :return: Tuple of (X_train_df, X_test_df) DataFrames with named columns.
    """

    train_names = align_feature_names_to_array(X_train_subset, subset_feature_names, "X_train_subset")  # Align feature names to training array shape
    test_names = align_feature_names_to_array(X_test_subset, subset_feature_names, "X_test_subset")  # Align feature names to test array shape

    X_train_df = pd.DataFrame(X_train_subset, columns=train_names, copy=False)  # Wrap training features without requesting an additional copy
    X_test_df = pd.DataFrame(X_test_subset, columns=test_names, copy=False)  # Wrap test features without requesting an additional copy

    return X_train_df, X_test_df  # Return DataFrames with named columns


def initialize_evaluation_run_state(base_models, feature_sets, data_source_label, stacking_enabled=True):
    """
    Build the individual model map, compute total evaluation steps, create the progress bar, and initialize result containers.

    :param base_models: Dictionary of base model name to model instance pairs used for individual evaluation.
    :param feature_sets: Ordered dictionary of feature set name to (X_train_subset, X_test_subset, feature_names) tuples.
    :param data_source_label: String label for the current data source displayed in the progress bar description.
    :return: Tuple of (individual_models, total_steps, progress_bar, all_results, current_combination) ready for the evaluation loop.
    """

    individual_models = {
        k: v for k, v in base_models.items()
    }  # Use the base models (with hyperparameters applied) for individual evaluation

    total_steps = len(feature_sets) * len(individual_models)  # Total steps: individual models only by default
    if stacking_enabled:  # Count one extra step per feature set only when stacking is enabled
        total_steps += len(feature_sets)

    progress_bar = tqdm(total=total_steps, desc=f"{data_source_label} Data", file=sys.stdout, disable=not interactive_terminal_attached(sys.stdout))  # Render evaluation progress interactively only on an attached terminal

    all_results = {}  # Dictionary to store results: (feature_set, model_name) -> result_entry

    current_combination = 1  # Counter for combination index

    return individual_models, total_steps, progress_bar, all_results, current_combination  # Return all initialized evaluation state variables


def evaluate_single_feature_set(
    idx,
    name,
    X_train_subset,
    X_test_subset,
    subset_feature_names_list,
    individual_models,
    stacking_model,
    y_train,
    y_test,
    file,
    execution_mode_str,
    attack_types_combined,
    data_source_label,
    experiment_id,
    experiment_mode,
    augmentation_ratio,
    hyperparams_map,
    scaler,
    label_encoder,
    transformer,
    input_feature_names,
    target_column,
    source_files,
    total_steps,
    current_combination,
    progress_bar,
    stacking_enabled=True,
    config=None,
    cache_dict=None,
    cache_ref_file=None,
    hyperparameters_enabled=False,
    train_row_metadata: Optional[pd.DataFrame] = None,
    test_row_metadata: Optional[pd.DataFrame] = None,
    preprocessing_time_s: Optional[float] = None,
    pending_run_duration_tasks: Optional[List[dict]] = None,
):
    """Delegate to :func:`classifier_execution.evaluate_single_feature_set` with the active runtime."""
    return classifier_execution.evaluate_single_feature_set(
        idx, name, X_train_subset, X_test_subset, subset_feature_names_list, individual_models,
        stacking_model, y_train, y_test, file, execution_mode_str, attack_types_combined, data_source_label,
        experiment_id, experiment_mode, augmentation_ratio, hyperparams_map, scaler, label_encoder,
        transformer, input_feature_names, target_column, source_files, total_steps, current_combination,
        progress_bar, stacking_enabled, config, cache_dict, cache_ref_file, hyperparameters_enabled,
        train_row_metadata, test_row_metadata, preprocessing_time_s, pending_run_duration_tasks,
        _runtime=sys.modules[__name__],
    )


def select_disk_synthetic_training_rows(source, y_train, label_encoder, augmentation_ratio, config):
    """Use the established deterministic class quotas and ordered row selection."""
    candidate_labels = encode_known_synthetic_labels(source.labels, label_encoder.classes_)
    selected_positions = select_synthetic_training_indices(candidate_labels, y_train, augmentation_ratio, config=config, class_labels=label_encoder.classes_)
    y_synthetic = np.asarray(label_encoder.transform(source.labels[selected_positions]), dtype=np.int64)
    return selected_positions, y_synthetic


def evaluate_on_dataset(
    file,
    df,
    feature_names,
    ga_selected_features,
    pca_n_components,
    rfe_selected_features,
    base_models,
    data_source_label="Original",
    hyperparams_map=None,
    experiment_id=None,
    experiment_mode="original_only",
    augmentation_ratio=None,
    execution_mode_str="separate_files",
    attack_types_combined=None,
    df_augmented_for_training=None,
    df_augmented_for_testing=None,  # Preserve legacy callers while migrating their methodology.
    config=None,
    cache_ref_file=None,
    hyperparameters_enabled=None,
    grid_progress=None,
    source_files=None,  # Preserve ordered dataset provenance for PCA cache validation.
    artifact_recovery_target=None,
    feature_mode_name=None,
    extra_trees_selected_features=None,  # Preserve optional Extra Trees feature selection artifact without breaking legacy positional calls.
    planned_classifier_names=None,  # Restrict sequential skip-filtered groups to exact eligible classifiers.
    prepared_original_splits=None,  # Private run-local split owner for normal sequential combined evaluation only.
):
    """Delegate to :func:`dataset_evaluation.evaluate_on_dataset` with the active runtime."""
    _owned_df = [df]
    del df
    _owned_df_augmented_for_testing = [df_augmented_for_testing]
    del df_augmented_for_testing
    _owned_df_augmented_for_training = [df_augmented_for_training]
    del df_augmented_for_training
    return dataset_evaluation.evaluate_on_dataset(
        file, _owned_df, feature_names, ga_selected_features, pca_n_components, rfe_selected_features,
        base_models, data_source_label, hyperparams_map, experiment_id, experiment_mode, augmentation_ratio,
        execution_mode_str, attack_types_combined, _owned_df_augmented_for_training,
        _owned_df_augmented_for_testing, config, cache_ref_file, hyperparameters_enabled, grid_progress,
        source_files, artifact_recovery_target, feature_mode_name, extra_trees_selected_features,
        planned_classifier_names, prepared_original_splits, _runtime=sys.modules[__name__],
    )


def determine_files_to_process(csv_file, input_path, config=None):
    """
    Determines which files to process based on CLI override or directory scan.

    :param csv_file: Optional CSV file path from CLI argument
    :param input_path: Directory path to search for CSV files
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: List of file paths to process
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Determining files to process from path: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        if csv_file:  # If a specific CSV file is provided via CLI
            try:  # Attempt to validate CSV file path
                abs_csv = os.path.abspath(csv_file)  # Get absolute path of CSV file
                abs_input = os.path.abspath(input_path)  # Get absolute path of input directory
                if abs_csv.startswith(abs_input):  # If CSV file belongs to this input path
                    return [csv_file]  # Return list with single CSV file
                else:  # CSV override does not belong to this path
                    return []  # Return empty list to skip this path
            except Exception:  # If validation fails
                return []  # Return empty list on error
        else:  # No CLI override, scan directory for dataset files
            dataset_format = config.get("stacking", {}).get("dataset_file_format", "csv")  # Read configured dataset file format
            dataset_extension = resolve_format_extension(dataset_format)  # Resolve format string to file extension
            return get_files_to_process(input_path, file_extension=dataset_extension, config=config)  # Get list of dataset files to process
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def combine_dataset_if_needed(files_to_process, config=None):
    """
    Combines multiple dataset files into one if PROCESS_ENTIRE_DATASET is enabled.

    :param files_to_process: List of file paths to process
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (combined_df, combined_file_for_features, updated_files_list) or (None, None, files_to_process)
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Verifying if dataset combination is needed...{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message
        
        process_entire_dataset = config.get("execution", {}).get("process_entire_dataset", False)  # Get process entire dataset flag from config

        if process_entire_dataset and len(files_to_process) > 1:  # If combining is enabled and multiple files exist
            verbose_output(
                f"{BackgroundColors.GREEN}Attempting to combine {BackgroundColors.CYAN}{len(files_to_process)}{BackgroundColors.GREEN} dataset files...{Style.RESET_ALL}",
                config=config
            )  # Output the verbose message
            result = combine_dataset_files(files_to_process, config=config)  # Attempt to combine all files
            if result is not None:  # If combination was successful
                combined_df, combined_target_col = result  # Unpack the combined dataframe and target column
                combined_file_for_features = files_to_process[0]  # Use first file for feature selection metadata
                files_to_process = ["combined"]  # Replace file list with single "combined" entry
                return (combined_df, combined_file_for_features, files_to_process)  # Return combined data and updated file list
            else:  # If combination failed
                print(
                    f"{BackgroundColors.YELLOW}Warning: Could not combine dataset files. Processing individually.{Style.RESET_ALL}"
                )  # Output warning message

        return (None, None, files_to_process)  # Return original file list unchanged
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def load_and_preprocess_dataset(file, combined_df, config=None):
    """Delegate to :func:`dataset_evaluation.load_and_preprocess_dataset` with the active runtime."""
    return dataset_evaluation.load_and_preprocess_dataset(
        file, combined_df, config, _runtime=sys.modules[__name__],
    )


def prepare_models_with_hyperparameters(file_path, config=None):
    """
    Prepares base models and applies hyperparameter optimization results if available.

    :param file_path: Path to the dataset file for loading hyperparameters
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Tuple (base_models, hp_params_map)
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Preparing models with hyperparameters for: {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        base_models = get_models(config=config)  # Get the base models with default parameters

        hp_params_map = {}  # Initialize empty hyperparameters mapping
        hp_results_raw = extract_hyperparameter_optimization_results(file_path, config=config)  # Extract hyperparameter optimization results

        if hp_results_raw:  # If results were found, extract the params mapping and apply
            hp_params_map = {
                k: (v.get("best_params") if isinstance(v, dict) else v) for k, v in hp_results_raw.items()
            }  # Extract only the best_params mapping
            base_models = apply_hyperparameters_to_models(hp_params_map, base_models, config=config)  # Apply hyperparameters to base models
            verbose_output(
                f"{BackgroundColors.GREEN}Applied hyperparameters from optimization results{Style.RESET_ALL}",
                config=config
            )  # Output the verbose message

        return (base_models, hp_params_map)  # Return models and hyperparameters mapping
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def locate_and_verify_artifacts(file_path, config=None):
    """
    Locate and verify artifacts for feature selection, hyperparameters and data augmentation.

    :param file_path: Path to the dataset CSV file
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Dict with keys: 'ga', 'pca', 'rfe', 'extra_trees', 'hyperparams', 'augmented_file'
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Verifying artifacts for: {BackgroundColors.CYAN}{file_path}{Style.RESET_ALL}",
            config=config,
        )  # Inform which file we're verifying

        artifacts = {}  # Prepare return mapping

        ga_features = None  # Placeholder for GA features
        try:
            ga_features = extract_genetic_algorithm_features(file_path, config=config)  # Try extracting GA features
        except Exception as e:  # Guard extraction to avoid raising
            print(f"{BackgroundColors.YELLOW}Warning: GA extraction failed for {file_path}: {e}{Style.RESET_ALL}")  # Warn on failure
            ga_features = None  # Normalize to None on failure
        artifacts["ga"] = ga_features  # Store GA features (or None)

        pca_n = None  # Placeholder for PCA components
        try:
            pca_n = extract_principal_component_analysis_features(file_path, config=config)  # Try extracting PCA n_components
        except Exception as e:  # Guard extraction
            print(f"{BackgroundColors.YELLOW}Warning: PCA extraction failed for {file_path}: {e}{Style.RESET_ALL}")  # Warn on failure
            pca_n = None  # Normalize to None
        artifacts["pca"] = pca_n  # Store PCA components (or None)

        rfe_sel = None  # Placeholder for RFE selected features
        try:
            rfe_sel = extract_recursive_feature_elimination_features(file_path, config=config)  # Try extracting RFE features
        except Exception as e:  # Guard extraction
            print(f"{BackgroundColors.YELLOW}Warning: RFE extraction failed for {file_path}: {e}{Style.RESET_ALL}")  # Warn on failure
            rfe_sel = None  # Normalize to None
        artifacts["rfe"] = rfe_sel  # Store RFE selection (or None)

        extra_trees_sel = None  # Placeholder for Extra Trees selected features
        try:  # Attempt Extra Trees artifact extraction
            extra_trees_sel = extract_extra_trees_features(file_path, config=config)  # Try extracting Extra Trees features
        except Exception as e:  # Handle Extra Trees extraction failures according to enablement
            if config.get("stacking", {}).get("feature_sets_config", {}).get("use_extra_trees", True):  # Preserve enabled Extra Trees as a required artifact
                raise  # Re-raise enabled Extra Trees artifact errors
            print(f"{BackgroundColors.YELLOW}Warning: Extra Trees extraction failed for {file_path}: {e}{Style.RESET_ALL}")  # Warn on disabled-mode extraction failure
            extra_trees_sel = None  # Normalize to None
        artifacts["extra_trees"] = extra_trees_sel  # Store Extra Trees selection (or None)

        hyperparams = None  # Placeholder for hyperparameters mapping
        try:
            if not config.get("stacking", {}).get("hpo_legacy_context"):
                hyperparams = extract_hyperparameter_optimization_results(file_path, config=config)  # Try locating HP CSV and parsing
        except Exception as e:  # Guard extraction
            print(f"{BackgroundColors.YELLOW}Warning: Hyperparameter extraction failed for {file_path}: {e}{Style.RESET_ALL}")  # Warn on failure
            hyperparams = None  # Normalize to None
        artifacts["hyperparams"] = hyperparams  # Store HP mapping (or None)

        augmented = None  # Placeholder for augmented CSV path
        try:
            augmented = find_data_augmentation_file(file_path, config=config)  # Try locating augmented CSV using config-aware finder
            if augmented:  # If found
                # Also collect PNG image path with same stem if present
                aug_png = Path(augmented).with_suffix(".png")  # Build PNG path by changing suffix
                if aug_png.exists():  # If PNG exists
                    artifacts["augmented_image"] = str(aug_png)  # Store image path
        except Exception as e:  # Guard finder
            print(f"{BackgroundColors.YELLOW}Warning: Data augmentation lookup failed for {file_path}: {e}{Style.RESET_ALL}")  # Warn on failure
            augmented = None  # Normalize to None
        artifacts["augmented_file"] = augmented  # Store augmented CSV path (or None)

        return artifacts  # Return mapping of discovered artifacts
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def extract_metrics_from_result(result):
    """
    Extracts metrics from a result dictionary into a list.

    :param result: Result dictionary containing metric keys
    :return: List preserving accuracy, weighted precision, weighted recall, weighted F1, FPR, FNR, and elapsed time before appended macro and per-class F1.
    """
    
    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Extracting metrics from result dictionary...{Style.RESET_ALL}"
        )  # Output the verbose message

        return [
            result.get("accuracy", 0),  # Get accuracy or default to 0
            resolve_result_metric_float(result, "weighted_precision") or 0,  # Read weighted precision with legacy fallback.
            resolve_result_metric_float(result, "weighted_recall") or 0,  # Read weighted recall with legacy fallback.
            resolve_result_metric_float(result, "weighted_f1_score") or 0,  # Read authoritative weighted F1 with legacy fallback.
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


def calculate_all_improvements(orig_metrics, merged_metrics):
    """
    Calculates improvement percentages for all metrics comparing original vs merged data.

    :param orig_metrics: Metric list with established first seven positions and appended macro/per-class F1.
    :param merged_metrics: Metric list with established first seven positions and appended macro/per-class F1.
    :return: Dictionary of improvement percentages for each metric
    """
    
    try:
        verbose_output(
            f"{BackgroundColors.GREEN}Calculating metric improvements...{Style.RESET_ALL}"
        )  # Output the verbose message

        return {
            "accuracy": calculate_metric_improvement(orig_metrics[0], merged_metrics[0]),  # Calculate accuracy improvement
            "weighted_precision": calculate_metric_improvement(orig_metrics[1], merged_metrics[1]),  # Calculate weighted precision improvement.
            "weighted_recall": calculate_metric_improvement(orig_metrics[2], merged_metrics[2]),  # Calculate weighted recall improvement.
            "weighted_f1_score": calculate_metric_improvement(orig_metrics[3], merged_metrics[3]),  # Calculate weighted F1 improvement.
            "fpr": calculate_metric_improvement(orig_metrics[4], merged_metrics[4]),  # Calculate FPR change (lower is better)
            "fnr": calculate_metric_improvement(orig_metrics[5], merged_metrics[5]),  # Calculate FNR change (lower is better)
            "training_time": calculate_metric_improvement(orig_metrics[6], merged_metrics[6]),  # Calculate time change (lower is better)
            "macro_f1_score": calculate_metric_improvement(orig_metrics[7], merged_metrics[7]),  # Calculate macro F1 improvement.
        }  # Return dictionary of improvements
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def print_model_comparison(feature_set, model_name, orig_metrics, aug_metrics, merged_metrics, improvements):
    """Delegate to :func:`reporting_pipeline.print_model_comparison` with the active runtime."""
    return reporting_pipeline.print_model_comparison(
        feature_set, model_name, orig_metrics, aug_metrics, merged_metrics, improvements,
        _runtime=sys.modules[__name__],
    )


def build_comparison_result_entry(orig_result, feature_set, classifier_type, model_name, data_source, metrics, improvements, n_features_override=None, n_samples_train_override=None, n_samples_test_override=None, experiment_id=None, experiment_mode="original_only", augmentation_ratio=None):
    """
    Builds a single comparison result entry for CSV export.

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
            f"{BackgroundColors.GREEN}Building comparison result entry for: {BackgroundColors.CYAN}{model_name}{BackgroundColors.GREEN}, data source: {BackgroundColors.CYAN}{data_source}{Style.RESET_ALL}"
        )  # Output the verbose message

        return {
            "dataset": orig_result["dataset"],  # Dataset name from original result
            "feature_set": feature_set,  # Feature set name
            "classifier_type": classifier_type,  # Classifier type
            "model_name": model_name,  # Model name
            "data_source": data_source,  # Data source label
            "experiment_id": experiment_id,  # Unique experiment identifier for traceability
            "experiment_run": parse_persisted_experiment_run_value(orig_result.get("experiment_run", 1), "experiment_run"),  # Preserve repeated-run index from source result.
            "experiment_mode": experiment_mode,  # Persist original-only or augmented-testing semantics.
            "augmentation_ratio": resolve_persisted_augmentation_ratio(experiment_mode, augmentation_ratio),  # Augmentation ratio with 0.0 for original-only rows
            "n_features": n_features_override if n_features_override is not None else orig_result["n_features"],  # Number of features
            "n_samples_train": n_samples_train_override if n_samples_train_override is not None else orig_result["n_samples_train"],  # Training samples count
            "n_samples_test": n_samples_test_override if n_samples_test_override is not None else orig_result["n_samples_test"],  # Test samples count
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
            "weighted_precision_improvement": improvements.get("weighted_precision", 0.0),  # Weighted precision improvement percentage.
            "weighted_recall_improvement": improvements.get("weighted_recall", 0.0),  # Weighted recall improvement percentage.
            "weighted_f1_score_improvement": improvements.get("weighted_f1_score", 0.0),  # Weighted F1 improvement percentage.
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


def generate_ratio_comparison_report(results_original, all_ratio_results, config=None):
    """Delegate to :func:`reporting_pipeline.generate_ratio_comparison_report` with the active runtime."""
    return reporting_pipeline.generate_ratio_comparison_report(
        results_original, all_ratio_results, config, _runtime=sys.modules[__name__],
    )


def load_and_validate_augmented_data(file, df_original_cleaned, config=None):
    """
    Locates, loads, preprocesses, and validates augmented data for the given file.

    :param file: Original file path used to locate the augmented counterpart
    :param df_original_cleaned: Cleaned original dataframe for validation reference
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Cleaned augmented dataframe, or None if loading or validation fails
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        augmented_file = find_data_augmentation_file(file, config=config)  # Look for augmented data file using wgangp.py naming convention

        if augmented_file is None:  # If no augmented file found at expected path
            print(
                f"\n{BackgroundColors.YELLOW}No augmented data found for this file. Skipping augmentation comparison.{Style.RESET_ALL}"
            )  # Print warning message about missing augmented file
            return None  # Signal caller that no augmented data is available

        df_augmented = load_augmented_dataset(augmented_file, config=config)  # Load the augmented dataset using configured augmentation format

        if df_augmented is None:  # If augmented dataset failed to load from disk
            print(
                f"{BackgroundColors.YELLOW}Warning: Failed to load augmented dataset from {BackgroundColors.CYAN}{augmented_file}{BackgroundColors.YELLOW}. Skipping.{Style.RESET_ALL}"
            )  # Print warning message about load failure
            return None  # Signal caller that loading failed

        df_augmented_cleaned = preprocess_dataframe(df_augmented, remove_zero_variance=True, config=config)  # Always remove zero-variance features before augmented testing.

        if not validate_augmented_dataframe(df_original_cleaned, df_augmented_cleaned, file):  # Validate augmented data is compatible with original
            return None  # Signal caller that validation failed

        return df_augmented_cleaned  # Return the cleaned and validated augmented dataframe
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_single_ratio_experiment(file, df_original_cleaned, df_augmented_cleaned, feature_names, ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features, base_models, hp_params_map, ratio, ratio_idx, total_ratios, config=None):  # Run one augmented ratio with all enabled feature artifacts
    """Delegate to :func:`dataset_evaluation.run_single_ratio_experiment` with the active runtime."""
    return dataset_evaluation.run_single_ratio_experiment(
        file, df_original_cleaned, df_augmented_cleaned, feature_names, ga_selected_features,
        pca_n_components, rfe_selected_features, extra_trees_selected_features, base_models, hp_params_map,
        ratio, ratio_idx, total_ratios, config, _runtime=sys.modules[__name__],
    )


def process_augmented_data_evaluation(file, df_original_cleaned, feature_names, ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features, base_models, hp_params_map, results_original, config=None):  # Run ratio-based augmented evaluation
    """Delegate to :func:`dataset_evaluation.process_augmented_data_evaluation` with the active runtime."""
    return dataset_evaluation.process_augmented_data_evaluation(
        file, df_original_cleaned, feature_names, ga_selected_features, pca_n_components,
        rfe_selected_features, extra_trees_selected_features, base_models, hp_params_map, results_original,
        config, _runtime=sys.modules[__name__],
    )


def save_combined_files_results_to_csv(reference_file, results_list, config=None):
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

        combined_files_results_filename = config.get("stacking", {}).get("combined_files_results_filename", "Stacking_Classifiers_CombinedFiles_Results.csv")  # Get combined files evaluation results filename from config
        reference_file_path = Path(reference_file)  # Create Path object from reference file
        dataset_root = resolve_dataset_root_path(str(reference_file_path))  # Resolve Feature_Analysis root from file or directory input.
        feature_analysis_dir = dataset_root / "Feature_Analysis"  # Build Feature_Analysis directory path from dataset root.
        os.makedirs(feature_analysis_dir, exist_ok=True)  # Ensure directory exists on disk

        combined_config = dict(config)  # Copy configuration so combined export can override only the result filename
        combined_stacking_config = dict(combined_config.get("stacking", {}))  # Copy stacking configuration before filename override
        combined_stacking_config["results_filename"] = combined_files_results_filename  # Use the configured combined-files result filename
        combined_config["stacking"] = combined_stacking_config  # Store the filename override in the copied configuration
        save_stacking_results(str(reference_file_path), results_list, config=combined_config)  # Save combined files evaluation results with the combined filename

        return feature_analysis_dir  # Return Feature_Analysis directory path for reuse
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def save_combined_files_augmentation_comparison(results_original, all_ratio_results, feature_analysis_dir, config=None, comparison_results=None):
    """
    Generates a ratio comparison report and saves it to a CSV file in the feature analysis directory.

    :param results_original: Results dictionary from the original-data-only evaluation
    :param all_ratio_results: Dictionary mapping augmentation ratio floats to their evaluation result dicts
    :param feature_analysis_dir: Path object pointing to the Feature_Analysis output directory
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        if comparison_results is None and not all_ratio_results:  # If no prebuilt comparisons or ratio experiments produced results
            print(
                f"{BackgroundColors.YELLOW}No augmentation ratio experiments completed successfully for combined files evaluation.{Style.RESET_ALL}"
            )  # Print warning about no completed experiments
            return  # Exit early since there is nothing to compare

        if comparison_results is None:  # Build comparisons from result mappings for legacy callers
            comparison_results = generate_ratio_comparison_report(results_original, all_ratio_results, config=config)  # Generate comparison report across all evaluated augmentation ratios

        augmentation_comparison_filename = config.get("stacking", {}).get("augmentation_comparison_filename", "Data_Augmentation_Comparison_Results.csv")  # Get base comparison filename from config
        combined_files_comparison_filename = augmentation_comparison_filename.replace(".csv", "_CombinedFiles.csv")  # Build combined files evaluation-specific comparison filename
        combined_files_comparison_path = feature_analysis_dir / combined_files_comparison_filename  # Construct full output path inside Feature_Analysis directory

        save_augmentation_comparison_results(str(combined_files_comparison_path), comparison_results, config=config)  # Save comparison results to the CSV file

        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Combined files evaluation data augmentation ratio-based comparison complete!{Style.RESET_ALL}"
        )  # Print success message indicating comparison report has been saved
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def run_combined_files_augmentation_ratio_experiment(reference_file, combined_files_df, combined_augmented_df, feature_names, ga_selected_features, pca_n_components, rfe_selected_features, extra_trees_selected_features, base_models, hp_params_map, attack_types_list, ratio, ratio_idx, total_steps, dataset_name, config=None):  # Run one combined-files augmented ratio
    """Delegate to :func:`combined_orchestration.run_combined_files_augmentation_ratio_experiment` with the active runtime."""
    return combined_orchestration.run_combined_files_augmentation_ratio_experiment(
        reference_file, combined_files_df, combined_augmented_df, feature_names, ga_selected_features,
        pca_n_components, rfe_selected_features, extra_trees_selected_features, base_models, hp_params_map,
        attack_types_list, ratio, ratio_idx, total_steps, dataset_name, config,
        _runtime=sys.modules[__name__],
    )


def print_combined_files_augmentation_header(augmentation_ratios):
    """
    Prints the formatted header block announcing ratio-based data augmentation experiments for combined files evaluation mode.

    :param augmentation_ratios: List of augmentation ratio floats to be evaluated
    :return: None
    """

    try:
        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.CYAN}{'='*100}{Style.RESET_ALL}"
        )  # Print top separator line for the augmentation experiments section
        print(
            f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}RATIO-BASED DATA AUGMENTATION EXPERIMENTS (Combined Files Evaluation){Style.RESET_ALL}"
        )  # Print the section title for ratio-based combined files evaluation augmentation
        print(
            f"{BackgroundColors.GREEN}Ratios to evaluate: {BackgroundColors.CYAN}{[f'{int(r*100)}%' for r in augmentation_ratios]}{Style.RESET_ALL}"
        )  # Print the list of augmentation ratios that will be evaluated
        print(
            f"{BackgroundColors.BOLD}{BackgroundColors.CYAN}{'='*100}{Style.RESET_ALL}\n"
        )  # Print bottom separator line for the augmentation experiments section
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def load_and_combine_augmented_combined_files(original_files_list, config=None):
    """
    Loads augmented files for combined files evaluation mode and combines them into a single DataFrame.

    :param original_files_list: List of original file paths used to find corresponding augmented files
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: Combined augmented DataFrame on success, or None if loading or combination fails
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        augmented_files_list = load_augmented_files_for_combined_evaluation(original_files_list, config=config)  # Load the list of augmented file paths

        if not augmented_files_list:  # If no augmented files were found
            print(
                f"{BackgroundColors.YELLOW}No augmented files found for combined files evaluation mode. Skipping augmentation testing.{Style.RESET_ALL}"
            )  # Print warning about missing augmented files
            return None  # Signal caller to exit early

        combined_augmented_df, augmented_attack_types, augmented_target_col = combine_files_for_combined_evaluation(augmented_files_list, config=config)  # Combine augmented sources after mandatory zero-variance removal.

        if combined_augmented_df is None:  # If augmented file combination failed
            print(
                f"{BackgroundColors.YELLOW}Failed to combine augmented files for combined files evaluation. Skipping augmentation testing.{Style.RESET_ALL}"
            )  # Print warning about combination failure
            return None  # Signal caller to exit early

        return combined_augmented_df  # Return the combined augmented DataFrame for ratio experiments
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def process_combined_files_augmentation_testing(reference_file, original_files_list, combined_files_df, feature_names, ga_selected_features, pca_n_components, rfe_selected_features, base_models, hp_params_map, attack_types_list, results_original, augmentation_ratios, total_steps, feature_analysis_dir, dataset_name, config=None, extra_trees_selected_features=None):  # Process combined-files augmentation with every selected-feature artifact available.
    """Delegate to :func:`combined_orchestration.process_combined_files_augmentation_testing` with the active runtime."""
    return combined_orchestration.process_combined_files_augmentation_testing(
        reference_file, original_files_list, combined_files_df, feature_names, ga_selected_features,
        pca_n_components, rfe_selected_features, base_models, hp_params_map, attack_types_list,
        results_original, augmentation_ratios, total_steps, feature_analysis_dir, dataset_name, config,
        extra_trees_selected_features, _runtime=sys.modules[__name__],
    )


def compute_class_distribution(combined_df: pd.DataFrame, target_col: str) -> List[Tuple[str, int, float]]:
    """
    Compute sorted class distribution for a target column.

    :param combined_df: Combined DataFrame containing the target column.
    :param target_col: Name of the target column to count values for.
    :return: List of tuples (label, count, percentage) sorted descending by count.
    """

    try:
        counts = combined_df[target_col].value_counts(dropna=False)  # Get value counts including NaN as a category
        counts_sorted = counts.sort_values(ascending=False)  # Sort counts descending to show most frequent classes first
        total_samples = int(counts_sorted.sum())  # Compute total number of samples across all classes
        distribution = [(str(label), int(count), (int(count) / total_samples) * 100) for label, count in counts_sorted.items()]  # Build list of (label, count, percentage) tuples
        return distribution  # Return the structured distribution result
    except Exception as e:  # On exception, propagate for outer handlers to log and notify
        raise


def order_sequential_combined_tasks_by_runtime(sort_tasks: List[dict], cache_dict: dict, process_payload: dict) -> List[tuple]:
    """Reorder classifiers inside canonical feature/HP/ratio groups only."""

    sort_groups = {}
    for task in sort_tasks:
        group_key = (task["feature_set"], task["hyperparameters_enabled"], task["augmentation_ratio"])
        sort_groups.setdefault(group_key, []).append(task)
    sort_pending_feature_process_tasks_by_elapsed_time(sort_groups, cache_dict, process_payload)
    return [
        (*group_key, task["classifier_name"])
        for group_key, queue in sort_groups.items()
        for task in sorted(queue, key=lambda item: item["classifier_name"] == "StackingClassifier")
    ]


def sequential_combined_reuse_enabled(config):
    """Keep specialized worker, recovery, cached-rerun and AutoML lifecycles unchanged."""
    stacking_cfg = config.get("stacking", {})
    memory_cfg = stacking_cfg.get("memory_management", {})
    return (resolve_boolean_value(memory_cfg.get("reuse_combined_preprocessing", True), True)
            and resolve_boolean_value(memory_cfg.get("spill_full_feature_arrays_after_full_eval", True), True)
            and not any(validate_feature_set_workers(config.get("evaluation", {}).get("feature_set_workers")).values())
            and not stacking_cfg.get("model_recovery", False)
            and not config.get("execution", {}).get("skip_train_if_model_exists", False)
            and not config.get("explainability", {}).get("enabled", False)
            and not stacking_cfg.get("automl_only", False)
            and not stacking_cfg.get("methods", {}).get("automl", True)
            and resolve_cached_rerun_count(config) == 0)


def process_combined_files_evaluation(original_files_list, combined_files_df, attack_types_list, dataset_name, config=None, _data_session=None, _original_signatures=None):
    """Delegate to :func:`combined_orchestration.process_combined_files_evaluation` with the active runtime."""
    _owned_combined_files_df = [combined_files_df]
    del combined_files_df
    return combined_orchestration.process_combined_files_evaluation(
        original_files_list, _owned_combined_files_df, attack_types_list, dataset_name, config,
        _data_session, _original_signatures, _runtime=sys.modules[__name__],
    )


def print_file_processing_header(file, config=None):
    """
    Prints formatted header for file processing section.

    :param file: File path being processed
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        progress_idx = config.get("execution", {}).get("progress_index", None)  # Get progress index from config when provided
        progress_total = config.get("execution", {}).get("progress_total", None)  # Get progress total from config when provided
        if progress_idx is not None and progress_total is not None:  # If both progress values are present
            verbose_output(f"{BackgroundColors.GREEN}Printing file processing header for: {BackgroundColors.CYAN}[{progress_idx}/{progress_total}]: {file}{Style.RESET_ALL}", config=config)  # Output the verbose message with index
        else:  # If no progress metadata is available
            verbose_output(f"{BackgroundColors.GREEN}Printing file processing header for: {BackgroundColors.CYAN}{file}{Style.RESET_ALL}", config=config)  # Output the verbose message without index

        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}{'='*100}{Style.RESET_ALL}"
        )  # Print separator line
        if progress_idx is not None and progress_total is not None:  # If both progress values are present
            print(f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}Processing file [{progress_idx}/{progress_total}]: {BackgroundColors.CYAN}{file}{Style.RESET_ALL}")  # Print file being processed with index
        else:  # If no progress metadata is available
            print(f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}Processing file: {BackgroundColors.CYAN}{file}{Style.RESET_ALL}")  # Print file being processed without index
        print(
            f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}{'='*100}{Style.RESET_ALL}\n"
        )  # Print separator line
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def process_single_file_evaluation(file, combined_df, combined_file_for_features, config=None):
    """Delegate to :func:`dataset_evaluation.process_single_file_evaluation` with the active runtime."""
    return dataset_evaluation.process_single_file_evaluation(
        file, combined_df, combined_file_for_features, config, _runtime=sys.modules[__name__],
    )


def annotate_results_with_combination_flags(results_list, feature_selection_enabled, hyperparameters_enabled, data_augmentation_enabled=False):
    """
    Annotate result entries with combination flags for FS, HP, and DA.

    :param results_list: List of result dictionaries to annotate
    :param feature_selection_enabled: Whether feature selection was enabled
    :param hyperparameters_enabled: Whether hyperparameters were enabled
    :param data_augmentation_enabled: Whether data augmentation was enabled
    :return: None (modifies results_list in place)
    """

    try:
        for row in results_list:  # For each result row in the list
            row["augmentation_ratio"] = resolve_persisted_augmentation_ratio(row.get("experiment_mode", "original_only"), row.get("augmentation_ratio", None))  # Persist explicit baseline or augmented ratio metadata.
            row["feature_selection_enabled"] = resolve_persisted_feature_selection_enabled(row.get("feature_set", ""), feature_selection_enabled)  # Mark row-level feature selection status.
            row["hyperparameters_enabled"] = hyperparameters_enabled  # Mark hyperparameters status
            row["hyperparameter_mode"] = "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"  # Preserve the explicit HP mode in exported rows
            row["data_augmentation_enabled"] = resolve_persisted_data_augmentation_enabled(row.get("experiment_mode", "original_only"), row.get("augmentation_ratio", None), data_augmentation_enabled)  # Mark row-level data augmentation status.
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def list_grid_feature_modes(ga_selected_features: Optional[List[Any]], pca_n_components: Optional[int], rfe_selected_features: Optional[List[Any]], extra_trees_selected_features: Optional[List[Any]], feature_names: List[Any], config: Optional[dict] = None) -> List[str]:  # List canonical feature modes
    """
    List the feature modes that the sequential evaluation iterator will generate.

    :param ga_selected_features: Selected feature names produced by GA, if available
    :param pca_n_components: Number of PCA components to use, if available
    :param rfe_selected_features: Selected feature names produced by RFE, if available
    :param extra_trees_selected_features: Selected feature names produced by Extra Trees, if available
    :param feature_names: List of available feature names in the dataset
    :param config: Optional configuration dictionary; uses global CONFIG when None
    :return: Ordered feature mode names that will be generated
    """

    if config is None:  # If no config provided
        config = CONFIG  # Use global CONFIG

    methods_cfg = config.get("stacking", {}).get("methods", {})  # Read feature-selection method toggle
    if not methods_cfg.get("feature_selection", True):  # Disabled feature selection always produces only the required full-feature baseline
        return ["Full Features"]  # Return only the full-feature baseline

    feature_sets_config = config.get("stacking", {}).get("feature_sets_config", {})  # Read enabled feature strategies
    feature_signatures: set[Tuple[str, Any]] = set()  # Track semantic feature-set identities to mirror assembly behavior
    feature_modes = []  # Accumulate only feature modes enabled by the resolved configuration
    if feature_sets_config.get("use_full", True):  # Include Full Features only when its config or CLI strategy is enabled
        full_signature = ("features", tuple(sorted(sanitize_feature_name(name) for name in feature_names)))  # Build full-feature identity
        feature_signatures.add(full_signature)  # Register full-feature identity for duplicate suppression
        feature_modes.append("Full Features")  # Add the enabled full-feature mode first

    explicit_features = feature_sets_config.get("explicit_features", []) or []  # Read optional explicit feature strategy
    sanitized_col_map = {sanitize_feature_name(name): name for name in feature_names}  # Build normalized feature lookup
    valid_explicit = list(dict.fromkeys(sanitized_col_map[sanitize_feature_name(name)] for name in explicit_features if sanitize_feature_name(name) in sanitized_col_map))  # Resolve valid explicit features without duplicates
    if valid_explicit:  # Count explicit mode only when at least one requested feature exists
        explicit_signature = ("features", tuple(sorted(sanitize_feature_name(name) for name in valid_explicit)))  # Build explicit feature identity
        if explicit_signature not in feature_signatures:  # Count explicit only when semantically distinct
            feature_signatures.add(explicit_signature)  # Register explicit feature identity
            feature_modes.append("Explicit Features")  # Add the distinct explicit feature mode

    if feature_sets_config.get("use_extra_trees", True) and extra_trees_selected_features:  # Count Extra Trees only when enabled and backed by a non-empty artifact
        extra_trees_signature = ("features", tuple(sorted(sanitize_feature_name(name) for name in extra_trees_selected_features)))  # Build Extra Trees feature identity
        if extra_trees_signature not in feature_signatures:  # Count Extra Trees only when semantically distinct
            feature_signatures.add(extra_trees_signature)  # Register Extra Trees feature identity
            feature_modes.append("Extra Trees Features")  # Add the distinct Extra Trees feature mode

    if feature_sets_config.get("use_ga", True) and ga_selected_features:  # Count GA only when enabled and backed by a non-empty artifact
        ga_signature = ("features", tuple(sorted(sanitize_feature_name(name) for name in ga_selected_features)))  # Build GA feature identity
        if ga_signature not in feature_signatures:  # Count GA only when semantically distinct
            feature_signatures.add(ga_signature)  # Register GA feature identity
            feature_modes.append("GA Features")  # Add the distinct GA feature mode

    if feature_sets_config.get("use_pca", True) and pca_n_components:  # Count PCA only when enabled and backed by a valid component count
        pca_signature = ("pca", int(min(pca_n_components, len(feature_names))))  # Build PCA component-space identity
        if pca_signature not in feature_signatures:  # Count PCA only when distinct from existing modes
            feature_signatures.add(pca_signature)  # Register PCA component identity
            feature_modes.append("PCA Components")  # Add the PCA feature mode

    if feature_sets_config.get("use_rfe", True) and rfe_selected_features:  # Count RFE only when enabled and backed by a non-empty artifact
        rfe_signature = ("features", tuple(sorted(sanitize_feature_name(name) for name in rfe_selected_features)))  # Build RFE feature identity
        if rfe_signature not in feature_signatures:  # Count RFE only when semantically distinct
            feature_signatures.add(rfe_signature)  # Register RFE feature identity
            feature_modes.append("RFE Features")  # Add the distinct RFE feature mode

    return feature_modes  # Return the exact ordered feature modes expected from sequential evaluation



def persistent_feature_set_processes_enabled(feature_mode_names: List[str], config: Optional[dict] = None) -> bool:  # Resolve whether the complete grid uses persistent feature-set processes
    """
    Resolve whether persistent feature-set processes are enabled for a complete grid.

    :param feature_mode_names: Ordered runtime feature-set names in the evaluation plan.
    :param config: Runtime configuration dictionary.
    :return: True when every active feature set has exactly one persistent process.
    """

    if config is None:  # Use global configuration when no explicit configuration is supplied
        config = CONFIG  # Assign the global runtime configuration
    worker_counts = validate_feature_set_workers(config.get("evaluation", {}).get("feature_set_workers", None))  # Normalize the effective process mapping
    if not any(worker_counts.values()):  # Preserve the established sequential path when every count is zero
        return False  # Report disabled persistent feature-set multiprocessing
    active_keys = [resolve_feature_set_worker_key(name) for name in feature_mode_names]  # Resolve every active runtime feature set
    if any(worker_counts[key] != 1 for key in active_keys):  # Require one persistent process for every active feature set
        raise ValueError(f"Persistent feature-set execution requires exactly one worker for every active feature set: {active_keys}")  # Reject partial process mappings
    inactive_positive_keys = [key for key, count in worker_counts.items() if count == 1 and key not in active_keys]  # Identify configured workers without an active feature queue
    if inactive_positive_keys:  # Reject process creation for feature sets absent from the plan
        raise ValueError(f"Configured feature-set workers have no active evaluation plan: {inactive_positive_keys}")  # Prevent misleading idle workers outside the requested plan
    return True  # Enable one persistent process per active feature set



def build_feature_process_plan(evaluation_plan: List[Tuple[str, bool, Optional[float], str]], feature_metadata: dict, original_sample_count: int, file: str, execution_mode_str: str, experiment_run: int = 1, plan_global_ids: Optional[dict] = None, canonical_total: Optional[int] = None) -> List[dict]:  # Enrich the authoritative plan with stable global and feature-local identities
    """
    Build small persistent-process task descriptors from the authoritative plan.

    :param evaluation_plan: Ordered runtime combinations from build_evaluation_plan.
    :param feature_metadata: Small feature-set metadata descriptors.
    :param original_sample_count: Original cleaned dataset row count.
    :param file: Dataset file or directory identity used for experiment IDs.
    :param execution_mode_str: Separate-files or combined-files execution mode.
    :param experiment_run: One-based repeated experiment run index.
    :param plan_global_ids: Optional mapping from eligible plan tuple to original canonical global ID.
    :param canonical_total: Optional original canonical plan total before skip filtering.
    :return: Ordered small task descriptors preserving every original combination identity.
    """

    return runtime_planning.build_feature_process_plan(
        evaluation_plan,
        feature_metadata,
        original_sample_count,
        file,
        execution_mode_str,
        experiment_run,
        plan_global_ids,
        canonical_total,
        generate_experiment_id=generate_experiment_id,
        math=math,
        resolve_feature_set_worker_key=resolve_feature_set_worker_key,
        validate_experiment_runs=validate_experiment_runs,
    )


def feature_process_cache_result(task: dict, cache_dict: Optional[dict], attack_types_combined: Any) -> Optional[dict]:  # Resolve one shape-compatible cached task result
    """
    Resolve one shape-compatible cached result for a process task.

    :param task: Small feature-process task descriptor.
    :param cache_dict: Resume cache mapping keyed by production identities.
    :param attack_types_combined: Combined attack scope, or None.
    :return: Compatible cached result dictionary, or None.
    """

    if task.get("experiment_mode") == "original_training_augmented_training":  # Require a fresh fit until cache rows carry complete split and synthetic provenance.
        return None  # Prevent incomplete historical cache metadata from authorizing augmented-training reuse.
    if not cache_dict:  # Return a cache miss when no recovered entries exist
        return None  # Signal that this task remains pending
    resume_key = build_resume_cache_key(task["execution_mode"], task["data_source_label"], task["experiment_mode"], task["augmentation_ratio"], attack_types_combined, task["feature_set"], task["classifier_name"], task["hyperparameters_enabled"])  # Build the unchanged complete cache identity
    cached_result = cache_dict.get(resume_key)  # Read the candidate cache row without mutation
    if cached_result is None:  # Return a cache miss for an absent identity
        return None  # Keep the task pending
    cached_feature_names = cached_result.get("features_list")  # Read ordered persisted feature identity
    expected_test_count = task.get("expected_n_samples_test")  # Read exact original count or deferred augmented cardinality
    sample_counts_compatible = True if is_lstm_classifier_name(task.get("classifier_name")) else int(cached_result.get("n_samples_train", -1)) == int(task["expected_n_samples_train"])  # LSTM sequence counts are produced after verified windowing.
    test_count_compatible = is_lstm_classifier_name(task.get("classifier_name")) or expected_test_count is None or int(cached_result.get("n_samples_test", -1)) == int(expected_test_count)  # Avoid opening augmentation rows solely to validate cached ratio cardinality
    compatible = int(cached_result.get("n_features", -1)) == int(task["expected_n_features"]) and [str(name) for name in (cached_feature_names if isinstance(cached_feature_names, list) else [])] == [str(name) for name in task["expected_feature_names"]] and sample_counts_compatible and test_count_compatible  # Require exact active shape and ordered feature identity
    return cached_result if compatible else None  # Return only a fully compatible cached result


def resolve_fully_cached_ratios(tasks: List[dict], cache_dict: dict, attack_types_combined: Any) -> set:
    """Use the normal cache policy before skipping synthetic source validation."""

    return runtime_planning.resolve_fully_cached_ratios(
        tasks,
        cache_dict,
        attack_types_combined,
        feature_process_cache_result=feature_process_cache_result,
    )


def format_previous_run_duration_label(duration_seconds: Optional[float]) -> str:
    """
    Format one persisted earlier run duration for training progress output.

    :param duration_seconds: Persisted total execution duration in seconds.
    :return: Duration label or unavailable.
    """

    if duration_seconds is None:  # Treat absent persisted timing as unavailable.
        return "unavailable"  # Return required unavailable marker.
    return calculate_execution_time(0, duration_seconds)  # Reuse established duration formatter.


def resolve_previous_run_duration_seconds(result_entry: dict) -> Optional[float]:
    """
    Resolve total execution duration from one persisted result row.

    :param result_entry: Deserialized cache result entry.
    :return: Positive finite total execution seconds, or None when unavailable.
    """

    return resolve_runtime_elapsed_seconds(result_entry.get("elapsed_time_s", None))  # Use elapsed_time_s because evaluate_individual_classifier records total fit-to-metrics duration.


def build_previous_run_duration_seconds_by_task(
    csv_path: str, tasks: List[dict], config: Optional[dict],
    attack_types_combined: Any, history_rows: Optional[List[dict]] = None,
) -> dict:
    """
    Build previous-run duration seconds for planned tasks from authoritative earlier cache runs.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param tasks: Planned task descriptors using production cache identity fields.
    :param config: Runtime configuration dictionary.
    :param attack_types_combined: Combined attack scope, or None.
    :param history_rows: Optional collector of validated earlier cache rows for timing-only estimates.
    :return: Mapping from task global ID to longest previous duration seconds or None.
    """

    active_config = config if config is not None else CONFIG  # Resolve runtime configuration.
    current_run = get_current_experiment_run(active_config)  # Resolve current logical run.
    duration_seconds_by_task: Dict[Any, Optional[float]] = {task["global_id"]: None for task in tasks}  # Initialize every task with no trusted duration.
    prior_runs = [run_number for run_number in discover_cache_artifact_run_numbers(csv_path, config=active_config) if int(run_number) < current_run]  # Keep only genuinely earlier logical runs.
    if not prior_runs:  # Return defaults when no earlier cache artifact exists.
        return duration_seconds_by_task  # Preserve first-execution semantics.
    for run_number in prior_runs:  # Visit every earlier run so longest matching duration wins.
        run_config = build_experiment_run_config(active_config, int(run_number))  # Build run-specific cache configuration.
        run_cache = load_cache_results(csv_path, config=run_config, notify_discovery=False)  # Load authoritative recovered rows for this logical run.
        if not run_cache:  # Ignore empty or unrecoverable earlier runs.
            continue  # Move to next earlier run.
        if history_rows is not None:
            # Retain only timing metadata, not large metrics or prediction payloads.
            timing_fields = (
                "elapsed_time_s", "execution_mode", "dataset",
                "attack_types_combined", "hyperparameter_mode",
                "hyperparameters_enabled", "data_source", "experiment_mode",
                "augmentation_ratio", "feature_set", "model_name",
                "features_list", "n_features", "n_samples_train", "n_samples_test",
            )
            history_rows.extend(
                {key: row[key] for key in timing_fields if key in row}
                for row in run_cache.values()
            )
        for task in tasks:  # Resolve this run's matching row for every planned task.
            previous_result = feature_process_cache_result(task, run_cache, attack_types_combined)  # Reuse production cache identity and compatibility rules.
            if previous_result is None:  # Leave prior label unchanged when this run lacks the task.
                continue  # Move to next task.
            duration_seconds = resolve_previous_run_duration_seconds(previous_result)  # Resolve trustworthy total duration seconds.
            if duration_seconds is None:  # Ignore missing or invalid historical timings.
                continue  # Move to next task.
            global_id = task["global_id"]  # Reuse existing task identity for label storage.
            if duration_seconds_by_task[global_id] is None or duration_seconds > float(duration_seconds_by_task[global_id]):  # Keep longest valid historical duration.
                duration_seconds_by_task[global_id] = duration_seconds  # Store conservative historical duration reference.
    return duration_seconds_by_task  # Return resolved numeric durations without retaining cache rows.


def build_previous_run_duration_labels(csv_path: str, tasks: List[dict], config: Optional[dict], attack_types_combined: Any) -> dict:
    """
    Build previous-run duration labels for planned tasks from authoritative earlier cache runs.

    :param csv_path: Dataset file or directory identity used for cache placement.
    :param tasks: Planned task descriptors using production cache identity fields.
    :param config: Runtime configuration dictionary.
    :param attack_types_combined: Combined attack scope, or None.
    :return: Mapping from task global ID to previous duration label.
    """

    duration_seconds_by_task = build_previous_run_duration_seconds_by_task(csv_path, tasks, config, attack_types_combined)  # Resolve historical seconds through the shared cache identity path.
    duration_labels = {global_id: format_previous_run_duration_label(duration_seconds) for global_id, duration_seconds in duration_seconds_by_task.items()}  # Format every task label through the established duration formatter.
    return duration_labels  # Return resolved labels without retaining cache rows.


def annotate_previous_run_durations(
    tasks: List[dict], csv_path: str, config: Optional[dict],
    attack_types_combined: Any, cache_dict: Optional[dict] = None,
) -> None:
    """
    Attach previous-run duration labels to planned tasks before training starts.

    :param tasks: Planned task descriptors to annotate.
    :param csv_path: Dataset file or directory identity used for cache placement.
    :param config: Runtime configuration dictionary.
    :param attack_types_combined: Combined attack scope, or None.
    :param cache_dict: Already loaded current-run cache for display-only fallback estimates.
    :return: None.
    """

    if not tasks:
        return
    history_rows: List[dict] = []
    duration_seconds_by_task = build_previous_run_duration_seconds_by_task(
        csv_path, tasks, config, attack_types_combined, history_rows=history_rows,
    )
    for task in tasks:  # Attach immutable display value to each task descriptor.
        duration_seconds = duration_seconds_by_task.get(task["global_id"])  # Read the numeric historical duration.
        task["previous_run_duration_seconds"] = duration_seconds  # Store numeric value for pending-run totals.
        task["previous_run_duration_label"] = format_previous_run_duration_label(duration_seconds)  # Store required progress field value.

    # Keep duplicate identities from different logical runs as independent samples.
    history_rows.extend((cache_dict or {}).values())
    if history_rows:
        payload = {
            "file": csv_path, "execution_mode": tasks[0]["execution_mode"],
            "attack_types_combined": attack_types_combined,
        }
        annotate_pending_runtime_estimates(tasks, dict(enumerate(history_rows)), payload)


def format_eta_pending_run_experiments_label(duration_seconds: Optional[float], unknown_count: int = 0) -> str:
    """
    Format a pending-run historical duration total for progress output.

    :param duration_seconds: Sum of trusted pending experiment durations.
    :param unknown_count: Count of pending experiments without trusted duration.
    :return: Duration label or unavailable.
    """

    if duration_seconds is None or (unknown_count > 0 and duration_seconds <= 0):
        return (f"unavailable ({unknown_count} without estimates)"
                if unknown_count else "unavailable")
    duration = calculate_execution_time(0, duration_seconds)
    if unknown_count > 0:
        return f"{duration} (partial estimated serial work; {unknown_count} without estimates)"
    return f"{duration} (estimated serial work at snapshot)" if duration_seconds > 0 else duration


def build_eta_pending_run_experiments_label(tasks: List[dict]) -> str:
    """
    Build the pending-run duration label from already annotated task descriptors.

    :param tasks: Pending task descriptors still belonging to current logical run.
    :return: Duration label or unavailable.
    """

    total_seconds = 0.0  # Accumulate known historical seconds.
    unknown_count = 0  # Count pending tasks with no trusted history.
    for task in tasks:  # Visit each current pending task exactly once.
        duration_seconds = resolve_pending_task_duration(task)  # Use exact history or a display-only fallback.
        if duration_seconds is None:  # Treat missing duration as incomplete estimate.
            unknown_count += 1  # Record unavailable task history.
            continue  # Move to next pending task.
        total_seconds += float(duration_seconds)  # Add trusted historical duration.
    return format_eta_pending_run_experiments_label(total_seconds, unknown_count)  # Format complete total or unavailable.


def remove_eta_pending_run_experiment_task(tasks: Optional[List[dict]], global_id: Any) -> None:
    """
    Remove one terminal task from an in-memory pending-run task list.

    :param tasks: Mutable pending task list, or None.
    :param global_id: Global task identity to remove.
    :return: None.
    """

    if tasks is None or global_id is None:  # Preserve callers without mutable pending state.
        return  # Nothing to update.
    resolved_global_id = int(global_id)  # Normalize task identity for comparison.
    tasks[:] = [task for task in tasks if int(task.get("global_id", -1)) != resolved_global_id]  # Remove terminal task in place for later messages.


def create_eta_pending_run_experiments_state(process_context: Any, pending_tasks: List[dict]) -> dict:
    """
    Create shared pending-run duration state for persistent feature workers.

    :param process_context: Multiprocessing context used by the feature worker coordinator.
    :param pending_tasks: Cache-filtered pending tasks for the current logical run.
    :return: Spawn-safe pending-run duration state.
    """

    max_global_id = max((int(task["global_id"]) for task in pending_tasks), default=0)  # Size compact arrays by real global IDs.
    remaining_flags = process_context.Array("b", [0] * (max_global_id + 1), lock=False)  # Store whether each global ID remains pending.
    duration_values = process_context.Array("d", [0.0] * (max_global_id + 1), lock=False)  # Store trusted seconds for each global ID.
    unknown_flags = process_context.Array("b", [0] * (max_global_id + 1), lock=False)  # Store missing-history flags for each global ID.
    total_seconds = 0.0  # Accumulate initial known pending seconds.
    unknown_count = 0  # Count initial pending tasks lacking trusted history.
    for task in pending_tasks:  # Seed arrays from actual cache-filtered pending work.
        global_id = int(task["global_id"])  # Resolve real global ID.
        duration_seconds = resolve_pending_task_duration(task)  # Use exact history or a display-only fallback.
        remaining_flags[global_id] = 1  # Mark task as still current or pending.
        if duration_seconds is None:  # Preserve incomplete estimate state.
            unknown_flags[global_id] = 1  # Mark missing trusted duration.
            unknown_count += 1  # Increment missing-history count.
        else:  # Store trusted historical seconds.
            duration_values[global_id] = float(duration_seconds)  # Store numeric duration for later subtraction.
            total_seconds += float(duration_seconds)  # Add to initial complete portion.
    return {"lock": process_context.RLock(), "remaining": remaining_flags, "durations": duration_values, "unknowns": unknown_flags, "total_seconds": process_context.Value("d", total_seconds), "unknown_count": process_context.Value("q", unknown_count)}  # Return compact shared state.


def resolve_eta_pending_run_experiments_label(state: Optional[dict]) -> str:
    """
    Resolve the current pending-run duration label from shared or absent state.

    :param state: Pending-run duration state, or None.
    :return: Duration label or unavailable.
    """

    if state is None:  # Preserve unavailable when no pending state exists.
        return "unavailable"  # Return required unavailable marker.
    with state["lock"]:  # Read shared counters consistently.
        return format_eta_pending_run_experiments_label(float(state["total_seconds"].value), int(state["unknown_count"].value))  # Format shared pending state.


def finish_eta_pending_run_experiment(state: Optional[dict], task: dict) -> None:
    """
    Remove one successfully terminal task from pending-run duration state.

    :param state: Pending-run duration state, or None.
    :param task: Task descriptor that has reached terminal persisted or skipped state.
    :return: None.
    """

    if state is None or task.get("global_id") is None:  # Preserve callers without pending state.
        return  # Nothing to update.
    global_id = int(task["global_id"])  # Resolve real global ID.
    with state["lock"]:  # Serialize updates across feature workers.
        if global_id < 0 or global_id >= len(state["remaining"]) or not state["remaining"][global_id]:  # Ignore duplicate or out-of-range terminal events.
            return  # Preserve idempotent terminal handling.
        state["remaining"][global_id] = 0  # Mark task no longer pending.
        if state["unknowns"][global_id]:  # Remove one missing-history blocker.
            state["unknown_count"].value = max(0, int(state["unknown_count"].value) - 1)  # Decrement unavailable-duration count.
        else:  # Remove known historical duration.
            state["total_seconds"].value = max(0.0, float(state["total_seconds"].value) - float(state["durations"][global_id]))  # Subtract trusted duration after terminal success.


def resolve_runtime_elapsed_seconds(value: Any) -> Optional[float]:
    """
    Resolve one cache elapsed-time value for runtime ordering.

    :param value: Raw elapsed_time_s value from a cache row.
    :return: Positive finite elapsed seconds, or None when unavailable.
    """

    return runtime_planning.resolve_runtime_elapsed_seconds(value, math=math)


def summarize_runtime_elapsed_seconds(values: List[float]) -> Optional[float]:
    """
    Summarize repeated elapsed-time values deterministically.

    :param values: Positive finite elapsed-time values for one runtime identity.
    :return: Median elapsed seconds, or None when no values exist.
    """

    return runtime_planning.summarize_runtime_elapsed_seconds(values)


def build_feature_process_task_runtime_identity(task: dict, process_payload: dict, include_shape: bool) -> tuple:
    """
    Build a runtime identity for one pending process task.

    :param task: Matrix-free task descriptor.
    :param process_payload: Small shared process payload.
    :param include_shape: Whether to include feature and sample-shape metadata.
    :return: Hashable runtime identity tuple.
    """

    dataset_identity = resolve_canonical_dataset_identity(str(process_payload["file"]), True) if task["execution_mode"] == "combined_files" else os.path.relpath(str(process_payload["file"]))  # Match result-row dataset identity semantics.
    resume_identity = build_resume_cache_key(task["execution_mode"], task["data_source_label"], task["experiment_mode"], task["augmentation_ratio"], process_payload["attack_types_combined"], task["feature_set"], task["classifier_name"], task["hyperparameters_enabled"])  # Reuse existing cache identity dimensions.
    runtime_identity = (dataset_identity,) + resume_identity  # Add dataset identity to the established resume key.
    if not include_shape:  # Return the fallback identity when exact shape is not required.
        return runtime_identity  # Return same classifier and same experiment-group identity.
    return runtime_identity + (task["expected_n_features"], task["expected_n_samples_train"], task["expected_n_samples_test"], tuple(str(name) for name in task["expected_feature_names"]))  # Add shape and feature order for exact comparable history.


def build_feature_process_result_runtime_identity(result_entry: dict, process_payload: dict, include_shape: bool) -> Optional[tuple]:
    """
    Build a runtime identity for one recovered cache result.

    :param result_entry: Deserialized cache result entry.
    :param process_payload: Small shared process payload.
    :param include_shape: Whether to include feature and sample-shape metadata.
    :return: Hashable runtime identity tuple, or None when required metadata is unavailable.
    """

    try:  # Read only normalized cache fields already trusted by resume loading.
        execution_mode = str(result_entry.get("execution_mode", process_payload["execution_mode"]))  # Resolve execution mode.
        dataset_identity = str(result_entry.get("dataset", ""))  # Resolve persisted dataset identity.
        attack_types_raw = result_entry.get("attack_types_combined", None)  # Read serialized attack-scope metadata.
        attack_types_value = safe_load_json(attack_types_raw) if isinstance(attack_types_raw, str) else attack_types_raw  # Decode only serialized attack-scope strings.
        attack_types_list = attack_types_value if isinstance(attack_types_value, list) else None  # Normalize attack scope for resume identity.
        hyperparameter_mode = str(result_entry.get("hyperparameter_mode", "Default Hyperparameters"))  # Read explicit HP mode.
        hyperparameters_enabled = resolve_boolean_value(result_entry.get("hyperparameters_enabled", False), hyperparameter_mode == "Optimized Hyperparameters")  # Resolve HP identity.
        resume_identity = build_resume_cache_key(execution_mode, str(result_entry.get("data_source", "")), str(result_entry.get("experiment_mode", "original_only")), result_entry.get("augmentation_ratio", None), attack_types_list, str(result_entry.get("feature_set", "")), str(result_entry.get("model_name", "")), hyperparameters_enabled)  # Reuse existing cache identity dimensions.
        runtime_identity = (dataset_identity,) + resume_identity  # Add dataset identity to the established resume key.
        if not include_shape:  # Return the fallback identity when exact shape is not required.
            return runtime_identity  # Return same classifier and same experiment-group identity.
        features_value = result_entry.get("features_list", None)  # Read canonical ordered feature metadata.
        features_list = safe_load_json(features_value) if isinstance(features_value, str) else features_value  # Decode serialized feature lists only.
        if not isinstance(features_list, list):  # Require ordered feature metadata for exact comparable history.
            return None  # Skip exact-shape identity without ordered features.
        return runtime_identity + (int(result_entry.get("n_features")), int(result_entry.get("n_samples_train")), int(result_entry.get("n_samples_test")), tuple(str(name) for name in features_list))  # Add shape and feature order for exact comparable history.
    except Exception:  # Treat incomplete cache metadata as unusable for runtime ordering.
        return None  # Return no runtime identity for invalid metadata.


def build_pending_runtime_estimate_index(cache_dict: dict, process_payload: dict) -> tuple:
    """Index valid cached durations once for display-only runtime estimates."""
    return runtime_planning.build_pending_runtime_estimate_index(
        cache_dict,
        process_payload,
        build_feature_process_result_runtime_identity=build_feature_process_result_runtime_identity,
        resolve_runtime_elapsed_seconds=resolve_runtime_elapsed_seconds,
        summarize_runtime_elapsed_seconds=summarize_runtime_elapsed_seconds,
    )


def resolve_pending_runtime_estimate(task: dict, process_payload: dict, estimates: tuple) -> tuple:
    """Return the most specific duration estimate and its provenance category."""
    exact, grouped, classifier_averages, _ = estimates
    exact_key = build_feature_process_task_runtime_identity(task, process_payload, True)
    group_key = build_feature_process_task_runtime_identity(task, process_payload, False)
    estimate = exact.get(exact_key, grouped.get(group_key))
    if estimate is not None:
        return estimate, "specific"
    estimate = classifier_averages.get(task["classifier_name"])
    return estimate, ("classifier_average" if estimate is not None else "missing")


def annotate_pending_runtime_estimates(tasks: List[dict], cache_dict: dict, process_payload: dict) -> None:
    """Attach estimates without reordering tasks or authorizing cache recovery."""
    estimates = build_pending_runtime_estimate_index(cache_dict, process_payload)
    for task in tasks:
        estimate, source = resolve_pending_runtime_estimate(task, process_payload, estimates)
        task["eta_runtime_estimate_s"] = estimate
        task["eta_runtime_estimate_source"] = source


def resolve_pending_task_duration(task: dict) -> Optional[float]:
    """Prefer exact earlier-run evidence, then a historical cache estimate."""
    return (resolve_runtime_elapsed_seconds(task.get("previous_run_duration_seconds"))
            or resolve_runtime_elapsed_seconds(task.get("eta_runtime_estimate_s"))
            or resolve_runtime_elapsed_seconds(task.get("pending_elapsed_time_estimate_s")))


def estimate_feature_process_task_elapsed_seconds(task: dict, cache_dict: dict, process_payload: dict) -> Optional[float]:
    """
    Estimate one task runtime from already-loaded comparable cache rows.

    :param task: Matrix-free task descriptor.
    :param cache_dict: Validated production resume cache.
    :param process_payload: Small shared process payload.
    :return: Positive finite estimated elapsed seconds, or None.
    """

    estimates = build_pending_runtime_estimate_index(cache_dict, process_payload)
    estimate, _ = resolve_pending_runtime_estimate(task, process_payload, estimates)
    return estimate


def sort_pending_feature_process_tasks_by_elapsed_time(pending_by_feature: dict, cache_dict: dict, process_payload: dict) -> None:
    """
    Sort pending process queues by historical elapsed time within comparable groups.

    :param pending_by_feature: Pending tasks keyed by feature set.
    :param cache_dict: Validated production resume cache.
    :param process_payload: Small shared process payload.
    :return: None.
    """

    return runtime_planning.sort_pending_feature_process_tasks_by_elapsed_time(
        pending_by_feature,
        cache_dict,
        process_payload,
        build_pending_runtime_estimate_index=build_pending_runtime_estimate_index,
        calculate_execution_time=calculate_execution_time,
        resolve_boolean_value=resolve_boolean_value,
        resolve_pending_runtime_estimate=resolve_pending_runtime_estimate,
    )

def build_feature_process_artifact_context(task: dict, process_payload: dict, model_prototype: Any) -> dict:  # Build the unchanged original-model artifact identity from small metadata
    """
    Build an original-trained model artifact context for a process task.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param model_prototype: Unfitted estimator prototype with effective parameters.
    :return: Deterministic production model artifact context.
    """

    transformer = hpo_compatible_pca(int(task["expected_n_features"]), process_payload["config"]) if task["feature_set"] == "PCA Components" else None  # Build the equivalent configured PCA identity when required
    artifact_feature_set = f"{task['feature_set']} - {'Optimized Hyperparameters' if task['hyperparameters_enabled'] else 'Default Hyperparameters'}"  # Preserve the existing model slot identity
    context = build_stacking_model_artifact_context(process_payload["file"], process_payload["source_files"], process_payload["execution_mode"], process_payload["attack_types_combined"], process_payload["target_column"], task["classifier_name"], model_prototype, artifact_feature_set, process_payload["input_feature_names"], task["expected_feature_names"], process_payload["label_classes"], transformer, task["hyperparameters_enabled"], task["experiment_run"], process_payload["config"].get("evaluation", {}).get("random_state", 42))  # Build existing deterministic baseline identity.
    if task["augmentation_ratio"] is not None:  # Extend only train-augmentation artifacts without invalidating baseline artifacts.
        source_paths = [str(Path(path).expanduser().resolve()) for path in process_payload["augmentation_file_paths"]]  # Preserve exact configured synthetic sources.
        source_stats = [{"path": path, "size": int(Path(path).stat().st_size), "mtime_ns": int(Path(path).stat().st_mtime_ns)} for path in source_paths]  # Preserve synthetic source provenance without loading source contents.
        context.update({"artifact_type": "stacking_augmented_training_classifier", "training_data": "original_training_plus_synthetic", "experiment_mode": "original_training_augmented_training", "augmentation_ratio": float(task["augmentation_ratio"]), "synthetic_source_files": source_stats, "original_split_identity": process_payload.get("original_split_identity")})  # Require exact train augmentation and split provenance for reuse.
    return context  # Return baseline or augmented-training artifact identity.


def feature_process_model_artifact_valid(task: dict, process_payload: dict, model_prototype: Any) -> bool:  # Validate a required original-trained model pair without loading it
    """
    Validate an original-trained model artifact required by an augmented task.

    :param task: Original-only feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param model_prototype: Unfitted estimator prototype with effective parameters.
    :return: True when the exact synchronized model and metadata pair is valid.
    """

    artifact_feature_set = f"{task['feature_set']} - {'Optimized Hyperparameters' if task['hyperparameters_enabled'] else 'Default Hyperparameters'}"  # Preserve the existing model slot identity
    dataset_name = build_filename_safe_dataset_identity(resolve_canonical_dataset_identity(str(process_payload["file"]), True)) if process_payload["execution_mode"] == "combined_files" else os.path.basename(os.path.dirname(process_payload["file"]))  # Resolve the established model directory identity
    artifact_context = build_feature_process_artifact_context(task, process_payload, model_prototype)  # Build the complete expected artifact provenance
    artifact_paths = resolve_stacking_model_artifact_paths(dataset_name, process_payload["file"], task["classifier_name"], artifact_feature_set, artifact_context, process_payload["config"])  # Resolve the existing artifact pair paths
    return stacking_model_artifact_pair_is_valid(artifact_paths, artifact_context)  # Require synchronized metadata and model bytes


def build_feature_process_model_maps(config: dict, optimized_params: dict) -> dict:  # Rebuild estimator prototypes inside one clean spawned interpreter
    """
    Build default and optimized estimator prototype mappings.

    :param config: Runtime configuration dictionary.
    :param optimized_params: Applied optimized parameter mapping by classifier name.
    :return: Mapping keyed by hyperparameter mode boolean.
    """

    default_models = get_models(config=config)  # Rebuild default estimators so no model objects cross the process boundary
    optimized_models = {}  # Accumulate only planned optimized estimators
    for model_name, params in optimized_params.items():  # Rebuild each optimized prototype from the enabled default factory
        if model_name not in default_models:  # Ignore optimized metadata for disabled classifiers
            continue  # Move to the next optimized parameter record
        optimized_model = clone(default_models[model_name])  # Isolate optimized parameters from the default prototype
        optimized_model.set_params(**dict(params))  # Apply the exact coordinator-validated optimized parameters
        optimized_models[model_name] = optimized_model  # Store the rebuilt optimized prototype
    return {False: default_models, True: optimized_models}  # Return mode-isolated estimator prototypes


def partition_feature_process_tasks(tasks: List[dict], cache_dict: dict, process_payload: dict, model_maps: dict) -> Tuple[dict, dict]:  # Mark every task cached or pending before process startup
    """
    Partition process tasks by feature set after complete cache classification.

    :param tasks: Complete ordered task descriptor list.
    :param cache_dict: Validated production resume cache.
    :param process_payload: Small shared worker payload.
    :param model_maps: Coordinator estimator prototypes keyed by hyperparameter mode.
    :return: Tuple of cached result mapping and pending tasks partitioned by feature set.
    """

    return runtime_planning.partition_feature_process_tasks(
        tasks,
        cache_dict,
        process_payload,
        model_maps,
        feature_process_cache_result=feature_process_cache_result,
        sort_pending_feature_process_tasks_by_elapsed_time=sort_pending_feature_process_tasks_by_elapsed_time,
    )


def partition_evaluation_plan_by_cache(tasks: List[dict], cache_dict: dict, feature_mode_names: List[str], attack_types_combined: Any) -> Tuple[dict, dict]:
    """
    Partition planned evaluation tasks with the existing cache match rules.

    :param tasks: Complete ordered task descriptor list.
    :param cache_dict: Validated production resume cache.
    :param feature_mode_names: Ordered feature-set names in the active plan.
    :param attack_types_combined: Combined attack scope, or None.
    :return: Tuple of cached result mapping and pending tasks partitioned by feature set.
    """

    return runtime_planning.partition_evaluation_plan_by_cache(
        tasks,
        cache_dict,
        feature_mode_names,
        attack_types_combined,
        feature_process_cache_result=feature_process_cache_result,
    )


def create_feature_process_temp_directory(file: str, config: Optional[dict] = None) -> str:  # Create one ownership-bearing memmap directory for the current process
    """
    Create an ownership-bearing feature-process memmap directory.

    :param file: Dataset file or directory identity.
    :param config: Runtime configuration dictionary.
    :return: Absolute path to the created temporary directory.
    """

    base_directory = resolve_feature_source_spill_base_directory(file, config=config)  # Resolve the existing dataset-local array cache root
    host_identity = hashlib.sha256(platform.node().encode("utf-8")).hexdigest()[:12]  # Identify the host owning this temporary directory
    process_create_time = int(psutil.Process(os.getpid()).create_time() * 1000000)  # Pair PID with process birth time for stale-directory safety
    temp_dir = str(Path(tempfile.mkdtemp(prefix=f"FeatureSource_{host_identity}_{os.getpid()}_{process_create_time}_", dir=str(base_directory))).resolve())  # Create a collision-resistant ownership-bearing directory
    FEATURE_SOURCE_TEMP_DIRS.add(temp_dir)  # Track the exact directory for process-local final cleanup
    return temp_dir  # Return the created directory path


def persist_feature_process_array(array: Any, temp_dir: str, name: str, chunk_rows: int = 100000) -> dict:  # Persist one array to a coordinator- or worker-owned memmap
    """
    Persist one array to a temporary C-contiguous memmap.

    :param array: Source NumPy-compatible array.
    :param temp_dir: Owning temporary directory.
    :param name: Logical array name used in the backing filename.
    :param chunk_rows: Maximum rows copied per bounded write.
    :return: Small memmap descriptor containing path, shape, dtype, and order.
    """

    source = np.asarray(array)  # Normalize the source without dtype conversion
    if source.ndim not in (1, 2):  # Restrict shared resources to labels and feature matrices
        raise ValueError(f"Feature-process array {name} must be one- or two-dimensional, got {source.shape}")  # Reject unsupported array shapes
    file_path = os.path.join(temp_dir, f"{name}_{uuid.uuid4().hex}.dat")  # Build a collision-resistant backing path
    destination = np.memmap(file_path, dtype=source.dtype, mode="w+", shape=source.shape, order="C")  # Allocate the exact disk-backed representation
    try:  # Flush and close every created mapping after bounded persistence
        row_count = int(source.shape[0])  # Resolve the first-axis extent for bounded writes
        effective_chunk_rows = max(1, int(chunk_rows))  # Normalize the configured bounded write size
        for start in range(0, row_count, effective_chunk_rows):  # Copy source values in bounded row slices
            end = min(start + effective_chunk_rows, row_count)  # Resolve the current bounded slice end
            destination[start:end] = source[start:end]  # Preserve exact values, dtype, and ordering in the backing file
        destination.flush()  # Publish every backing byte before descriptor handoff
    finally:  # Close the creating mapping before another process reopens it
        close_feature_source_memmap(destination, name)  # Release the creating process's file mapping
    return {"path": file_path, "shape": list(source.shape), "dtype": str(source.dtype), "order": "C"}  # Return only small cross-process metadata


def open_feature_process_array(descriptor: dict) -> np.memmap:  # Reopen one shared memmap as a read-only array
    """
    Reopen a feature-process memmap from its small descriptor.

    :param descriptor: Memmap path, shape, dtype, and order metadata.
    :return: Read-only NumPy memmap.
    """

    return np.memmap(descriptor["path"], dtype=np.dtype(descriptor["dtype"]), mode="r", shape=tuple(descriptor["shape"]), order=descriptor.get("order", "C"))  # Reopen shared bytes without ordinary Python object sharing


def cleanup_feature_process_directory(temp_dir: Optional[str], arrays: Optional[List[Any]] = None) -> None:  # Close owned mappings before removing one exact temporary directory
    """
    Close memmaps and remove one exact feature-process temporary directory.

    :param temp_dir: Exact process-owned temporary directory path.
    :param arrays: Optional open memmaps owned by the current process.
    :return: None.
    """

    for index, array in enumerate(arrays or []):  # Release every current-process mapping before filesystem cleanup
        close_feature_source_memmap(array, f"feature_process_array_{index}")  # Close one exact mapping without affecting other processes
    gc.collect()  # Reclaim released mapping wrappers before directory removal
    if temp_dir and os.path.isdir(temp_dir):  # Remove only the exact ownership-bearing directory supplied by the caller
        shutil.rmtree(temp_dir)  # Delete backing files after every using process has exited or closed them
    if temp_dir and not os.path.exists(temp_dir):  # Clear tracking only after confirmed removal
        FEATURE_SOURCE_TEMP_DIRS.discard(str(Path(temp_dir).resolve()))  # Remove the exact process-local ownership record


def create_feature_process_shared_resources(original_df: pd.DataFrame, file: str, config: dict) -> dict:  # Split and persist original arrays once for read-only spawned-process reopening
    """Delegate to :func:`worker_lifecycle.create_feature_process_shared_resources` with the active runtime."""
    return worker_lifecycle.create_feature_process_shared_resources(
        original_df, file, config, _runtime=sys.modules[__name__],
    )


def materialize_feature_process_subset(source: np.memmap, indices: List[int], temp_dir: str, name: str, chunk_rows: int) -> np.memmap:  # Materialize selected columns directly into a worker-owned memmap
    """
    Materialize selected feature columns into a worker-owned memmap.

    :param source: Read-only full-feature source memmap.
    :param indices: Ordered selected column indices.
    :param temp_dir: Worker-owned temporary directory.
    :param name: Logical output matrix name.
    :param chunk_rows: Maximum source rows materialized per bounded slice.
    :return: Read-only worker-owned subset memmap.
    """

    output_shape = (int(source.shape[0]), len(indices))  # Resolve the exact selected matrix shape
    output_path = os.path.join(temp_dir, f"{name}_{uuid.uuid4().hex}.dat")  # Build a collision-resistant worker-owned path
    destination = np.memmap(output_path, dtype=source.dtype, mode="w+", shape=output_shape, order="C")  # Allocate the selected matrix directly on disk
    try:  # Flush and close a complete selected matrix before read-only reopening
        selected_indices = np.asarray(indices, dtype=np.intp)  # Build the small ordered column index vector once
        effective_chunk_rows = max(1, int(chunk_rows))  # Normalize bounded row materialization
        for start in range(0, output_shape[0], effective_chunk_rows):  # Select columns in bounded row slices
            end = min(start + effective_chunk_rows, output_shape[0])  # Resolve the current bounded slice end
            destination[start:end] = np.take(source[start:end], selected_indices, axis=1)  # Preserve exact feature values and order with bounded temporary memory
        destination.flush()  # Publish the complete selected matrix before reopening
    finally:  # Release the writeable creating mapping
        close_feature_source_memmap(destination, name)  # Close the worker's creating file mapping
    return np.memmap(output_path, dtype=source.dtype, mode="r", shape=output_shape, order="C")  # Reopen the completed selected matrix read-only


def prepare_feature_process_original_resources(process_payload: dict) -> dict:  # Open shared sources and prepare only this worker's feature representation
    """Delegate to :func:`worker_lifecycle.prepare_feature_process_original_resources` with the active runtime."""
    return worker_lifecycle.prepare_feature_process_original_resources(
        process_payload, _runtime=sys.modules[__name__],
    )


def cleanup_feature_process_original_resources(resources: Optional[dict]) -> None:  # Release one worker's original-data mappings and owned backing files
    """Delegate to :func:`worker_lifecycle.cleanup_feature_process_original_resources` with the active runtime."""
    return worker_lifecycle.cleanup_feature_process_original_resources(
        resources, _runtime=sys.modules[__name__],
    )


def load_feature_process_ratio_frame_data(process_payload: dict, ratio: float) -> dict:  # Load the complete synthetic candidate population into a worker-local frame
    """
    Load the complete cleaned synthetic candidate population for one augmentation ratio into a worker-local frame.

    :param process_payload: Small feature-set worker payload.
    :param ratio: Augmentation ratio required by the next combination.
    :return: Raw feature, raw label, and encoded label views plus owning DataFrame.
    """

    if process_payload["execution_mode"] == "combined_files":  # Preserve combined-files augmented source assembly semantics
        sampled_df, source_codes, row_orders = sample_combined_files_by_ratio(process_payload["augmentation_file_paths"], process_payload["original_sample_count"], ratio, config=process_payload["config"], return_provenance=True, full_population=True)  # Load every cleaned synthetic row with source-local chronology for class-proportional selection.
    else:  # Preserve separate-file augmented source loading semantics
        augmented_raw = load_augmented_dataset(process_payload["augmentation_file_paths"][0], config=process_payload["config"])  # Load the one located augmented file
        augmented_df = preprocess_dataframe(augmented_raw, remove_zero_variance=True, config=process_payload["config"]) if augmented_raw is not None else None  # Apply unchanged cleaning semantics
        if augmented_df is None:  # Reject a failed single-file augmentation load for the active required ratio
            raise RuntimeError(f"Failed to load augmented data for ratio {ratio}")  # Surface ratio-specific loading failure
        sampled_df = augmented_df  # Retain every cleaned synthetic row for class-proportional selection after the original split.
        source_codes = np.zeros(len(sampled_df), dtype=np.int64)  # Encode the single augmented file as source zero.
        row_orders = sampled_df.index.to_numpy(dtype=np.int64, copy=True)  # Preserve original cleaned-row chronology before any index reset.
    if sampled_df is None or sampled_df.empty:  # Reject an unusable deterministic ratio sample
        raise RuntimeError(f"Training augmentation ratio {ratio} produced no synthetic candidate rows")  # Surface ratio-specific synthetic sample failure.
    augmented_features = sampled_df.iloc[:, :-1].select_dtypes(include=np.number)  # Preserve the established positional target and numeric feature selection
    missing_features = [feature for feature in process_payload["input_feature_names"] if feature not in augmented_features.columns]  # Identify incompatible augmented schemas
    if missing_features:  # Reject augmented data missing any original model input feature
        raise ValueError(f"Synthetic training data is missing original feature columns: {missing_features}")  # Preserve the established schema failure.
    X_raw = augmented_features[process_payload["input_feature_names"]].to_numpy(copy=False)  # Preserve exact original feature order without an unnecessary copy
    y_raw = sampled_df.iloc[:, -1].to_numpy(copy=False)  # Preserve exact sampled target values without an unnecessary copy
    frame_data = {"ratio": ratio, "sampled_df": sampled_df, "augmented_features": augmented_features, "X_raw": X_raw, "y_raw": y_raw, "source_codes": source_codes, "row_orders": row_orders}  # Retain aligned features, labels, and source-local row provenance
    if process_payload.get("label_classes") is not None:  # Encode only when the original-training class identity is available.
        frame_data["y_encoded"] = encode_known_synthetic_labels(y_raw, process_payload["label_classes"])  # Encode candidates with original-training classes and mark unusable labels.
    return frame_data  # Return the complete aligned synthetic candidate frame


def load_shared_feature_process_ratio_data(process_payload: dict, ratio: float) -> dict:  # Lazily create or reopen one coordinator-owned augmentation ratio memmap pair
    """Delegate to :func:`worker_lifecycle.load_shared_feature_process_ratio_data` with the active runtime."""
    return worker_lifecycle.load_shared_feature_process_ratio_data(
        process_payload, ratio, _runtime=sys.modules[__name__],
    )


def load_feature_process_ratio_data(process_payload: dict, ratio: float) -> dict:  # Load only one required augmentation ratio through shared or local resources
    """
    Load one required augmentation ratio for a feature-set worker.

    :param process_payload: Small feature-set worker payload.
    :param ratio: Augmentation ratio required by the next combination.
    :return: Ratio-specific feature and label resources.
    """

    if process_payload.get("augmentation_shared_directory"):  # Reuse one coordinator-owned ratio pair across persistent feature processes
        return load_shared_feature_process_ratio_data(process_payload, ratio)  # Avoid complete augmented-source duplication between workers
    return load_feature_process_ratio_frame_data(process_payload, ratio)  # Preserve local loading for focused and sequential-compatible callers


def cleanup_feature_process_ratio_data(ratio_data: Optional[dict]) -> None:  # Release one worker's current augmentation ratio resources
    """Delegate to :func:`worker_lifecycle.cleanup_feature_process_ratio_data` with the active runtime."""
    return worker_lifecycle.cleanup_feature_process_ratio_data(
        ratio_data, _runtime=sys.modules[__name__],
    )


def build_feature_process_augmented_training_data(task: dict, process_payload: dict, resources: dict, ratio_data: dict) -> dict:
    """Materialize one feature-worker augmented training partition without modifying original test data.

    :param task: Active train-augmentation task descriptor.
    :param process_payload: Shared worker configuration and feature metadata.
    :param resources: Original split feature resources for one feature worker.
    :param ratio_data: Synthetic source features and encoded labels for one ratio.
    :return: Worker-owned training arrays, LSTM metadata, and cleanup directory.
    """

    selected_positions = select_synthetic_training_indices(ratio_data["y_encoded"], resources["y_train"], float(task["augmentation_ratio"]), config=process_payload["config"], class_labels=process_payload["label_classes"])  # Select class-proportional synthetic rows from original train class counts.
    train_rows = int(resources["X_train"].shape[0])  # Preserve original training row count.
    synthetic_rows = int(len(selected_positions))  # Record selected synthetic training row count.
    feature_count = int(resources["X_train"].shape[1])  # Preserve active feature representation width.
    temp_dir = create_feature_process_temp_directory(process_payload["file"], config=process_payload["config"])  # Create worker-owned backing for combined training arrays.
    X_path = os.path.join(temp_dir, "X_train_augmented.dat")  # Resolve worker-owned combined feature backing path.
    y_path = os.path.join(temp_dir, "y_train_augmented.dat")  # Resolve worker-owned combined label backing path.
    X_output = np.memmap(X_path, dtype=resources["X_train"].dtype, mode="w+", shape=(train_rows + synthetic_rows, feature_count), order="C")  # Allocate disk-backed combined training features.
    y_output = np.memmap(y_path, dtype=resources["y_train"].dtype, mode="w+", shape=(train_rows + synthetic_rows,), order="C")  # Allocate disk-backed combined training labels.
    chunk_rows = max(1, int(process_payload["config"].get("stacking", {}).get("memory_management", {}).get("process_memmap_chunk_rows", 100000)))  # Preserve configured bounded copy size.
    try:  # Release partial mappings and backing on any materialization failure.
        for start in range(0, train_rows, chunk_rows):  # Copy original train rows in bounded slices.
            end = min(start + chunk_rows, train_rows)  # Resolve bounded original slice end.
            X_output[start:end] = resources["X_train"][start:end]  # Preserve original feature values and ordering.
            y_output[start:end] = resources["y_train"][start:end]  # Preserve original training labels.
        model_indices = process_payload["feature_metadata"].get("indices")  # Resolve selected original columns when feature mode is not full or PCA.
        for output_start in range(0, synthetic_rows, chunk_rows):  # Transform selected synthetic rows in bounded slices.
            output_end = min(output_start + chunk_rows, synthetic_rows)  # Resolve bounded synthetic slice end.
            positions = selected_positions[output_start:output_end]  # Resolve current synthetic source positions.
            scaled = np.asarray(resources["scaler"].transform(ratio_data["X_raw"][positions]))  # Apply scaler fitted only on original training data.
            if resources["transformer"] is not None:  # Apply PCA fitted only from permitted training data.
                transformed = np.asarray(resources["transformer"].transform(scaled))  # Preserve active PCA feature schema.
            elif model_indices is None:  # Reuse all scaled columns for full features.
                transformed = scaled  # Avoid unnecessary feature copy.
            else:  # Select exact configured feature columns after scaling.
                transformed = scaled[:, model_indices]  # Preserve active selected-feature schema.
            X_output[train_rows + output_start:train_rows + output_end] = transformed  # Persist bounded synthetic training features.
            y_output[train_rows + output_start:train_rows + output_end] = ratio_data["y_encoded"][positions]  # Persist aligned synthetic labels.
            del scaled, transformed  # Release bounded transformation arrays before next slice.
        X_output.flush()  # Publish complete combined training features before fitting.
        y_output.flush()  # Publish complete combined training labels before fitting.
        train_metadata = None  # Preserve LSTM provenance only when classifier needs sequences.
        if is_lstm_classifier_name(task["classifier_name"]):  # Build source-local chronological metadata for augmented LSTM training.
            source_values = np.asarray(ratio_data.get("source_codes", np.zeros(synthetic_rows, dtype=np.int64)))[selected_positions]  # Preserve synthetic source boundaries.
            order_values = np.asarray(ratio_data.get("row_orders", np.arange(len(ratio_data["y_encoded"]), dtype=np.int64)))[selected_positions]  # Preserve synthetic source chronology.
            synthetic_metadata = pd.DataFrame({"source_file": [f"synthetic_{value}" for value in source_values], "row_order": order_values})  # Prevent windows crossing original and synthetic sources.
            train_metadata = pd.concat((resources["train_row_metadata"], synthetic_metadata), ignore_index=True)  # Align LSTM metadata with combined training rows.
        return {"X_train": X_output, "y_train": y_output, "train_metadata": train_metadata, "temp_dir": temp_dir, "synthetic_rows": synthetic_rows}  # Return worker-owned combined training resources.
    except Exception:  # Remove partial worker-owned mappings before propagating failure.
        cleanup_feature_process_directory(temp_dir, arrays=[X_output, y_output])  # Release exact partial augmented training backing.
        raise  # Preserve materialization failure.


def cleanup_feature_process_augmented_training_data(training_data: Optional[dict]) -> None:
    """Release one worker-owned augmented training partition.

    :param training_data: Combined training resources returned by augmentation materialization.
    :return: None.
    """

    if not training_data:  # Treat absent materialization as an idempotent cleanup.
        return  # Avoid filesystem work when no augmented data exists.
    arrays = [training_data.get("X_train"), training_data.get("y_train")]  # Collect only worker-owned mappings.
    temp_dir = training_data.get("temp_dir")  # Resolve exact worker-owned directory.
    training_data.clear()  # Drop metadata and mappings before directory deletion.
    cleanup_feature_process_directory(temp_dir, arrays=arrays)  # Close mappings and delete exact augmented backing.


def create_feature_process_status(process_context: Any, tasks: List[dict], pending_by_feature: dict) -> dict:  # Create synchronized global and feature-local runtime counters
    """
    Create process-safe status counters from one authoritative task plan.

    :param process_context: Multiprocessing context used to create workers.
    :param tasks: Complete ordered task descriptors from the evaluation plan.
    :param pending_by_feature: Cache-filtered task queues by feature set.
    :return: Shared status mapping with one lock and compact counter arrays.
    """

    return worker_status.create_feature_process_status(process_context, tasks, pending_by_feature)


def read_feature_process_status(status_state: dict) -> dict:  # Read one consistent global and feature-local status snapshot
    """
    Read synchronized feature-process status counters.

    :param status_state: Shared status mapping created by create_feature_process_status.
    :return: Plain dictionary containing consistent global and feature-local counters.
    """

    return worker_status.read_feature_process_status(
        status_state,
        FEATURE_PROCESS_STATUS_INDEX=FEATURE_PROCESS_STATUS_INDEX,
    )


def transition_feature_process_status(status_state: dict, task: dict, event: str) -> dict:  # Apply one atomic task lifecycle transition
    """
    Apply one process-safe task status transition.

    :param status_state: Shared status mapping created by create_feature_process_status.
    :param task: Current feature-process task descriptor.
    :param event: One of started, cached, computed, failed, skipped, or skipped_running.
    :return: Status snapshot after the transition.
    """

    return worker_status.transition_feature_process_status(
        status_state,
        task,
        event,
        FEATURE_PROCESS_STATUS_INDEX=FEATURE_PROCESS_STATUS_INDEX,
        read_feature_process_status=read_feature_process_status,
    )


def reconcile_feature_process_status_after_failure(status_state: dict, failing_feature: Optional[str]) -> dict:  # Reconcile interrupted running tasks after every worker exits
    """
    Reconcile running counters after a worker failure and sibling termination.

    :param status_state: Shared status mapping created by create_feature_process_status.
    :param failing_feature: Feature set whose worker failed, when known.
    :return: Reconciled status snapshot.
    """

    return worker_status.reconcile_feature_process_status_after_failure(
        status_state,
        failing_feature,
        FEATURE_PROCESS_STATUS_INDEX=FEATURE_PROCESS_STATUS_INDEX,
        read_feature_process_status=read_feature_process_status,
    )


def format_feature_process_progress(task: dict, status_state: dict, pid: Optional[int] = None) -> str:  # Format one durable process-safe combination progress prefix
    """
    Format one persistent feature-set combination progress prefix.

    :param task: Small feature-process task descriptor.
    :param status_state: Shared process-safe global and feature-local counters.
    :param pid: Optional process identity using the current PID when omitted.
    :return: Durable feature-local, global, completed, and PID progress prefix.
    """

    return worker_status.format_feature_process_progress(
        task,
        status_state,
        pid,
        os=os,
        read_feature_process_status=read_feature_process_status,
    )


def initialize_feature_process_logger(config: dict) -> None:  # Initialize one spawned worker logger in append-only process-safe mode
    """
    Initialize logging and global configuration inside one spawned worker.

    :param config: Runtime configuration dictionary.
    :return: None.
    """

    global CONFIG, logger  # Assign process-local runtime globals used by existing evaluation functions
    CONFIG = config  # Store the small spawned configuration snapshot
    logs_dir = config.get("paths", {}).get("logs_dir", "./Logs")  # Resolve the existing stacking log directory
    log_path = runtime_logging.prepare_log_path(logs_dir, Path(__file__).stem, os)
    logger = Logger(str(log_path), clean=False, timestamp_timezone=SAO_PAULO_TIMEZONE_NAME)  # Open timestamped append mode so no child can truncate coordinator logs
    runtime_logging.redirect_streams(logger, sys)


def configure_feature_process_parent_death(coordinator_pid: int) -> None:  # Terminate Linux feature workers when their coordinator exits
    """
    Configure one Linux feature worker to terminate when its coordinator exits.

    :param coordinator_pid: Expected coordinator process identifier.
    :return: None.
    """

    if sys.platform != "linux":  # Preserve existing spawn behavior on platforms without Linux prctl
        return  # Leave non-Linux lifecycle ownership with the coordinator
    libc = ctypes.CDLL(None, use_errno=True)  # Load the current process C runtime without another dependency
    prctl = libc.prctl  # Resolve the Linux process-control function
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]  # Declare the fixed Linux prctl argument layout
    prctl.restype = ctypes.c_int  # Declare the integer Linux prctl result
    if prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # Arm PR_SET_PDEATHSIG before opening shared files or locks
        error_number = ctypes.get_errno()  # Read the preserved C error number immediately
        raise OSError(error_number, os.strerror(error_number))  # Surface parent-death setup failure to the coordinator
    if os.getppid() != int(coordinator_pid):  # Detect coordinator death during spawn before prctl became active
        raise RuntimeError(f"Feature worker coordinator exited before startup: {coordinator_pid}")  # Prevent an already orphaned worker from entering the task queue


def log_feature_process_combination(task: dict, status_state: dict, message: str) -> None:  # Emit one complete combination lifecycle record
    """
    Emit one feature-process combination lifecycle record.

    :param task: Small feature-process task descriptor.
    :param status_state: Shared process-safe global and feature-local counters.
    :param message: Lifecycle message appended to combination metadata.
    :return: None.
    """

    noisy_messages = {"Final cache verification started", "Original memmap data loading started", "Original memmap data loading completed", "Fit started", "Augmentation ratio data loading started"}  # Define preparation-only records hidden from normal output.
    if message in noisy_messages or str(message).startswith("Augmentation ratio data loading completed"):  # Suppress preparation chatter without changing task state.
        return  # Keep normal output focused on active ETA, completion, cache, and failure records.
    ratio_label = "None" if task["augmentation_ratio"] is None else f"{float(task['augmentation_ratio']):.2f}"  # Format the active augmentation ratio
    hp_label = "Optimized Hyperparameters" if task["hyperparameters_enabled"] else "Default Hyperparameters"  # Resolve the active hyperparameter mode
    testing_label = "Original held-out"  # Preserve held-out original testing semantics for every experiment.
    prefix = format_feature_process_progress(task, status_state)  # Build complete dynamic status and process identity
    print(f"{prefix} Run={task['experiment_run']} | Feature Set={task['feature_set']} | Classifier={task['classifier_name']} | Hyperparameters={hp_label} | Testing={testing_label} | Training Augmentation Ratio={ratio_label} | {message}")  # Write one complete durable process record
    sys.stdout.flush()  # Flush every lifecycle record for detached SSH observability


def evaluate_feature_process_original_task(task: dict, process_payload: dict, resources: dict, model_prototype: Any, cache_dict: dict, status_state: dict, status_queue: Any) -> Tuple[dict, Any, Any, Any]:  # Fit, persist, and retain exact labels until coordinator new-best decision.
    """Delegate to :func:`classifier_execution.evaluate_feature_process_original_task` with the active runtime."""
    return classifier_execution.evaluate_feature_process_original_task(
        task, process_payload, resources, model_prototype, cache_dict, status_state, status_queue,
        _runtime=sys.modules[__name__],
    )


def evaluate_feature_process_augmented_training_task(task: dict, process_payload: dict, resources: dict, ratio_data: dict, model_prototype: Any, cache_dict: dict, status_state: dict, status_queue: Any) -> Tuple[dict, Any, Any, Any]:
    """Delegate to :func:`classifier_execution.evaluate_feature_process_augmented_training_task` with the active runtime."""
    return classifier_execution.evaluate_feature_process_augmented_training_task(
        task, process_payload, resources, ratio_data, model_prototype, cache_dict, status_state,
        status_queue, _runtime=sys.modules[__name__],
    )


def ensure_feature_process_original_model_artifact(task: dict, process_payload: dict, model_prototype: Any, status_state: dict, status_queue: Any) -> None:
    """Rebuild only a missing original-trained model for augmented inference; never rewrite cached metrics."""

    original_task = dict(task)  # Reuse the exact original-training identity, not augmented testing ratio metadata.
    original_task["augmentation_ratio"] = None  # An augmented test must not change the original model's provenance.
    artifact_feature_set = f"{task['feature_set']} - {'Optimized Hyperparameters' if task['hyperparameters_enabled'] else 'Default Hyperparameters'}"  # Use the original export slot.
    dataset_name = build_filename_safe_dataset_identity(resolve_canonical_dataset_identity(str(process_payload["file"]), True)) if process_payload["execution_mode"] == "combined_files" else os.path.basename(os.path.dirname(process_payload["file"]))  # Match the ordinary original-data export directory.
    artifact_context = build_feature_process_artifact_context(original_task, process_payload, model_prototype)  # Preserve original-run, feature, and hyperparameter identity.
    artifact_paths = resolve_stacking_model_artifact_paths(dataset_name, process_payload["file"], task["classifier_name"], artifact_feature_set, artifact_context, process_payload["config"])  # Resolve canonical model paths.
    with acquire_stacking_artifact_lock(artifact_paths["lock_path"] + ".rebuild.lock", exclusive=True):  # Prevent multiple ratio workers from retraining the same model concurrently.
        existing_bundle, rejection_reason = load_existing_model_if_available(task["classifier_name"], process_payload["file"], dataset_name, artifact_feature_set, artifact_context, config=process_payload["config"])  # Verify the entire loaded model and preprocessing, not only artifact metadata.
        if existing_bundle is not None:  # Reuse only a fully compatible original-trained model.
            del existing_bundle  # Release the temporary validation bundle before returning.
            return  # Avoid retraining when prediction can safely reuse the saved classifier.
        if feature_process_runtime_skip_requested(task, process_payload):  # Honor cancellation before starting expensive reconstruction.
            raise RuntimeSkipRequested(f"Runtime skip requested before model reconstruction for {task['classifier_name']}")
        log_feature_process_combination(task, status_state, f"Original model artifact rejected ({rejection_reason}); retraining on original data without changing cached results")  # Report why original model reconstruction is required.
        resources = prepare_feature_process_original_resources(process_payload)  # Reuse coordinator-owned original train/test memmaps and exact fitted preprocessing.
        try:
            model = clone(model_prototype)  # Never mutate the model prototype shared with other experiments.
            X_train, y_train = resources["X_train"], resources["y_train"]  # Use only the original training partition.
            if is_lstm_classifier_name(task["classifier_name"]):  # Preserve original source-local chronological sequence preparation.
                X_train, y_train, _, _, _ = prepare_lstm_sequence_evaluation_inputs(model, resources["X_train"], resources["y_train"], resources["X_test"], resources["y_test"], resources.get("train_row_metadata"), resources.get("test_row_metadata"))
            cancellation_checker = lambda: feature_process_runtime_skip_requested(task, process_payload)  # Reuse the existing safe training cancellation boundaries.
            log_training_phase(artifact_feature_set, task["classifier_name"], "Artifact reconstruction", "Started", task["hyperparameters_enabled"], None)  # Report a fit without counting a second original experiment.
            fit_classifier_with_progress(model, X_train, y_train, artifact_feature_set, task["classifier_name"], config=process_payload["config"], hyperparameters_enabled=task["hyperparameters_enabled"], augmentation_ratio=None, cancellation_checker=cancellation_checker, local_combination_index=task.get("feature_local_position"), local_combination_total=task.get("feature_local_total"), active_workers_callback=lambda: format_active_workers_suffix(**build_feature_process_active_worker_status(status_state, process_payload)), eta_callback=lambda eta_label, eta_seconds: publish_feature_process_training_eta_event(task, process_payload, status_queue, eta_label, eta_seconds, status_state))  # Forward the first factual reconstruction-training ETA through the coordinator.
            if cancellation_checker():  # Avoid publishing artifacts after an active skip.
                raise RuntimeSkipRequested(f"Runtime skip requested after model reconstruction for {task['classifier_name']}")
            exported_path = export_model_and_scaler(model, resources["scaler"], dataset_name, task["classifier_name"], feature_set=artifact_feature_set, dataset_csv_path=process_payload["file"], config=process_payload["config"], artifact_context=artifact_context, label_encoder=resources["label_encoder"], transformer=resources["transformer"], force_replace_incompatible=True)  # Replace a fully rejected artifact while preserving all historical result CSVs.
            rebuilt_bundle, rebuilt_rejection = load_existing_model_if_available(task["classifier_name"], process_payload["file"], dataset_name, artifact_feature_set, artifact_context, config=process_payload["config"]) if exported_path else (None, "model export failed")  # Verify that the saved model is genuinely loadable and compatible for augmented inference.
            if rebuilt_bundle is None:  # Do not evaluate with an unverified or incompatible newly trained model.
                raise RuntimeError(f"Reconstructed model artifact failed verification for {task['feature_set']} - {task['classifier_name']}: {rebuilt_rejection}")
            del rebuilt_bundle  # Release the verification model before opening augmentation data.
            log_training_phase(artifact_feature_set, task["classifier_name"], "Artifact reconstruction", "Completed", task["hyperparameters_enabled"], None)  # Report successful reconstruction separately from result recovery.
            log_feature_process_combination(task, status_state, "Original model artifact reconstruction completed; historical cached metrics preserved")  # Explain the independent recovery outcome.
        finally:
            cleanup_feature_process_original_resources(resources)  # Always release temporary feature memmaps, even on failed fitting.
            gc.collect()  # Release trained model memory before augmented model loading.


def predict_feature_process_augmented_lstm(task: dict, process_payload: dict, ratio_data: dict, artifact_bundle: dict, y_encoded: np.ndarray, prediction_rows: int, model_feature_indices: Optional[List[int]]) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Predict source-local chronological augmented windows in bounded batches.

    :param task: Active LSTM combination and runtime cancellation identity.
    :param process_payload: Runtime configuration and original source metadata.
    :param ratio_data: Row-aligned augmented features, labels, file IDs, and original row orders.
    :param artifact_bundle: Validated original-trained model, scaler, and feature transformer.
    :param y_encoded: Encoded augmented labels aligned with ratio rows.
    :param prediction_rows: Maximum transformed source rows retained in a single batch.
    :param model_feature_indices: Ordered selected feature indices, or None for full/PCA features.
    :return: Sequence-aligned labels, predictions, preprocessing seconds, and prediction seconds.
    """

    if "source_codes" not in ratio_data or "row_orders" not in ratio_data:  # Refuse unproven source group identity.
        raise LSTMSequenceMetadataError("Augmented LSTM requires source_codes and row_orders aligned with sampled feature rows")
    source_codes = np.asarray(ratio_data["source_codes"], dtype=np.int64)  # Read compact source identity vector.
    row_orders = np.asarray(ratio_data["row_orders"], dtype=np.int64)  # Read original cleaned-row chronology.
    if len(source_codes) != len(y_encoded) or len(row_orders) != len(y_encoded):  # Reject mismatched sidecar metadata.
        raise LSTMSequenceMetadataError("Augmented LSTM source provenance is not row-aligned")
    params = artifact_bundle["model"].get_params(deep=False)  # Match the fitted LSTM's sequence parameters.
    sequence_length = int(params.get("sequence_length", 8))  # Read trained window width.
    sequence_stride = int(params.get("sequence_stride", 1))  # Read trained sliding stride.
    minimum_group_length = int(params.get("minimum_group_length", sequence_length))  # Preserve fitted group policy.
    label_strategy = str(params.get("label_strategy", "final_timestep"))  # Preserve fitted label alignment.
    mixed_policy = str(params.get("mixed_label_window_policy", "keep"))  # Preserve mixed-label handling.
    if prediction_rows < sequence_length:  # Always fit at least one complete window per batch.
        prediction_rows = sequence_length  # Bound only by the configured row cap and minimum sequence width.
    labels_parts = []  # Accumulate only compact sequence labels.
    prediction_parts = []  # Accumulate only compact sequence predictions.
    preprocessing_seconds = 0.0  # Account for sequence-aware feature transformation.
    prediction_seconds = 0.0  # Account for LSTM inference without training time.
    for source_code in np.unique(source_codes):  # Never form windows spanning distinct augmented files.
        positions = np.flatnonzero(source_codes == source_code)  # Select sampled rows from this exact source.
        positions = positions[np.argsort(row_orders[positions], kind="mergesort")]  # Restore original sampled source chronology.
        if len(positions) < max(sequence_length, minimum_group_length):  # Match the sequence builder's group threshold.
            continue  # Exclude groups too short to support a verified window.
        total_windows = (len(positions) - sequence_length) // sequence_stride + 1  # Compute exact source-local sliding-window count.
        windows_per_batch = max(1, (prediction_rows - sequence_length) // sequence_stride + 1)  # Bound each batch's transformed rows.
        for window_offset in range(0, total_windows, windows_per_batch):  # Anchor all batches to the source's stride origin.
            if feature_process_runtime_skip_requested(task, process_payload):  # Honor active worker cancellation.
                raise RuntimeSkipRequested("Runtime skip requested during augmented LSTM sequence inference")
            count = min(windows_per_batch, total_windows - window_offset)  # Resolve current sequence count.
            first_row = window_offset * sequence_stride  # Include the required overlap with earlier batches.
            last_row = first_row + (count - 1) * sequence_stride + sequence_length  # Include the final complete window.
            batch_positions = positions[first_row:last_row]  # Never create cross-file sequences.
            preprocessing_started = time.perf_counter()  # Time scaling, projection, and sequence assembly.
            scaled = np.asarray(artifact_bundle["scaler"].transform(ratio_data["X_raw"][batch_positions]))  # Scale bounded sampled rows.
            if artifact_bundle["transformer"] is not None:  # Apply the fitted PCA projection when present.
                transformed = np.asarray(artifact_bundle["transformer"].transform(scaled))  # Preserve the trained model's projected schema.
            elif model_feature_indices is None:  # Full Features uses all original scaled columns.
                transformed = scaled  # Avoid an unnecessary feature copy.
            else:  # GA/RFE/Extra Trees use exactly the fitted feature order.
                transformed = scaled[:, model_feature_indices]  # Select features after scaling.
            metadata = pd.DataFrame({"source_file": np.full(len(batch_positions), int(source_code), dtype=np.int64), "row_order": row_orders[batch_positions]})  # Preserve source and chronology per sampled row.
            windows, expected, _ = build_lstm_sequence_windows(transformed, y_encoded[batch_positions], metadata, sequence_length, sequence_stride, sequence_length, label_strategy, mixed_policy)  # Reuse the trained sequence policy.
            preprocessing_seconds += time.perf_counter() - preprocessing_started  # Record preprocessing runtime.
            prediction_started = time.perf_counter()  # Time only model prediction.
            predicted = np.asarray(artifact_bundle["model"].predict(windows), dtype=np.int64).reshape(-1)  # Predict verified three-dimensional inputs.
            prediction_seconds += time.perf_counter() - prediction_started  # Accumulate prediction time.
            if len(predicted) != len(expected):  # Never persist misaligned metrics.
                raise LSTMSequenceMetadataError("Augmented LSTM prediction count differs from sequence label count")
            labels_parts.append(np.asarray(expected, dtype=np.int64))  # Retain only sequence-aligned target labels.
            prediction_parts.append(predicted)  # Retain only sequence-aligned predictions.
            del scaled, transformed, metadata, windows  # Release large batch allocations promptly.
    if not labels_parts:  # Explicitly refuse absent windows rather than fabricate zero-row results.
        raise LSTMSequenceMetadataError("Augmented LSTM produced no valid source-local sequences")
    return np.concatenate(labels_parts), np.concatenate(prediction_parts), preprocessing_seconds, prediction_seconds  # Return only sequence-level evidence.


def evaluate_feature_process_augmented_task(task: dict, process_payload: dict, ratio_data: dict, model_prototype: Any, cache_dict: dict, status_state: dict) -> Tuple[dict, Any, Any, Any]:  # Evaluate, persist, and retain exact labels until coordinator new-best decision.
    """Delegate to :func:`classifier_execution.evaluate_feature_process_augmented_task` with the active runtime."""
    return classifier_execution.evaluate_feature_process_augmented_task(
        task, process_payload, ratio_data, model_prototype, cache_dict, status_state,
        _runtime=sys.modules[__name__],
    )


def reload_feature_process_task_cache(task: dict, process_payload: dict, model_prototype: Any) -> Tuple[Optional[dict], dict]:  # Perform final cache validation immediately before data loading or fitting
    """
    Reload and validate one process task immediately before computation.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param model_prototype: Unfitted estimator prototype for optional artifact validation.
    :return: Tuple of compatible cached result or None and the freshly loaded cache mapping.
    """

    latest_cache = load_cache_results(process_payload["cache_ref_file"], config=process_payload["config"], notify_discovery=False)  # Reload through the process-safe production recovery path
    cached_result = feature_process_cache_result(task, latest_cache, process_payload["attack_types_combined"])  # Require exact shape and feature identity after concurrent updates
    return cached_result, latest_cache  # Return the final cache decision and current cache snapshot


def acquire_feature_process_combination_lock(task: dict, process_payload: dict) -> Any:  # Serialize one complete combination across independent coordinators
    """
    Acquire one process-safe lock for a complete feature-set combination.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :return: Open lock file that releases the lock when closed.
    """

    cache_path = get_cache_file_path(process_payload["cache_ref_file"], config=process_payload["config"])  # Resolve the authoritative cache destination beside synchronization artifacts
    resume_identity = build_resume_cache_key(task["execution_mode"], task["data_source_label"], task["experiment_mode"], task["augmentation_ratio"], process_payload["attack_types_combined"], task["feature_set"], task["classifier_name"], task["hyperparameters_enabled"])  # Build the unchanged complete combination identity
    identity_digest = hashlib.sha256(json.dumps(resume_identity, sort_keys=True, default=str).encode("utf-8")).hexdigest()  # Derive a stable small lock filename without task data
    lock_directory = os.path.join(os.path.dirname(cache_path), ".combination_locks")  # Isolate persistent synchronization files from cache result artifacts
    lock_path = os.path.join(lock_directory, f"{identity_digest}.lock")  # Resolve one lock shared by independent top-level coordinators
    return acquire_stacking_artifact_lock(lock_path, exclusive=True)  # Hold the combination reservation through final cache verification and durable persistence


def publish_feature_process_result_event(task: dict, process_payload: dict, result_entry: dict, event: str, status_queue: Any) -> None:  # Publish one persisted result without blocking feature-queue progress
    """
    Publish one small terminal result event for coordinator-owned notification handling.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the active feature-set identity.
    :param result_entry: Persisted result row for this terminal event.
    :param event: Computed or cached terminal event.
    :param status_queue: Multiprocessing lifecycle queue.
    :return: None.
    """

    notification_result = build_feature_process_notification_result(result_entry)  # Copy only scalar persisted fields needed by Telegram
    comparison_suffix = format_metric_comparison_suffix(resolve_result_metric_float(result_entry, "weighted_f1_score"), result_entry.get("elapsed_time_s"), ACTIVE_METRIC_COMPARISON_BASELINES)  # Resolve exact persisted baselines without changing them.
    if comparison_suffix:  # Report the same verified baseline differences in the local log and Telegram.
        print(f"[METRIC COMPARISON] Feature Set: {task['feature_set']} | Classifier: {task['classifier_name']} | Run: {task['experiment_run']} | Training Augmentation Ratio: {task['augmentation_ratio']}{comparison_suffix}")  # Emit persisted weighted-F1 and elapsed-time differences for the matching configuration.
    status_queue.put({"status": "progress", "feature_set": process_payload["feature_set"], "global_id": task["global_id"], "event": event, "notification_result": notification_result, "comparison_suffix": comparison_suffix, "pid": os.getpid()})  # Publish completion only after persistence and terminal status transition


def build_feature_process_task_status_fields(task: Optional[dict]) -> dict:  # Copy authoritative task fields for lifecycle events.
    """
    Copy authoritative task fields for lifecycle events.

    :param task: Small feature-process task descriptor.
    :return: Small scalar combination metadata mapping.
    """

    if not isinstance(task, dict):  # Reject missing task metadata.
        return {}  # Return no copied fields.
    return {"classifier_name": task.get("classifier_name"), "hyperparameters_enabled": task.get("hyperparameters_enabled"), "augmentation_ratio": task.get("augmentation_ratio"), "experiment_run": task.get("experiment_run"), "feature_local_position": task.get("feature_local_position"), "feature_local_total": task.get("feature_local_total"), "canonical_total": task.get("canonical_total"), "total_combinations": task.get("total_combinations"), "previous_run_duration_label": task.get("previous_run_duration_label", "unavailable"), "eta_pending_run_experiments_label": task.get("eta_pending_run_experiments_label", "unavailable")}  # Return only scalar active-combination fields.


def sanitize_process_title_fragment(value: Any) -> str:  # Normalize one process-title suffix fragment.
    """
    Normalize one process-title suffix fragment.

    :param value: Raw fragment candidate.
    :return: Compact process-title-safe fragment.
    """

    compact_value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()).strip("_")  # Keep only process-title-safe characters and collapse separators.
    return compact_value[:48]  # Keep suffix fragments short enough for htop readability.


def build_feature_worker_process_name(runtime_process_name: Optional[str], feature_set: Any, worker_index: Any) -> Optional[str]:  # Build one stable idle feature-worker process title.
    """
    Build one stable idle feature-worker process title.

    :param runtime_process_name: Top-level runtime process title selected by CLI or config.
    :param feature_set: Worker-owned feature-set identity.
    :param worker_index: Worker slot number for the owned feature set.
    :return: Stable worker process title or None when no runtime title was configured.
    """

    return worker_status.build_feature_worker_process_name(
        runtime_process_name,
        feature_set,
        worker_index,
        sanitize_process_title_fragment=sanitize_process_title_fragment,
    )


def build_feature_task_process_name(runtime_process_name: Optional[str], task: Optional[dict]) -> Optional[str]:  # Build one active-combination process title for htop.
    """
    Build one active-combination process title for htop.

    :param runtime_process_name: Top-level runtime process title selected by CLI or config.
    :param task: Small active combination descriptor.
    :return: Active-combination process title or the base title when task metadata is unavailable.
    """

    return worker_status.build_feature_task_process_name(
        runtime_process_name,
        task,
        sanitize_process_title_fragment=sanitize_process_title_fragment,
    )


def build_feature_process_active_worker_status(status_state: dict, process_payload: dict) -> dict:
    """Build live active-worker count fields for training notifications."""

    snapshot = read_feature_process_status(status_state)
    runnable_workers = sum(1 for feature_name in process_payload.get("feature_mode_names", []) if snapshot["features"].get(feature_name, {}).get("pending", 0) or snapshot["features"].get(feature_name, {}).get("running", 0))
    return {"active_workers": snapshot["global"]["running"], "runnable_workers": runnable_workers}


def publish_feature_process_training_start_event(task: dict, process_payload: dict, status_queue: Any, status_state: dict) -> None:
    """
    Publish one classifier training-start event before expensive fitting begins.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the active feature-set identity.
    :param status_queue: Multiprocessing lifecycle queue.
    :return: None.
    """

    task["eta_pending_run_experiments_label"] = resolve_eta_pending_run_experiments_label(process_payload.get("eta_pending_run_experiments_state"))  # Capture pending-run estimate while current task remains pending.
    status_queue.put({"status": "training_start", "feature_set": process_payload["feature_set"], "global_id": task["global_id"], "event": "training_start", "initial_eta": "unavailable", "pid": os.getpid(), "worker_resource_snapshot": worker_instant_snapshot(), **build_feature_process_task_status_fields(task), **build_feature_process_active_worker_status(status_state, process_payload)})  # Publish factual start metadata after final cache miss and before data loading or fit.


def publish_feature_process_training_eta_event(task: dict, process_payload: dict, status_queue: Any, eta_label: str, eta_seconds: Optional[float], status_state: dict) -> None:  # Publish one classifier training-ETA event
    """
    Publish one classifier training-ETA event after the progress reporter emits ETA.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the active feature-set identity.
    :param status_queue: Multiprocessing lifecycle queue.
    :param eta_label: Factual ETA label emitted by the training progress reporter.
    :return: None.
    """

    status_queue.put({"status": "training_eta", "feature_set": process_payload["feature_set"], "global_id": task["global_id"], "event": "training_eta", "eta": eta_label, "estimated_finish_time": format_estimated_finish_time_suffix(eta_seconds), "pid": os.getpid(), "worker_resource_snapshot": worker_instant_snapshot(), **build_feature_process_task_status_fields(task), **build_feature_process_active_worker_status(status_state, process_payload)})  # Publish factual ETA metadata after local progress logging emits it.


def await_feature_process_notification_acknowledgement(task: dict, process_payload: dict) -> None:
    """
    Wait for coordinator notification handling before classifier fit begins.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the acknowledgement value.
    :return: None.
    """

    acknowledgement = process_payload.get("notification_acknowledgement")  # Resolve shared coordinator acknowledgement when present.
    if acknowledgement is None:  # Preserve focused tests and alternate process targets without acknowledgement wiring.
        return  # Continue without blocking outside production coordinator ownership.
    while int(acknowledgement.value) < int(task["global_id"]):  # Wait until coordinator handles this start event.
        time.sleep(0.01)  # Poll tiny shared state without extra threads or dependencies.


def await_feature_process_new_best_decision(task: dict, process_payload: dict) -> bool:  # Wait for coordinator's authoritative strict-F1 comparison outcome.
    """
    Wait for the coordinator new-best decision for one persisted worker result.

    :param task: Authoritative feature-process task descriptor.
    :param process_payload: Small worker payload containing the shared decision value.
    :return: True when this task established a new best result.
    """

    decision = process_payload.get("new_best_decision")  # Resolve shared signed decision value when production wiring supplies it.
    if decision is None:  # Preserve focused tests and alternate process targets without coordinator decision wiring.
        return False  # Skip artifact publication when no authoritative comparison outcome exists.
    global_id = int(task["global_id"])  # Resolve exact task identity represented by signed shared state.
    while abs(int(decision.value)) != global_id:  # Wait until coordinator processes this exact task despite runtime queue sorting.
        time.sleep(0.01)  # Poll tiny shared state without copying labels or predictions.
    return int(decision.value) == global_id  # Accept only positive exact-task decision as new best.


def create_feature_process_runtime_skip_state(process_context: Any, tasks: List[dict]) -> dict:
    """Create spawn-safe runtime skip flags indexed by real global combination ID."""

    max_global_id = max((int(task["global_id"]) for task in tasks if task.get("global_id") is not None), default=0)
    return {"lock": process_context.RLock(), "flags": process_context.Array("b", [0] * (max_global_id + 1), lock=False)}


def mark_feature_process_runtime_skip(skip_state: Optional[dict], global_id: Optional[int]) -> bool:
    """Mark one pending global ID as runtime-skipped for worker-side checks."""

    if skip_state is None or global_id is None:
        return False
    flags = skip_state["flags"]
    global_index = int(global_id)
    if global_index < 0 or global_index >= len(flags):
        return False
    with skip_state["lock"]:
        flags[global_index] = 1
    return True


def feature_process_runtime_skip_requested(task: dict, process_payload: dict) -> bool:
    """Return whether Telegram control marked this task skipped before fitting."""

    skip_state = process_payload.get("runtime_skip_state")
    if skip_state is None:
        return False
    global_index = int(task.get("global_id", 0))
    flags = skip_state["flags"]
    if global_index < 0 or global_index >= len(flags):
        return False
    with skip_state["lock"]:
        return bool(flags[global_index])


def feature_process_active_cancel_supported(task: dict) -> bool:
    """Return whether active skip can safely abort this task at public boundaries."""

    if task.get("augmentation_ratio") is not None:
        return True
    return task.get("classifier_name") in COOPERATIVE_CANCEL_CLASSIFIERS


def resolve_runtime_skip_command_target(command: Any, execution_id: str) -> Tuple[Optional[dict], str]:
    """Resolve one parsed skip command against the current execution registry."""

    if command.execution_id != execution_id:
        return None, "foreign_execution"
    if command.combination_id is not None:
        target = RUNTIME_COMBINATION_REGISTRY.get(execution_id, command.combination_id)
        return target, "not_found" if target is None else "matched"
    matches = RUNTIME_COMBINATION_REGISTRY.find_by_metadata(execution_id, command.metadata or {})
    if not matches:
        return None, "not_found"
    if len(matches) > 1:
        return {"matches": matches}, "ambiguous"
    return matches[0], "matched"


def handle_feature_process_runtime_skip_message(message: dict, execution_id: str, skip_state: dict, active_cancel_global_ids: Optional[set] = None) -> None:
    """Handle one configured-chat Telegram skip command for pending or safely cancellable active combinations."""

    text = str(message.get("text", "")).strip()
    if not text.startswith("skip "):
        return
    try:
        command = parse_skip_command(text)
        target, outcome = resolve_runtime_skip_command_target(command, execution_id)
        if outcome == "foreign_execution":
            return
        if outcome == "not_found":
            send_telegram_message(TELEGRAM_BOT, format_skip_ack("Unknown combination", command.execution_id, command.combination_id))
            return
        if outcome == "ambiguous":
            send_telegram_message(TELEGRAM_BOT, format_skip_ack("Ambiguous metadata target", command.execution_id, detail="Use combination=<global_id>"))
            return
        global_id = int(target["global_combination_id"])
        lifecycle_state = target.get("lifecycle_state")
        if lifecycle_state == REGISTRY_SKIPPED:
            send_telegram_message(TELEGRAM_BOT, format_skip_ack("Already skipped", execution_id, global_id))
            return
        if lifecycle_state == REGISTRY_COMPLETED:
            send_telegram_message(TELEGRAM_BOT, format_skip_ack("Already completed", execution_id, global_id))
            return
        if lifecycle_state == REGISTRY_FAILED:
            send_telegram_message(TELEGRAM_BOT, format_skip_ack("Already failed", execution_id, global_id))
            return
        if active_cancel_global_ids is not None and global_id in active_cancel_global_ids:
            send_telegram_message(TELEGRAM_BOT, format_skip_ack("Cancellation in progress", execution_id, global_id))
            return
        if lifecycle_state in {REGISTRY_STARTING, REGISTRY_ACTIVE}:
            if lifecycle_state == REGISTRY_ACTIVE and not feature_process_active_cancel_supported(target):
                send_telegram_message(TELEGRAM_BOT, format_skip_ack("Unsupported immediate cancellation", execution_id, global_id, detail="Execution continuing"))
                return
            if not mark_feature_process_runtime_skip(skip_state, global_id):
                send_telegram_message(TELEGRAM_BOT, format_skip_ack("Internal cancellation failure", execution_id, global_id, detail="Execution continuing"))
                return
            if active_cancel_global_ids is not None:
                active_cancel_global_ids.add(global_id)
            RUNTIME_COMBINATION_REGISTRY.update_state(execution_id, global_id, REGISTRY_SKIPPED, worker_pid=target.get("worker_pid"), last_event="telegram_active_cancel_requested")
            send_telegram_message(TELEGRAM_BOT, format_skip_ack("Cancellation accepted", execution_id, global_id, detail="Cancellation in progress"))
            return
        if lifecycle_state != "pending":
            send_telegram_message(TELEGRAM_BOT, format_skip_ack("Combination is not pending or active", execution_id, global_id, detail="Execution continuing"))
            return
        if not mark_feature_process_runtime_skip(skip_state, global_id):
            send_telegram_message(TELEGRAM_BOT, format_skip_ack("Unable to mark pending skip", execution_id, global_id))
            return
        RUNTIME_COMBINATION_REGISTRY.update_state(execution_id, global_id, REGISTRY_SKIPPED, last_event="telegram_skip_requested")
        send_telegram_message(TELEGRAM_BOT, format_skip_ack("Removed from pending execution", execution_id, global_id))
    except ValueError as error:
        send_telegram_message(TELEGRAM_BOT, format_skip_ack("Invalid command", execution_id, detail=str(error)))


def drain_feature_process_runtime_skip_messages(execution_id: str, skip_state: dict, active_cancel_global_ids: Optional[set] = None) -> None:
    """Drain validated inbound Telegram messages into pending skip flags."""

    if TELEGRAM_BOT is None:
        return
    for message in TELEGRAM_BOT.drain_inbound_messages():
        handle_feature_process_runtime_skip_message(message, execution_id, skip_state, active_cancel_global_ids)


def process_feature_process_task(task: dict, process_payload: dict, model_maps: dict, resource_state: dict, status_queue: Any, status_state: dict) -> None:  # Process one matrix-free task under a complete combination reservation
    """
    Process one feature-set task under final cache and computation serialization.

    :param task: Small feature-process task descriptor.
    :param process_payload: Small shared worker payload.
    :param model_maps: Process-local estimator prototype mappings.
    :param resource_state: Mutable current original, ratio, and cache resource state.
    :param status_queue: Multiprocessing queue carrying small progress records.
    :param status_state: Shared process-safe global and feature-local counters.
    :return: None.
    """

    combination_lock = None  # Track exact combination reservation for exception-safe release
    task_finished = False  # Prevent duplicate terminal status transitions
    if feature_process_runtime_skip_requested(task, process_payload):  # Honor Telegram pending skip before any cache, fit, or artifact path
        transition_feature_process_status(status_state, task, "skipped")  # Count skipped work without marking it successful
        finish_eta_pending_run_experiment(process_payload.get("eta_pending_run_experiments_state"), task)  # Remove skipped work from future pending-run estimates.
        status_queue.put({"status": "progress", "feature_set": process_payload["feature_set"], "global_id": task["global_id"], "event": "skipped", "pid": os.getpid(), **build_feature_process_task_status_fields(task)})  # Publish terminal skip without result metadata
        return  # Move to the next pending task without producing cache, metrics, or artifacts
    transition_feature_process_status(status_state, task, "started")  # Move this dequeued task atomically from pending to running
    status_queue.put({"status": "running", "feature_set": process_payload["feature_set"], "global_id": task["global_id"], "pending_queue_position": task.get("pending_queue_position"), "pid": os.getpid(), **build_feature_process_task_status_fields(task)})  # Report small current-task identity for abrupt-death accounting
    if feature_process_runtime_skip_requested(task, process_payload):  # Catch a command accepted while the worker was publishing starting state
        transition_feature_process_status(status_state, task, "skipped_running")  # Remove worker ownership before expensive work begins
        finish_eta_pending_run_experiment(process_payload.get("eta_pending_run_experiments_state"), task)  # Remove skipped work from future pending-run estimates.
        task_finished = True  # Prevent failure accounting after an intentional skip
        status_queue.put({"status": "progress", "feature_set": process_payload["feature_set"], "global_id": task["global_id"], "event": "skipped", "pid": os.getpid(), **build_feature_process_task_status_fields(task)})  # Publish terminal skip without result metadata
        return  # No cache, metrics, fit, prediction, or artifact persistence for skipped work
    global ACTIVE_METRIC_COMPARISON_BASELINES  # One persistent feature worker handles one task at a time.
    try:  # Keep exact reservation through final cache validation, computation, and durable persistence
        combination_lock = acquire_feature_process_combination_lock(task, process_payload)  # Block only duplicate computation of this exact cache identity
        model_prototype = model_maps[task["hyperparameters_enabled"]][task["classifier_name"]]  # Resolve the process-local estimator prototype
        log_feature_process_combination(task, status_state, "Final cache verification started")  # Announce required last cache read before any data load or fit
        cached_result, resource_state["cache_dict"] = reload_feature_process_task_cache(task, process_payload, model_prototype)  # Prevent duplicate work after concurrent cache updates
        if cached_result is not None:  # Recover a concurrently completed task without loading its combination data
            if task["augmentation_ratio"] is not None and resource_state["original_resources"] is not None:  # Release original matrices at a cached augmented-testing boundary
                cleanup_feature_process_original_resources(resource_state["original_resources"])  # Close mappings and delete only worker-owned original feature files
                resource_state["original_resources"] = None  # Clear released original resources
            if resource_state["active_ratio"] is not None and resource_state["active_ratio"] != task["augmentation_ratio"]:  # Release a prior ratio when the cached task enters another testing mode
                log_feature_process_combination(task, status_state, f"Augmentation ratio {resource_state['active_ratio']} release started")  # Announce prior ratio closure before changing modes
                cleanup_feature_process_ratio_data(resource_state["ratio_data"])  # Close prior shared ratio mappings without loading cached data
                resource_state["ratio_data"] = None  # Clear the released ratio mapping
                resource_state["active_ratio"] = None  # Clear the released ratio identity
                log_feature_process_combination(task, status_state, "Previous augmentation ratio release completed")  # Confirm previous mappings closed before continuing
            transition_feature_process_status(status_state, task, "cached")  # Count final cache recovery exactly once and clear running state
            finish_eta_pending_run_experiment(process_payload.get("eta_pending_run_experiments_state"), task)  # Remove recovered work from future pending-run estimates.
            task_finished = True  # Record terminal cache completion before noncritical logging
            log_feature_process_combination(task, status_state, "Cache recovery completed; fit and data loading skipped")  # Report truthful recovery and skip behavior
            publish_feature_process_result_event(task, process_payload, cached_result, "cached", status_queue)  # Preserve established cache notification semantics before leaving this combination
            return  # Release the reservation and move directly to the next feature-local task
        ACTIVE_METRIC_COMPARISON_BASELINES = find_metric_comparison_baselines(task, resource_state["cache_dict"])  # Snapshot comparison rows before fitting or inference.
        if task["augmentation_ratio"] is None:  # Load only original resources required for a pending fit
            publish_feature_process_training_start_event(task, process_payload, status_queue, status_state)  # Publish one non-cached original-data start event before data loading or fit begins.
            await_feature_process_notification_acknowledgement(task, process_payload)  # Let the coordinator send or isolate failure before expensive fitting starts.
            if feature_process_runtime_skip_requested(task, process_payload):  # Honor active skip accepted after training-start notification but before data loading
                raise RuntimeSkipRequested(f"Runtime skip requested before fit for active {task['classifier_name']}")
            if resource_state["ratio_data"] is not None:  # Release the previous augmentation ratio before returning to original fitting
                log_feature_process_combination(task, status_state, f"Augmentation ratio {resource_state['active_ratio']} release started")  # Announce exact previous ratio closure
                cleanup_feature_process_ratio_data(resource_state["ratio_data"])  # Drop the previous sampled augmented rows
                resource_state["ratio_data"] = None  # Clear the released ratio mapping
                resource_state["active_ratio"] = None  # Clear the released ratio identity
                log_feature_process_combination(task, status_state, "Previous augmentation ratio release completed")  # Confirm no ratio remains open before original data loading
            if resource_state["original_resources"] is None:  # Materialize this feature set once for consecutive original combinations
                log_feature_process_combination(task, status_state, "Original memmap data loading started")  # Announce exact required original resource loading
                resource_state["original_resources"] = prepare_feature_process_original_resources(process_payload)  # Open shared sources and build only this feature set's matrices
                log_feature_process_combination(task, status_state, "Original memmap data loading completed")  # Confirm exact required original resources are ready
            evaluation_output = evaluate_feature_process_original_task(task, process_payload, resource_state["original_resources"], model_prototype, resource_state["cache_dict"], status_state, status_queue)  # Fit, predict, calculate metrics, and retain exact artifact evidence locally.
        else:  # Fit a distinct model on the exact augmentation ratio and fixed original test partition.
            publish_feature_process_training_start_event(task, process_payload, status_queue, status_state)  # Notify Telegram that uncached augmented evaluation has started.
            await_feature_process_notification_acknowledgement(task, process_payload)  # Serialize start delivery without blocking indefinitely on Telegram.
            if feature_process_runtime_skip_requested(task, process_payload):
                raise RuntimeSkipRequested(f"Runtime skip requested before augmented evaluation for active {task['classifier_name']}")
            if resource_state["original_resources"] is None:  # Retain original split resources for augmented training and fixed test evaluation.
                log_feature_process_combination(task, status_state, "Original memmap data loading started")  # Report required original split reopening.
                resource_state["original_resources"] = prepare_feature_process_original_resources(process_payload)  # Materialize active feature representation from shared original split.
                log_feature_process_combination(task, status_state, "Original memmap data loading completed")  # Report original split readiness.
            if resource_state["active_ratio"] != task["augmentation_ratio"]:  # Replace the previous ratio instead of caching multiple ratios
                previous_ratio_active = resource_state["ratio_data"] is not None  # Record whether a previous ratio requires explicit closure
                if previous_ratio_active:  # Log closure only when a previous ratio is active
                    log_feature_process_combination(task, status_state, f"Augmentation ratio {resource_state['active_ratio']} release started")  # Announce previous ratio closure before opening another
                cleanup_feature_process_ratio_data(resource_state["ratio_data"])  # Release any previous sampled ratio before loading another
                resource_state["ratio_data"] = None  # Clear the released ratio mapping
                resource_state["active_ratio"] = None  # Clear prior ratio identity before opening another
                if previous_ratio_active:  # Confirm closure only when actual mappings existed
                    log_feature_process_combination(task, status_state, "Previous augmentation ratio release completed")  # Confirm previous ratio mappings are closed
                log_feature_process_combination(task, status_state, "Augmentation ratio data loading started")  # Announce exact current-ratio loading
                resource_state["ratio_data"] = load_feature_process_ratio_data(process_payload, float(task["augmentation_ratio"]))  # Load and sample only this required ratio
                resource_state["active_ratio"] = task["augmentation_ratio"]  # Record the one active reusable ratio
            original_test_rows = int(resource_state["original_resources"]["y_test"].shape[0])  # Resolve invariant held-out original test cardinality.
            task["expected_n_samples_test"] = original_test_rows  # Require cache rows to retain original held-out test count.
            log_feature_process_combination(task, status_state, f"Training augmentation source loaded; original held-out test rows={original_test_rows}")  # Report fixed evaluation partition evidence.
            evaluation_output = evaluate_feature_process_augmented_training_task(task, process_payload, resource_state["original_resources"], resource_state["ratio_data"], model_prototype, resource_state["cache_dict"], status_state, status_queue)  # Fit fresh ratio model and evaluate only original held-out test rows.
        if isinstance(evaluation_output, tuple) and len(evaluation_output) == 4:  # Accept production evaluator output containing local artifact evidence.
            result_entry, artifact_y_true, artifact_y_pred, artifact_label_classes = evaluation_output  # Unpack without copying large evaluation vectors across processes.
        else:  # Preserve focused tests and alternate evaluator targets returning only a result row.
            result_entry = cast(dict, evaluation_output)  # Retain legacy small result-only behavior outside production evaluation.
            artifact_y_true = artifact_y_pred = artifact_label_classes = None  # Mark exact evaluation evidence unavailable.
        if not task.pop("_retention_matrix_persisted", False) and artifact_y_true is not None and artifact_y_pred is not None and artifact_label_classes is not None:  # Require complete exact worker-local evidence; do not repeat a confirmed publication.
            persist_per_run_confusion_matrix_artifacts_safely(result_entry, artifact_y_true, artifact_y_pred, artifact_label_classes, process_payload["cache_ref_file"], process_payload["config"])  # Publish per-run matrices without vector transport or another prediction.
        transition_feature_process_status(status_state, task, "computed")  # Count durably persisted successful computation exactly once before noncritical cleanup
        finish_eta_pending_run_experiment(process_payload.get("eta_pending_run_experiments_state"), task)  # Remove persisted work from future pending-run estimates.
        task_finished = True  # Preserve completed status if later cleanup or logging fails
        new_best_decision = process_payload.get("new_best_decision")  # Resolve per-worker response state before publishing current completion.
        if new_best_decision is not None:  # Reset stale outcome because elapsed-time sorting may make global IDs nonmonotonic.
            with new_best_decision.get_lock():  # Serialize reset with coordinator decision publication.
                new_best_decision.value = 0  # Mark current task decision pending without transporting evaluation vectors.
        publish_feature_process_result_event(task, process_payload, result_entry, "computed", status_queue)  # Queue one coordinator-owned notification attempt before combination cleanup
        is_new_best = await_feature_process_new_best_decision(task, process_payload)  # Receive authoritative coordinator comparison while exact vectors remain worker-local.
        if is_new_best and artifact_y_true is not None and artifact_y_pred is not None and artifact_label_classes is not None:  # Persist only genuine new-best evidence with complete local inputs.
            persist_best_result_artifacts_safely(result_entry, artifact_y_true, artifact_y_pred, artifact_label_classes, process_payload["cache_ref_file"], process_payload["config"])  # Publish bundle without retraining, prediction, or vector transport.
        log_feature_process_combination(task, status_state, "Combination cleanup started")  # Announce combination-specific release after durable completion
        del result_entry, evaluation_output, artifact_y_true, artifact_y_pred, artifact_label_classes  # Drop result and exact evaluation evidence after optional artifact publication.
        gc.collect()  # Reclaim estimator, prediction, probability, metric, and temporary array memory
        log_feature_process_combination(task, status_state, "Combination cleanup completed")  # Confirm bounded cleanup before next task
    except RuntimeSkipRequested as error:  # Convert cooperative active cancellation into a skipped terminal state
        if not task_finished:  # Prevent completed or cached work from being recounted
            transition_feature_process_status(status_state, task, "skipped_running")  # Count active cancellation without success or failure
            finish_eta_pending_run_experiment(process_payload.get("eta_pending_run_experiments_state"), task)  # Remove skipped work from future pending-run estimates.
            task_finished = True  # Prevent failure accounting during propagation
            log_feature_process_combination(task, status_state, f"Combination skipped by Telegram control: {error}")  # Persist exact cancellation reason in logs
            status_queue.put({"status": "progress", "feature_set": process_payload["feature_set"], "global_id": task["global_id"], "event": "skipped", "pid": os.getpid(), **build_feature_process_task_status_fields(task)})  # Publish skipped terminal event without result metadata
        return  # Continue this worker's queue after safe cooperative cancellation
    except BaseException as error:  # Convert one active task exception into an exact failed transition
        if not task_finished:  # Prevent completed or cached work from being counted as failed
            transition_feature_process_status(status_state, task, "failed")  # Count failure without increasing completed
            task_finished = True  # Prevent duplicate failure transition during propagation
            log_feature_process_combination(task, status_state, f"Combination failed: {error}")  # Persist exact failure status before worker termination
        raise  # Preserve original task exception and traceback
    finally:  # Release this exact combination for another coordinator after every outcome
        ACTIVE_METRIC_COMPARISON_BASELINES = None  # Never leak comparison state into a later feature-local task.
        if combination_lock is not None:  # Close only a successfully acquired reservation descriptor
            combination_lock.close()  # Release exact-combination reservation after every outcome


def run_feature_set_process_worker(process_payload: dict, status_queue: Any, status_state: dict) -> None:  # Run one persistent spawned feature-set queue sequentially
    """Delegate to :func:`worker_lifecycle.run_feature_set_process_worker` with the active runtime."""
    return worker_lifecycle.run_feature_set_process_worker(
        process_payload, status_queue, status_state, _runtime=sys.modules[__name__],
    )


def validate_feature_process_payload(value: Any, path: str = "payload") -> None:  # Reject full matrices, frames, labels, or estimators from process payloads
    """
    Validate that a spawned process payload contains only small metadata.

    :param value: Payload value or nested container to validate.
    :param path: Diagnostic path for a rejected nested value.
    :return: None.
    """

    if isinstance(value, (np.ndarray, np.memmap, pd.DataFrame, pd.Series)):  # Reject every full in-memory data representation explicitly
        raise TypeError(f"Feature-process payload contains forbidden matrix data at {path}: {type(value).__name__}")  # Prevent accidental matrix pickling
    if hasattr(value, "fit") and hasattr(value, "get_params"):  # Reject estimator objects from spawned payloads
        raise TypeError(f"Feature-process payload contains forbidden estimator data at {path}: {type(value).__name__}")  # Require worker-local estimator reconstruction
    if isinstance(value, dict):  # Traverse small metadata mappings recursively
        for key, nested_value in value.items():  # Validate every mapping value
            validate_feature_process_payload(nested_value, f"{path}.{key}")  # Preserve the exact diagnostic path
    elif isinstance(value, (list, tuple)):  # Traverse small metadata sequences recursively
        for index, nested_value in enumerate(value):  # Validate every sequence value
            validate_feature_process_payload(nested_value, f"{path}[{index}]")  # Preserve the exact diagnostic path


def log_feature_process_tree(process_records: List[dict]) -> dict:  # Log feature workers separately from auxiliary OS children
    """Delegate to :func:`worker_lifecycle.log_feature_process_tree` with the active runtime."""
    return worker_lifecycle.log_feature_process_tree(
        process_records, _runtime=sys.modules[__name__],
    )


def resolve_feature_process_worker_capacity(pending_by_feature: dict, process_payload: dict) -> dict:  # Resolve safe simultaneous matrix-heavy worker capacity
    """Delegate to :func:`worker_lifecycle.resolve_feature_process_worker_capacity` with the active runtime."""
    return worker_lifecycle.resolve_feature_process_worker_capacity(
        pending_by_feature, process_payload, _runtime=sys.modules[__name__],
    )


def create_dynamic_feature_capacity_control(process_context: Any, capacity_decision: dict) -> dict:
    """Create shared dynamic capacity state for RAM-aware worker admission."""

    lock = process_context.RLock()
    return {"lock": lock, "condition": process_context.Condition(lock), "active_workers": process_context.Value("q", 0, lock=False), "reserve_bytes": int(capacity_decision["reserve_bytes"]), "pending_worker_count": int(capacity_decision["pending_worker_count"]), "largest_worker_bytes": int(capacity_decision["largest_worker_bytes"]), "hard_worker_cap": capacity_decision.get("hard_worker_cap")}


def resolve_dynamic_feature_capacity_limit(capacity_control: dict) -> dict:
    """Recalculate safe worker admission from current RAM."""

    memory_snapshot = psutil.virtual_memory()
    safe_available_bytes = max(0, int(getattr(memory_snapshot, "available", 0)) - int(capacity_control["reserve_bytes"]))
    largest_worker_bytes = max(0, int(capacity_control["largest_worker_bytes"]))
    pending_worker_count = max(1, int(capacity_control["pending_worker_count"]))
    admitted_worker_count = pending_worker_count if largest_worker_bytes == 0 else max(1, min(pending_worker_count, safe_available_bytes // largest_worker_bytes))
    hard_worker_cap = capacity_control.get("hard_worker_cap")
    if hard_worker_cap is not None:
        admitted_worker_count = min(admitted_worker_count, int(hard_worker_cap))
    return {"admitted_worker_count": int(admitted_worker_count), "safe_available_bytes": safe_available_bytes, "available_bytes": int(getattr(memory_snapshot, "available", 0))}


def acquire_dynamic_feature_capacity(capacity_control: dict, feature_set: str, worker_index: int, phase_ratio: Any) -> None:
    """Wait until current RAM permits another matrix-heavy worker."""

    with capacity_control["condition"]:
        while True:
            capacity_limit = resolve_dynamic_feature_capacity_limit(capacity_control)
            active_workers = int(capacity_control["active_workers"].value)
            if active_workers < int(capacity_limit["admitted_worker_count"]):
                capacity_control["active_workers"].value = active_workers + 1
                print(f"[RESOURCE CAPACITY] Feature Set={feature_set} | Worker Index={worker_index} | PID={os.getpid()} | State=Admitted | Ratio={phase_ratio} | Active Workers={active_workers + 1}/{capacity_limit['admitted_worker_count']} | Safe Available Bytes={capacity_limit['safe_available_bytes']} | Available Bytes={capacity_limit['available_bytes']}")
                sys.stdout.flush()
                return
            print(f"[RESOURCE CAPACITY] Feature Set={feature_set} | Worker Index={worker_index} | PID={os.getpid()} | State=Waiting | Ratio={phase_ratio} | Active Workers={active_workers}/{capacity_limit['admitted_worker_count']} | Safe Available Bytes={capacity_limit['safe_available_bytes']} | Available Bytes={capacity_limit['available_bytes']}")
            sys.stdout.flush()
            capacity_control["condition"].wait(timeout=30.0)


def release_dynamic_feature_capacity(capacity_control: dict) -> None:
    """Release one matrix-heavy worker slot and wake waiters for RAM recheck."""

    with capacity_control["condition"]:
        capacity_control["active_workers"].value = max(0, int(capacity_control["active_workers"].value) - 1)
        capacity_control["condition"].notify_all()


def execute_feature_set_processes(pending_by_feature: dict, process_payload: dict, tasks: List[dict], cached_results: dict, process_context: Any = None, process_target: Any = None) -> dict:  # Start, monitor, join, and close one persistent process per active feature set
    """Delegate to :func:`worker_lifecycle.execute_feature_set_processes` with the active runtime."""
    return worker_lifecycle.execute_feature_set_processes(
        pending_by_feature, process_payload, tasks, cached_results, process_context, process_target,
        _runtime=sys.modules[__name__],
    )


def collect_feature_process_results(tasks: List[dict], process_payload: dict) -> Tuple[List[dict], List[dict]]:  # Reload every final result in original global order and build comparisons
    """
    Collect final persistent-process results and augmentation comparisons.

    :param tasks: Complete ordered task descriptor list.
    :param process_payload: Small shared process payload.
    :return: Tuple of globally ordered result rows and comparison rows.
    """

    execution_id = ensure_execution_id(process_payload["config"])  # Resolve current execution identity for skipped-combination filtering
    skipped_global_ids = {global_id for (_, global_id), metadata in RUNTIME_COMBINATION_REGISTRY.snapshot(execution_id).items() if metadata.get("lifecycle_state") == REGISTRY_SKIPPED}  # Exclude runtime-skipped work from required persisted results
    final_cache = load_cache_results(process_payload["cache_ref_file"], config=process_payload["config"], notify_discovery=False)  # Reload the authoritative cache after all child transactions
    results_by_global_id = {}  # Accumulate exact final rows under original global identities
    results_by_mode = {}  # Group rows by HP and testing mode for existing comparison generation
    for task in tasks:  # Verify every dynamic plan combination exactly once
        if int(task["global_id"]) in skipped_global_ids:  # Runtime skip intentionally produces no successful row
            continue  # Preserve current-execution-only skip semantics without poisoning cache
        result_entry = feature_process_cache_result(task, final_cache, process_payload["attack_types_combined"])  # Recover the exact final shape-compatible row
        if result_entry is None:  # Reject a missing or incompatible final combination
            raise RuntimeError(f"Final cache is missing Global ID {task['global_id']}: {task['feature_set']} - {task['classifier_name']}")  # Surface exact missing identity
        results_by_global_id[task["global_id"]] = result_entry  # Preserve the original global ordering identity
        results_by_mode.setdefault((task["hyperparameters_enabled"], task["augmentation_ratio"]), {})[(task["feature_set"], task["classifier_name"])] = result_entry  # Build existing comparison input mappings
    ordered_results = [results_by_global_id[task["global_id"]] for task in tasks if int(task["global_id"]) not in skipped_global_ids]  # Restore the authoritative evaluation-plan order for successful work only
    comparison_results = []  # Accumulate existing ratio comparison rows across HP modes
    hp_modes = list(dict.fromkeys(task["hyperparameters_enabled"] for task in tasks))  # Preserve default-first hyperparameter mode order
    augmentation_ratios = list(dict.fromkeys(task["augmentation_ratio"] for task in tasks if task["augmentation_ratio"] is not None))  # Preserve configured ratio order
    for hyperparameters_enabled in hp_modes:  # Build comparisons within each matching hyperparameter mode
        original_results = results_by_mode.get((hyperparameters_enabled, None), {})  # Resolve this mode's original baseline mapping
        ratio_results = {ratio: results_by_mode.get((hyperparameters_enabled, ratio), {}) for ratio in augmentation_ratios if results_by_mode.get((hyperparameters_enabled, ratio), {})}  # Resolve only completed ratio mappings
        if not original_results or not ratio_results:  # Skip comparison generation when augmentation is absent
            continue  # Move to the next hyperparameter mode
        mode_comparisons = generate_ratio_comparison_report(original_results, ratio_results, config=process_payload["config"])  # Reuse unchanged comparison metric calculations and output
        hp_label = "Optimized Hyperparameters" if hyperparameters_enabled else "Default Hyperparameters"  # Resolve the comparison export mode label
        for comparison_row in mode_comparisons:  # Annotate every existing comparison row
            comparison_row["hyperparameter_mode"] = hp_label  # Preserve default and optimized comparison separation
        comparison_results.extend(mode_comparisons)  # Append this HP mode's unchanged comparison results
    return ordered_results, comparison_results  # Return exact global results and existing comparison output


def run_persistent_feature_set_grid(original_df: pd.DataFrame, file: str, source_files: List[str], attack_types_combined: Any, feature_names: List[Any], ga_selected_features: Any, pca_n_components: Any, rfe_selected_features: Any, hp_runs: List[Tuple[bool, dict, dict]], augmentation_file_paths: List[str], augmentation_ratios: List[float], evaluation_plan: List[Tuple[str, bool, Optional[float], str]], execution_mode_str: str, data_source_label: str, config: dict, extra_trees_selected_features: Any = None, plan_global_ids: Optional[dict] = None, canonical_total: Optional[int] = None, skip_summary: Optional[dict] = None) -> Tuple[List[dict], List[dict]]:  # Coordinate one cache-first persistent feature-set grid
    """Delegate to :func:`worker_lifecycle.run_persistent_feature_set_grid` with the active runtime."""
    _owned_original_df = [original_df]
    del original_df
    return worker_lifecycle.run_persistent_feature_set_grid(
        _owned_original_df, file, source_files, attack_types_combined, feature_names, ga_selected_features,
        pca_n_components, rfe_selected_features, hp_runs, augmentation_file_paths, augmentation_ratios,
        evaluation_plan, execution_mode_str, data_source_label, config, extra_trees_selected_features,
        plan_global_ids, canonical_total, skip_summary, _runtime=sys.modules[__name__],
    )


def create_grid_progress(total_steps, description):
    """
    Create mutable shared progress state for one complete HP/augmentation/feature/classifier grid.

    :param total_steps: Total number of grid steps expected in the progress bar
    :param description: Description displayed beside the tqdm progress bar
    :return: Dictionary containing total steps, current combination counter, and tqdm progress bar
    """

    return {
        "total_steps": total_steps,
        "current_combination": 1,
        "progress_bar": tqdm(total=total_steps, desc=description, file=sys.stdout, disable=not interactive_terminal_attached(sys.stdout)),  # Render shared grid progress interactively only on an attached terminal.
    }  # Return shared denominator, counter, and progress bar


def save_results_with_optional_suffix(file, results_list, suffix, base_filename_key, fallback_filename, use_stacking_subdir=False, config=None):
    """
    Save results to CSV with optional suffix-based filename.

    :param file: File path for determining output directory
    :param results_list: List of result dictionaries to save
    :param suffix: Combination suffix string
    :param base_filename_key: Config key for base filename
    :param fallback_filename: Default filename if config key not found
    :param use_stacking_subdir: Whether to use Stacking subdirectory
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        use_suffix = config.get("stacking", {}).get("use_suffix_filenames", False)  # Verify if suffix filenames are configured
        if use_suffix:  # If suffix-based files desired
            base = config.get("stacking", {}).get(base_filename_key, fallback_filename)  # Get base filename from config
            out_name = base.replace('.csv', f"{suffix}.csv")  # Compose suffixed filename
            dataset_root = resolve_dataset_root_path(str(file))  # Resolve suffixed export root from file or directory input.
            if use_stacking_subdir:  # If Stacking subdirectory should be used
                out_path = dataset_root / "Feature_Analysis" / "Stacking" / out_name  # Build path with Stacking subdir from dataset root.
            else:  # Without Stacking subdirectory
                out_path = dataset_root / "Feature_Analysis" / out_name  # Build path without Stacking subdir from dataset root.
            save_stacking_results(str(out_path), results_list, config=config)  # Save suffixed CSV
        else:  # Default single CSV with extra columns
            save_stacking_results(file, results_list, config=config)  # Save to default location
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def orchestrate_binary_combination(file, ga_sel, pca_n, rfe_sel, extra_trees_sel, base_models, hp_params_map, hyperparameters_enabled, feature_selection_enabled, data_augmentation_enabled, suffix, config=None):  # Orchestrate one legacy separate-file grid slice
    """Delegate to :func:`combined_orchestration.orchestrate_binary_combination` with the active runtime."""
    return combined_orchestration.orchestrate_binary_combination(
        file, ga_sel, pca_n, rfe_sel, extra_trees_sel, base_models, hp_params_map, hyperparameters_enabled,
        feature_selection_enabled, data_augmentation_enabled, suffix, config, _runtime=sys.modules[__name__],
    )


def execute_original_combined_files_evaluation(files_to_process, ga_sel, pca_n, rfe_sel, extra_trees_sel, base_models, hp_params_map, hyperparameters_enabled, feature_selection_enabled, suffix, config):  # Execute one legacy original combined-files grid slice
    """Delegate to :func:`combined_orchestration.execute_original_combined_files_evaluation` with the active runtime."""
    return combined_orchestration.execute_original_combined_files_evaluation(
        files_to_process, ga_sel, pca_n, rfe_sel, extra_trees_sel, base_models, hp_params_map,
        hyperparameters_enabled, feature_selection_enabled, suffix, config, _runtime=sys.modules[__name__],
    )


def execute_combined_files_augmentation(files_to_process, combined_df, attack_types, feature_names, ga_sel, pca_n, rfe_sel, extra_trees_sel, base_models, hp_params_map, hyperparameters_enabled, feature_selection_enabled, suffix, config):  # Execute legacy combined-files augmented ratios
    """Delegate to :func:`combined_orchestration.execute_combined_files_augmentation` with the active runtime."""
    return combined_orchestration.execute_combined_files_augmentation(
        files_to_process, combined_df, attack_types, feature_names, ga_sel, pca_n, rfe_sel, extra_trees_sel,
        base_models, hp_params_map, hyperparameters_enabled, feature_selection_enabled, suffix, config,
        _runtime=sys.modules[__name__],
    )


def orchestrate_combined_files_combination(files_to_process, ga_sel, pca_n, rfe_sel, extra_trees_sel, base_models, hp_params_map, hyperparameters_enabled, feature_selection_enabled, data_augmentation_enabled, suffix, config=None):  # Orchestrate one legacy combined-files grid slice
    """
    Orchestrate evaluation for a single combined files evaluation combination of FS/HP/DA flags.

    :param files_to_process: List of files to process
    :param ga_sel: GA selected features or None
    :param pca_n: PCA components or None
    :param rfe_sel: RFE selected features or None
    :param base_models: Dictionary of base models
    :param hp_params_map: Hyperparameters mapping
    :param hyperparameters_enabled: Whether hyperparameters were enabled
    :param feature_selection_enabled: Whether feature selection was enabled
    :param data_augmentation_enabled: Whether data augmentation was enabled
    :param suffix: Combination suffix string
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: "break" to abort mode loop, "continue" to skip combination, or None on success
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        status, data = execute_original_combined_files_evaluation(files_to_process, ga_sel, pca_n, rfe_sel, extra_trees_sel, base_models, hp_params_map, hyperparameters_enabled, feature_selection_enabled, suffix, config)  # Combine files, evaluate original dataset, and persist results
        if status != "ok":  # If evaluation did not succeed
            return status  # Propagate flow control signal to caller

        if data is None:  # Verify that data payload is present before unpacking
            print(f"{BackgroundColors.RED}Combined files evaluation returned no data for combo {suffix}.{Style.RESET_ALL}")
            return "break"  # Signal to break out of combination loop since we cannot proceed without the combined dataset and metadata

        combined_df, attack_types, feature_names = data  # Unpack evaluation results payload

        if data_augmentation_enabled:  # If augmentation requested
            augmentation_signal = execute_combined_files_augmentation(files_to_process, combined_df, attack_types, feature_names, ga_sel, pca_n, rfe_sel, extra_trees_sel, base_models, hp_params_map, hyperparameters_enabled, feature_selection_enabled, suffix, config)  # Run augmented experiments for all configured ratios
            if augmentation_signal is not None:  # If augmentation returned a flow control signal
                return augmentation_signal  # Propagate signal to caller

        del combined_df, data  # Release combined files evaluation data to free memory
        gc.collect()  # Force garbage collection to reclaim memory from combined files evaluation combination

        try:  # Attempt to remove the cache file now that all results are safely persisted to CSV
            combined_dataset_identity = resolve_combined_files_dataset_identity(files_to_process)  # Resolve canonical combined directory identity.
            remove_cache_file(combined_dataset_identity.rstrip("/"), config)  # Remove the directory-based cache once the full combined files evaluation is confirmed complete
        except Exception:  # If cache removal fails for any reason
            pass  # Proceed without failing the run since the CSV output is already written

        return None  # Signal success (no flow control change needed)
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def orchestrate_all_combinations(input_path, dataset_name=None, config=None):
    """Delegate to :func:`combined_orchestration.orchestrate_all_combinations` with the active runtime."""
    return combined_orchestration.orchestrate_all_combinations(
        input_path, dataset_name, config, _runtime=sys.modules[__name__],
    )


def execute_both_mode_pipeline(files_to_process, local_dataset_name, config=None):
    """Delegate to :func:`combined_orchestration.execute_both_mode_pipeline` with the active runtime."""
    return combined_orchestration.execute_both_mode_pipeline(
        files_to_process, local_dataset_name, config, _runtime=sys.modules[__name__],
    )


def execute_combined_files_mode_pipeline(files_to_process, local_dataset_name, config=None):
    """Delegate to :func:`combined_orchestration.execute_combined_files_mode_pipeline` with the active runtime."""
    return combined_orchestration.execute_combined_files_mode_pipeline(
        files_to_process, local_dataset_name, config, _runtime=sys.modules[__name__],
    )


def execute_binary_mode_pipeline(files_to_process, local_dataset_name, config=None):
    """
    Execute separate files evaluation classification pipeline only.

    :param files_to_process: List of file paths to process
    :param local_dataset_name: Name of the dataset being processed
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """

    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.BOLD}{BackgroundColors.CYAN}Execution Mode: SEPARATE FILES EVALUATION{Style.RESET_ALL}",
            config=config
        )  # Output execution mode

        for file_idx, file in enumerate(files_to_process, start=1):  # Iterate each file independently to avoid data leakage between files
            print(f"\n{BackgroundColors.BOLD}{BackgroundColors.CYAN}[DEBUG] [SEPARATE_FILES] [{file_idx}/{len(files_to_process)}] Evaluating file: {os.path.basename(file)}{Style.RESET_ALL}")  # Log file index and name
            send_telegram_message(TELEGRAM_BOT, [f"[SEPARATE_FILES] [{file_idx}/{len(files_to_process)}] Evaluating: {os.path.basename(file)}"])  # Notify Telegram about per-file evaluation start
            orchestrate_all_combinations(file, dataset_name=local_dataset_name, config=config)  # Orchestrate all combinations for separate files evaluation mode
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def process_files_in_path(input_path, dataset_name, config=None):
    """
    Processes all files in a given input path including file discovery and dataset combination.

    :param input_path: Directory path containing files to process
    :param dataset_name: Name of the dataset being processed
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        verbose_output(
            f"{BackgroundColors.GREEN}Processing files in path: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
            config=config
        )  # Output the verbose message

        if not verify_filepath_exists(input_path):  # If the input path does not exist
            verbose_output(
                f"{BackgroundColors.YELLOW}Skipping missing path: {BackgroundColors.CYAN}{input_path}{Style.RESET_ALL}",
                config=config
            )  # Output skip message
            return  # Exit function early
        
        csv_file = config.get("execution", {}).get("csv_file", None)  # Get CSV file override from config
        execution_mode = config.get("execution", {}).get("execution_mode", "both")  # Get execution mode from config (separate_files/combined_files/both, default: both)

        print(f"{BackgroundColors.BOLD}{BackgroundColors.CYAN}[DEBUG] Classification mode: {execution_mode}{Style.RESET_ALL}")  # Log the resolved classification mode

        write_memory_phase_event("before_combined_file_discovery", config=config, dataset_source=input_path, dataset_identity=dataset_name, event_outcome="starting")  # Publish file discovery start
        files_to_process = determine_files_to_process(csv_file, input_path, config=config)  # Determine which files to process
        write_memory_phase_event("after_combined_file_discovery", config=config, dataset_source=input_path, dataset_identity=dataset_name, source_file_count=len(files_to_process), source_files=[os.path.basename(str(path)) for path in files_to_process], event_outcome="completed")  # Publish file discovery completion
        if not config.get("stacking", {}).get("automl_only", False):  # Leave regular stacking results untouched in isolated AutoML mode.
            migrate_experiment_result_files_for_startup(input_path, files_to_process, execution_mode, config=config)  # Normalize active result storage before any experiment planning.

        local_dataset_name = dataset_name or get_dataset_name(input_path)  # Use provided dataset name or infer from path

        if execution_mode == "both":  # If BOTH execution modes are enabled (run separate files first, then combined files)
            print(f"{BackgroundColors.CYAN}[DEBUG] Running separate files and combined files classification pipelines sequentially{Style.RESET_ALL}")  # Log both mode execution
            execute_both_mode_pipeline(files_to_process, local_dataset_name, config=config)  # Run separate files + combined files pipelines sequentially
        elif execution_mode == "combined_files":  # If combined files evaluation execution mode is enabled
            print(f"{BackgroundColors.CYAN}[DEBUG] Running combined files evaluation classification pipeline{Style.RESET_ALL}")  # Log combined files evaluation pipeline start
            execute_combined_files_mode_pipeline(files_to_process, local_dataset_name, config=config)  # Run combined files evaluation pipeline only
        else:  # If separate files evaluation execution mode (default)
            print(f"{BackgroundColors.CYAN}[DEBUG] Running separate files evaluation classification pipeline{Style.RESET_ALL}")  # Log separate files evaluation pipeline start
            execute_binary_mode_pipeline(files_to_process, local_dataset_name, config=config)  # Run separate files evaluation pipeline only
    except Exception as e:
        print(str(e))
        report_stacking_execution_failure("Path processing failure", e, {"dataset": dataset_name, "dataset_path": input_path, "execution_mode": execution_mode if "execution_mode" in locals() else None})  # Notify before re-raising path processing failure
        raise


def process_dataset_paths(dataset_name, paths, config=None):
    """
    Processes all paths for a given dataset.

    :param dataset_name: Name of the dataset
    :param paths: List of paths to process for this dataset
    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        print(
            f"{BackgroundColors.BOLD}{BackgroundColors.GREEN}Processing dataset: {BackgroundColors.CYAN}{dataset_name}{Style.RESET_ALL}"
        )  # Print dataset name

        for input_path in paths:  # For each path in the dataset's paths list
            process_files_in_path(input_path, dataset_name, config=config)  # Process all files in  this path
    except Exception as e:
        print(str(e))
        report_stacking_execution_failure("Dataset path processing failure", e, {"dataset": dataset_name})  # Notify before re-raising dataset processing failure
        raise


def run_stacking_pipeline(config_path=None, **config_overrides):
    """
    Programmatic entry point for stacking classifier evaluation.
    
    Allows calling this module as a library with configuration overrides:
    
    Example:
        from stacking import run_stacking_pipeline
        
        # Using config file
        run_stacking_pipeline(config_path="custom_config.yaml")
        
        # Using direct parameter overrides
        run_stacking_pipeline(
            execution={\"verbose\": True, \"test_data_augmentation\": False},
            automl={\"enabled\": True, \"n_trials\": 100}
        )
    
    :param config_path: Path to configuration file (None for default config.yaml)
    :param config_overrides: Dictionary overrides for configuration
    :return: None
    """
    
    config = initialize_config(config_path=config_path, cli_args=None)  # Load base config
    
    for key, value in config_overrides.items():  # Iterate over provided overrides
        if isinstance(value, dict) and key in config:  # If override is dict and key exists
            config[key] = deep_merge_dicts(config[key], value)  # Deep merge override
        else:  # Direct override
            config[key] = value  # Set value directly
    
    initialize_logger(config=config)  # Setup logging
    
    main(config=config)  # Execute stacking pipeline


def to_seconds(obj):
    """
    Converts various time-like objects to seconds.
    
    :param obj: The object to convert (can be int, float, timedelta, datetime, etc.)
    :return: The equivalent time in seconds as a float, or None if conversion fails
    """
    
    try:
        return runtime_timing.to_seconds(obj)
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def calculate_execution_time(start_time, finish_time=None):
    """
    Calculate the execution time and return a human-readable string.

    :param start_time: The start time or duration value (datetime, timedelta, or numeric seconds).
    :param finish_time: Optional finish time; if None, start_time is treated as the total duration.
    :return: Human-readable execution time string formatted as days, hours, minutes, and seconds.
    """
    
    try:
        return runtime_timing.calculate_execution_time(
            start_time, finish_time, convert=to_seconds
        )
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def play_sound(config=None):
    """
    Play a sound when the program finishes and skip if the operating system is Windows.

    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None.
    """
    
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG

        current_os = platform.system()  # Get the current operating system
        if current_os == "Windows":  # If the current operating system is Windows
            return  # Do nothing
        
        sound_enabled = config.get("sound", {}).get("enabled", True)  # Get sound enabled flag from config
        if not sound_enabled:  # If sound is disabled
            return  # Do nothing
        
        sound_file = config.get("sound", {}).get("file", "./.assets/Sounds/NotificationSound.wav")  # Get sound file from config
        sound_commands = config.get("sound", {}).get("commands", {})  # Get sound commands from config

        if verify_filepath_exists(sound_file):  # If the sound file exists
            if current_os in sound_commands:  # If the platform.system() is in the sound_commands dictionary
                os.system(f"{sound_commands[current_os]} {sound_file}")  # Play the sound
            else:  # If the platform.system() is not in the sound_commands dictionary
                print(
                    f"{BackgroundColors.RED}The {BackgroundColors.CYAN}{current_os}{BackgroundColors.RED} is not in the {BackgroundColors.CYAN}sound_commands dictionary{BackgroundColors.RED}. Please add it!{Style.RESET_ALL}"
                )
        else:  # If the sound file does not exist
            print(
                f"{BackgroundColors.RED}Sound file {BackgroundColors.CYAN}{sound_file}{BackgroundColors.RED} not found. Make sure the file exists.{Style.RESET_ALL}"
            )
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def validate_and_resolve_dataset_path(dataset_path: str, config: dict) -> dict:
    """
    Validate the CLI dataset path and return an overridden datasets dictionary.

    :param dataset_path: Path to a dataset directory or single CSV file from CLI
    :param config: Configuration dictionary for fallback dataset name resolution
    :return: Dictionary mapping dataset name to list of paths
    """

    try:
        resolved = os.path.abspath(dataset_path)  # Resolve to absolute path

        if not verify_filepath_exists(resolved):  # Verify path existence before proceeding
            raise FileNotFoundError(f"Dataset path does not exist: {resolved}")  # Raise descriptive error for missing path

        dataset_name = get_dataset_name(resolved)  # Extract dataset name from resolved path

        if os.path.isfile(resolved):  # Verify if the path points to a single file
            if not resolved.lower().endswith(".csv"):  # Verify file has CSV extension
                raise ValueError(f"Dataset file must be a CSV: {resolved}")  # Raise error for non-CSV files
            print(f"{BackgroundColors.GREEN}[INFO] CLI --dataset-path resolved to single file: {BackgroundColors.CYAN}{resolved}{Style.RESET_ALL}")  # Log resolved file path
            config["execution"]["csv_file"] = resolved  # Set CSV file override for single-file processing
            return {dataset_name: [os.path.dirname(resolved)]}  # Return parent directory containing the file

        elif os.path.isdir(resolved):  # Verify if the path points to a directory
            print(f"{BackgroundColors.GREEN}[INFO] CLI --dataset-path resolved to directory: {BackgroundColors.CYAN}{resolved}{Style.RESET_ALL}")  # Log resolved directory path
            return {dataset_name: [resolved]}  # Return directory path as dataset entry

        else:  # Path exists but is neither file nor directory
            raise ValueError(f"Dataset path is neither a file nor directory: {resolved}")  # Raise error for unsupported path type
    except Exception as e:  # Catch any exception to ensure logging and Telegram alert
        print(str(e))  # Print error to terminal for server logs
        send_exception_via_telegram(type(e), e, e.__traceback__)  # Send full traceback via Telegram
        raise  # Re-raise to preserve original failure semantics


def log_resolved_configuration(config: dict) -> None:
    """Delegate to :func:`reporting_pipeline.log_resolved_configuration` with the active runtime."""
    return reporting_pipeline.log_resolved_configuration(
        config, _runtime=sys.modules[__name__],
    )


def build_telegram_pipeline_summary(config: Optional[dict], dataset_path: Optional[str] = None, dataset_name: Optional[str] = None, classification_mode: Optional[str] = None, attack_types_list: Optional[List[Any]] = None, include_attack_types: bool = False) -> List[str]:
    """
    Build a Telegram message bundle describing the pipeline that will run.

    :param config: Configuration dictionary.
    :param dataset_path: Optional dataset path being processed.
    :param dataset_name: Optional dataset name being processed.
    :param classification_mode: Optional classification mode string.
    :param attack_types_list: Optional list of attack types for combined-files evaluation.
    :param include_attack_types: Whether to include attack type details when provided.
    :return: List of Telegram message lines.
    """

    try:
        return notifications.build_telegram_pipeline_summary(
            config,
            dataset_path,
            dataset_name,
            classification_mode,
            attack_types_list,
            include_attack_types,
            CONFIG=CONFIG,
            FEATURE_PROCESS_START_METHOD=FEATURE_PROCESS_START_METHOD,
            classifier_catalog=classifier_catalog,
            ensure_execution_id=ensure_execution_id,
            resolve_cached_rerun_count=resolve_cached_rerun_count,
            validate_experiment_runs=validate_experiment_runs,
            validate_feature_set_workers=validate_feature_set_workers,
        )
    except Exception as e:
        print(str(e))
        send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def acquire_model_retention_session_lock(exclusive: bool) -> Any:
    """Coordinate maintenance with updated top-level runs in this checkout.

    An exclusive maintenance lock is deliberately nonblocking. Older versions,
    direct library callers and external model readers must be stopped manually.
    Do not remove the lock file: that would split flock coordination.
    """
    lock_path = Path(__file__).resolve().parent / "Logs" / ".stacking-model-retention.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        return lock
    except BaseException:
        lock.close()
        raise


def validate_retirement_matrix_evidence(row: dict, cache_directory: Path, class_names: List[str]) -> None:
    """Require all four artifacts and an exact count-derived metric fingerprint."""
    run = parse_persisted_experiment_run_value(row.get("experiment_run"))
    directory = cache_directory / f"Run-{run}-Confusion-Matrix"
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("canonical per-run confusion-matrix directory unavailable")
    prefix = build_confusion_matrix_artifact_prefix(row)
    paths = [directory / f"{prefix}-{suffix}" for suffix in ("confusion_matrix_raw.csv", "confusion_matrix_raw.png", "confusion_matrix_normalized_true.csv", "confusion_matrix_normalized_true.png")]
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("complete non-symlink confusion-matrix artifact set required")
    counts = load_validated_confusion_matrix_counts(paths[0], class_names)
    if int(counts.sum()) != row.get("n_samples_test"):
        raise ValueError("confusion-matrix sample count differs from the saved result")
    support = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts.astype(float), support, out=np.zeros_like(counts, dtype=float), where=support != 0)
    if not confusion_matrix_artifact_set_is_current(directory, prefix, counts, normalized, class_names):
        raise ValueError("confusion-matrix artifacts are incomplete or inconsistent")
    macro, per_class, fingerprint = load_confusion_matrix_recovery(paths[0], class_names)
    validate_recovered_aggregate_fingerprint(row, fingerprint)
    saved_macro = resolve_result_metric_float(row, "macro_f1_score")
    if saved_macro is None or not math.isclose(saved_macro, macro, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("macro F1 is missing or inconsistent")
    saved_per_class = normalize_artifact_identity_value(row.get("per_class_f1_scores"))
    derived_per_class = json.loads(per_class)
    if not isinstance(saved_per_class, list) or len(saved_per_class) != len(derived_per_class):
        raise ValueError("per-class F1 is missing or inconsistent")
    for saved, derived in zip(saved_per_class, derived_per_class):
        if not isinstance(saved, dict) or str(saved.get("class_label")) != str(derived["class_label"]) or not math.isclose(float(saved["f1_score"]), float(derived["f1_score"]), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("per-class F1 is inconsistent")


def validate_retirement_context(row: dict, reference: str, metadata: dict, config: dict) -> Tuple[dict, dict]:
    """Prove exact row-to-artifact identity without deserializing a fitted model."""
    context = extract_stacking_model_artifact_context(metadata)
    mode = row.get("experiment_mode")
    feature_slot = f"{row['feature_set']} - {row['hyperparameter_mode']}"
    if mode == "original_only":
        if not stacking_model_context_matches_result(row, reference, metadata, context):
            raise ValueError("original classifier provenance does not match the result")
    elif mode == "original_training_augmented_training":
        ratio = float(row["augmentation_ratio"])
        if not math.isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError("invalid augmentation ratio")
        feature_slot += f" - TrainAugmented@{int(ratio * 100)}%"
        if context.get("artifact_type") == "stacking_augmented_training_classifier":
            # Worker artifacts hash additional synthetic and split provenance.
            for key in ("experiment_mode", "augmentation_ratio", "synthetic_source_files", "original_split_identity"):
                context[key] = metadata[key]
            if context["experiment_mode"] != mode or context["augmentation_ratio"] != ratio or context["training_data"] != "original_training_plus_synthetic" or not context["synthetic_source_files"] or not context["original_split_identity"]:
                raise ValueError("worker augmented provenance is incomplete or differs")
            if context["feature_set"] != feature_slot.rsplit(" - TrainAugmented@", 1)[0]:
                raise ValueError("worker feature identity differs")
        elif context.get("artifact_type") == "stacking_original_trained_classifier" and context.get("training_data") == "original_only":
            # The supplied sequential implementation uses a legacy baseline-shaped
            # context with a ratio suffix. Require that exact historical convention.
            if context.get("feature_set") != feature_slot:
                raise ValueError("sequential augmented feature/ratio identity differs")
        else:
            raise ValueError("unknown augmented classifier artifact format")
        hp = {"Default Hyperparameters": "default", "Optimized Hyperparameters": "optimized"}.get(row["hyperparameter_mode"])
        params = normalize_artifact_identity_value(row.get("hyperparameters"))
        if not isinstance(params, dict):
            raise ValueError("missing effective model parameters")
        params = dict(params)
        params.pop("effective_training_configuration", None)
        if (context.get("schema_version") != 1 or context.get("dataset_path") != str(Path(reference).resolve())
                or context.get("execution_mode") != row.get("execution_mode")
                or context.get("experiment_run") != row.get("experiment_run")
                or context.get("model_name") != row.get("model_name")
                or context.get("model_class", "").rsplit(".", 1)[-1] != row.get("model")
                or context.get("hyperparameter_mode") != hp or hp is None
                or context.get("model_params") != normalize_metadata_for_json(params)
                or context.get("model_feature_names") != parse_historical_feature_names(row)
                or context.get("attack_types") != normalize_artifact_identity_value(row.get("attack_types_combined"))):
            raise ValueError("augmented classifier provenance does not match the result")
        if row.get("execution_mode") not in ("combined_files", "separate_files"):
            raise ValueError("unsupported execution mode")
        if row.get("classifier_type") != ("Stacking" if row.get("model_name") == "StackingClassifier" else "Individual"):
            raise ValueError("classifier type differs")
        if len(context["model_feature_names"]) != row.get("n_features"):
            raise ValueError("model feature count differs")
        combined = row.get("execution_mode") == "combined_files"
        source_entries = context.get("source_files")
        if not isinstance(source_entries, list) or not source_entries:
            raise ValueError("missing original source provenance")
        for index, source in enumerate(source_entries):
            source_path = Path(source["path"]).resolve(strict=True)
            stat = source_path.stat()
            if source.get("index") != index or not source_path.is_file() or source.get("size") != stat.st_size or source.get("mtime_ns") != stat.st_mtime_ns:
                raise ValueError("original source provenance differs")
            resolved_reference = Path(reference).resolve()
            if (combined and resolved_reference not in source_path.parents) or (not combined and (len(source_entries) != 1 or source_path != resolved_reference)):
                raise ValueError("source path differs from the dataset reference")
        for source in context.get("synthetic_source_files", []):
            source_path = Path(source["path"]).resolve(strict=True)
            stat = source_path.stat()
            if not source_path.is_file() or source.get("size") != stat.st_size or source.get("mtime_ns") != stat.st_mtime_ns:
                raise ValueError("synthetic source provenance differs")
        expected_source = f"TrainingAugmented@{int(ratio * 100)}%" + ("_CombinedFiles" if combined else "")
        if row.get("dataset") != resolve_canonical_dataset_identity(reference, combined) or row.get("data_source") != expected_source or not row.get("data_augmentation_enabled"):
            raise ValueError("augmented result identity differs")
    else:
        raise ValueError("legacy or unsupported experiment may still share a model")
    digest = hashlib.sha256(json.dumps(context, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
    if metadata.get("artifact_identity") != digest:
        raise ValueError("artifact context digest differs")
    dataset_name = build_filename_safe_dataset_identity(resolve_canonical_dataset_identity(reference, True)) if row["execution_mode"] == "combined_files" else os.path.basename(os.path.dirname(reference))
    paths = resolve_stacking_model_artifact_paths(dataset_name, reference, row["model_name"], feature_slot, context, config)
    if Path(paths["model_path"]).name != row.get("exported_model_filename") or metadata.get("model_artifact") != row.get("exported_model_filename"):
        raise ValueError("model basename does not match the exact deterministic identity")
    return context, paths


def prune_completed_classifier_models(reference: str, config: dict, *, apply: bool = False) -> dict:
    """Offline, explicit, fail-closed pruning of previously exported binaries.

    Caller must hold the exclusive session lock and stop older/other readers.
    Only uniquely linked, fully evaluated models with matching primary/backup
    rows and validated confusion matrices qualify. Preserve original metadata
    under a retired name and keep every CSV, backup, PCA and AutoML artifact.
    """
    if completed_classifier_requires_retention(config, "original_only"):
        raise ValueError("Pruning requires model retention, historical recovery, skip-train and explainability to be disabled")
    reference_path = Path(reference).expanduser()
    resolved_reference = reference_path.resolve(strict=True)
    reference = str(reference_path.absolute())  # Preserve cache identity's lexical path convention; provenance checks resolve separately.
    if not (resolved_reference.is_dir() or resolved_reference.is_file()):
        raise ValueError("Pruning requires a dataset directory or source file")
    legacy_path = get_cache_file_path(reference, config=config, experiment_run=1, legacy=True)
    cache_directory = Path(legacy_path).parent
    if cache_directory.is_symlink():
        raise ValueError("Refusing symlinked cache directory")
    # Do not migrate or repair historical files during destructive maintenance.
    discovered = discover_result_storage_files(legacy_path)
    run_numbers = sorted({run for _, run, legacy in discovered if not legacy})
    summary = {"eligible": 0, "deleted": 0, "bytes": 0, "retained": 0}
    # Include every discovered primary/backup/legacy reference in the ambiguity
    # index. If any snapshot cannot be parsed, do not delete anything.
    all_references = {}
    verified_rows = []
    snapshots = {}
    for path, run, legacy in discovered:
        if path.is_symlink():
            raise ValueError(f"Refusing symlinked result storage: {path}")
        _, rows = read_validated_cache_file(str(path), config=config, expected_experiment_run=run)
        if len(pd.read_csv(path)) != len(rows):
            raise ValueError(f"Refusing ambiguous duplicate cache rows: {path}")
        snapshots[str(path)] = rows
        for key, row in rows.items():
            filename = row.get("exported_model_filename")
            if isinstance(filename, str) and filename:
                all_references.setdefault(filename, set()).add((run, key))
    # The final CSV family can contain a legacy shared-model reference absent
    # from current cache snapshots. Treat those references as consumers too.
    final_config = copy.deepcopy(config)
    if Path(reference).is_dir():
        final_config.setdefault("stacking", {})["results_filename"] = final_config.get("stacking", {}).get("combined_files_results_filename", "Stacking_Classifiers_CombinedFiles_Results.csv")
    final_legacy = get_stacking_results_file_path(reference, config=final_config, experiment_run=1, legacy=True)
    for final_path, run, _ in discover_result_storage_files(str(final_legacy)):
        if final_path.is_symlink():
            raise ValueError(f"Refusing symlinked final result storage: {final_path}")
        frame = read_validated_final_results_file(str(final_path), config=final_config, expected_experiment_run=run)
        if len(pd.read_csv(final_path)) != len(frame):
            raise ValueError(f"Refusing ambiguous duplicate final result rows: {final_path}")
        for _, final_row in frame.iterrows():
            filename = final_row.get("exported_model_filename")
            if isinstance(filename, str) and filename:
                key = build_cache_identity_from_row(final_row)
                all_references.setdefault(filename, set()).add((run, key))
    for run in run_numbers:
        cache_path = get_cache_file_path(reference, config=config, experiment_run=run)
        primary, backup = snapshots.get(cache_path), snapshots.get(get_cache_backup_path(cache_path))
        if primary is None or backup is None:
            print(f"[MODEL PRUNE] Run {run}: retained; matching primary and backup are required.")
            continue
        for key, row in primary.items():
            if row == backup.get(key) and isinstance(row.get("exported_model_filename"), str):
                verified_rows.append((run, key, row))
    root = Path(get_stacking_output_dir(reference, config)) / "Models"
    if root.is_symlink():
        raise ValueError("Refusing symlinked Models directory")
    seen = set()
    for run, key, row in verified_rows:
        filename = row["exported_model_filename"]
        if filename in seen:
            continue
        seen.add(filename)
        try:
            if Path(filename).name != filename or not filename.endswith("_model.joblib") or all_references.get(filename) != {(run, key)}:
                raise ValueError("unsafe basename or shared/ambiguous result reference")
            validate_cache_result_payload(row, config=config)
            candidates = [directory / filename for directory in root.iterdir() if directory.is_dir() and (directory / filename).exists()] if root.is_dir() else []
            if len(candidates) != 1:
                raise ValueError("no unique existing classifier binary")
            model_path = candidates[0]
            metadata_path = model_path.with_name(filename[:-len("_model.joblib")] + "_meta.json")
            retired_path = metadata_path.with_suffix(".retired.json")
            if model_path.parent.is_symlink() or model_path.is_symlink() or metadata_path.is_symlink() or not model_path.is_file() or not metadata_path.is_file() or retired_path.is_symlink():
                raise ValueError("unsafe, incomplete or already retired artifact pair")
            # A model writer or loader also uses this exact directory lock.
            with acquire_stacking_artifact_lock(str(model_path.parent / ".artifacts.lock"), exclusive=True):
                pending_path = model_path.parent / f".{filename}.pending.json"
                if pending_path.exists() or pending_path.is_symlink():
                    raise ValueError("unresolved model export transaction")
                metadata = load_exact_artifact_json(metadata_path)
                if retired_path.exists() and (not retired_path.is_file() or load_exact_artifact_json(retired_path) != metadata):
                    raise ValueError("existing retirement receipt differs from the current artifact")
                context, paths = validate_retirement_context(row, reference, metadata, config)
                if Path(paths["model_path"]) != model_path.resolve() or Path(paths["metadata_path"]) != metadata_path.resolve():
                    raise ValueError("artifact is outside its exact expected directory")
                class_names = [str(label) for label in context["label_classes"]]
                validate_retirement_matrix_evidence(row, cache_directory, class_names)
                if not stacking_model_artifact_pair_is_valid(paths, context):
                    raise ValueError("model/metadata size or SHA-256 validation failed")
                size = model_path.stat().st_size
                summary["eligible"] += 1
                if apply:
                    # Keep a small immutable provenance record. Publish it first;
                    # interruption cannot erase both model and metadata evidence.
                    if not retired_path.exists():
                        write_stacking_pca_artifact_atomically(metadata, str(retired_path), "json")
                    sync_cache_parent_directory(str(retired_path))
                    model_path.unlink()
                    sync_cache_parent_directory(str(model_path))
                    summary["deleted"] += 1
                    summary["bytes"] += size
                    metadata_path.unlink()
                    sync_cache_parent_directory(str(metadata_path))
                else:
                    summary["bytes"] += size
                print(f"[MODEL PRUNE] {'Deleted' if apply else 'Would delete'} {model_path} ({size / 1024**3:.3f} GiB)")
        except Exception as exc:
            summary["retained"] += 1
            print(f"[MODEL PRUNE] Not fully retired: {filename}: {exc}")
    print(f"[MODEL PRUNE] {'APPLY' if apply else 'PREVIEW'} | {summary['eligible']} eligible | {summary['deleted']} deleted | {summary['bytes'] / 1024**3:.3f} GiB {'released logically' if apply else 'eligible'} | {summary['retained']} candidate(s) not fully retired")
    return summary


def main(config=None):
    """
    Main function.

    :param config: Configuration dictionary (uses global CONFIG if None)
    :return: None
    """
    if __name__ == "__main__":
        preflight_table_images()  # Verify image output before expensive computation.
    
    normal_completion = False  # Track whether the program reached successful explainability finalization.
    retention_lock = acquire_model_retention_session_lock(exclusive=False)
    try:
        if config is None:  # If no config provided
            config = CONFIG  # Use global CONFIG
        execution_id = ensure_execution_id(config)  # Preserve or create the one execution ID for this top-level run.
        telegram_module.EXECUTION_ID = execution_id  # Make early Telegram exception formatting use the same ID after setup.

        print(
            f"{BackgroundColors.CLEAR_TERMINAL}{BackgroundColors.BOLD}{BackgroundColors.GREEN}Welcome to the {BackgroundColors.CYAN}Classifiers Stacking{BackgroundColors.GREEN} program!{Style.RESET_ALL}\n"
        )  # Output the welcome message

        log_resolved_configuration(config=config)  # Log resolved dataset path and method toggle states
        start_memory_watcher(config=config)  # Start the single watcher sidecar before expensive source-file loading
        
        test_data_augmentation = config.get("execution", {}).get("test_data_augmentation", True)  # Get test augmentation flag from config
        augmentation_ratios = config.get("stacking", {}).get("augmentation_ratios", [0.25, 0.50, 0.75, 1.00])  # Get augmentation ratios from config

        if test_data_augmentation:  # If data augmentation testing is enabled
            print(
                f"{BackgroundColors.BOLD}{BackgroundColors.YELLOW}Training Data Augmentation: {BackgroundColors.CYAN}ENABLED{Style.RESET_ALL}"
            )  # Print augmentation enabled message
            print(
                f"{BackgroundColors.GREEN}Will compare original-only training against synthetic-augmented training on the same original held-out test at ratios: {BackgroundColors.CYAN}{[f'{int(r*100)}%' for r in augmentation_ratios]}{Style.RESET_ALL}\n"
            )  # Print augmentation ratios to be evaluated

        start_time = datetime.datetime.now()  # Get the start time of the program

        setup_telegram_bot(config=config, start_inbound_listener=True)  # Setup Telegram bot and top-level inbound listener if configured
        start_message = f"Starting Classifiers Stacking at {start_time.strftime('%Y-%m-%d %H:%M:%S')}"  # Build the isolated startup timestamp notification
        send_telegram_message(TELEGRAM_BOT, start_message)  # Send the startup timestamp as exactly one Telegram message

        _exec_mode = config.get("execution", {}).get("execution_mode", "both")  # Retrieve execution mode from config
        dataset_path_override = config.get("execution", {}).get("dataset_path", None)  # Retrieve CLI --dataset-path override

        if dataset_path_override is not None:  # Verify if CLI dataset path was provided
            datasets = validate_and_resolve_dataset_path(dataset_path_override, config=config)  # Validate and resolve CLI dataset path into datasets dict
        else:  # No CLI override, use config.yaml datasets
            datasets = config.get("dataset", {}).get("datasets", {})  # Get datasets from config

        dataset_names = ", ".join(str(name) for name in datasets.keys())  # Consolidate every resolved dataset name for one startup configuration message
        dataset_paths = [path for paths in datasets.values() for path in (paths if isinstance(paths, list) else [paths])]  # Flatten resolved dataset paths without changing processing inputs
        dataset_paths_display = ", ".join(os.path.relpath(str(path)) for path in dataset_paths)  # Format resolved paths consistently with existing startup output
        configuration_lines = build_telegram_pipeline_summary(config, dataset_path=dataset_paths_display, dataset_name=dataset_names, classification_mode=_exec_mode)  # Build the complete resolved pipeline configuration once
        configuration_message = "\n".join(configuration_lines)  # Consolidate configuration lines under one device and script prefix
        send_telegram_message(TELEGRAM_BOT, configuration_message)  # Send all startup configuration as exactly one Telegram message
        threads_limit = set_threads_limit_based_on_ram(config=config)  # Apply resource limits only after both consolidated startup notifications

        for dataset_name, paths in datasets.items():  # For each dataset in the datasets dictionary
            dataset_name = str(dataset_name).strip()  # Normalize dataset name by removing leading and trailing spaces
            paths = [p.strip() if isinstance(p, str) else p for p in paths] if isinstance(paths, list) else paths  # Normalize paths list by stripping each string entry
            process_dataset_paths(dataset_name, paths, config=config)  # Process all paths for this dataset

        finalize_pending_explainability_jobs(config=config, terminate=False)  # Wait for asynchronous explainability artifacts before final program reporting
        normal_completion = True  # Mark successful explainability finalization before final success reporting.

        finish_time = datetime.datetime.now()  # Get the finish time of the program
        print(
            f"\n{BackgroundColors.GREEN}Start time: {BackgroundColors.CYAN}{start_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{BackgroundColors.GREEN}Finish time: {BackgroundColors.CYAN}{finish_time.strftime('%d/%m/%Y - %H:%M:%S')}\n{BackgroundColors.GREEN}Execution time: {BackgroundColors.CYAN}{calculate_execution_time(start_time, finish_time)}{Style.RESET_ALL}"
        )  # Output the start and finish times
        print(
            f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Program finished.{Style.RESET_ALL}"
        )  # Output the end of the program message

        send_telegram_message(TELEGRAM_BOT, [f"Finished Classifiers Stacking at {finish_time.strftime('%Y-%m-%d %H:%M:%S')} | Execution time: {calculate_execution_time(start_time, finish_time)}"])  # Send Telegram message indicating finish
        finalize_memory_watcher(config=config, phase="normal_completion", event_outcome="completed")  # Publish normal watcher terminal phase
        
        play_sound_enabled = config.get("sound", {}).get("enabled", True)  # Get play sound flag from config
        if play_sound_enabled:  # If play sound is enabled
            atexit.register(play_sound, config=config)  # Register the play_sound function to be called when the program finishes
    except MemoryError as e:  # Handle top-level memory errors with watcher terminal metadata
        write_memory_phase_event("memory_error", config=config, event_outcome=str(e))  # Publish top-level memory error phase
        finalize_memory_watcher(config=config, phase="abnormal_completion", event_outcome=f"memory_error:{e}")  # Publish abnormal watcher terminal phase
        print(str(e))  # Print memory error to terminal logs
        report_stacking_execution_failure("Main memory failure", e, {"execution_mode": config.get("execution", {}).get("execution_mode") if config else None})  # Notify before re-raising top-level memory failure
        raise  # Preserve original MemoryError behavior
    except Exception as e:
        finalize_memory_watcher(config=config, phase="abnormal_completion", event_outcome=str(e))  # Publish abnormal watcher terminal phase
        print(str(e))
        report_stacking_execution_failure("Main pipeline failure", e, {"execution_mode": config.get("execution", {}).get("execution_mode") if config else None})  # Notify before re-raising top-level pipeline failure
        raise
    finally:  # Always finalize queued explainability work before leaving main
        try:
            finalize_memory_watcher(config=config, phase="abnormal_completion", event_outcome="leaving_main_without_normal_completion")  # Publish abnormal terminal phase if no earlier terminal event exists
            finalize_pending_explainability_jobs(config=config, terminate=not normal_completion)  # Finalize or terminate asynchronous explainability work before main exits
        finally:
            try:  # Stop only the top-level inbound listener owned by this process
                if TELEGRAM_BOT is not None:  # Listener exists only when Telegram setup succeeded
                    TELEGRAM_BOT.stop_inbound_listener()  # Stop long-polling before final cleanup leaves main
            except Exception:  # Keep shutdown cleanup from changing pipeline outcome
                pass  # Preserve original main result
            try:
                cleanup_tracked_feature_source_directories(config=config)  # Retry exact current-run spill cleanup after every normal, failed, or interrupted execution
            finally:
                retention_lock.close()


if __name__ == "__main__":
    """
    This is the standard boilerplate that calls the main() function.

    :return: None
    """
    
    try:  # Protect top-level execution to ensure errors are reported and notified
        cli_args = parse_cli_args()  # Parse command-line arguments into namespace
        set_runtime_process_name(cli_args.process_name, script_path=__file__)  # Apply immediate CLI or generated htop identity before configuration and logging initialization.
        config = initialize_config(config_path=cli_args.config, cli_args=cli_args)  # Merge configuration from file and CLI
        set_runtime_process_name(cli_args.process_name, script_path=__file__, config=config)  # Re-apply with merged config so config.yaml can override only when CLI omitted the process name.
        CURRENT_RUNTIME_PROCESS_NAME = resolve_runtime_process_name(cli_args.process_name, script_path=__file__, config=config)  # Preserve one exact resolved runtime title for spawned children.
        if getattr(cli_args, "prune_completed_models", None):
            with acquire_model_retention_session_lock(exclusive=True):
                prune_completed_classifier_models(cli_args.dataset_path, config, apply=cli_args.prune_completed_models == "apply")
            raise SystemExit(0)  # Maintenance never starts training or truncates its log.
        initialize_logger(config=config)  # Initialize logger and redirect stdout/stderr to logger
        try:  # Run main and handle user interrupts separately
            main(config=config)  # Invoke main business logic for stacking pipeline
        except KeyboardInterrupt:  # Handle user-initiated interrupts with friendly notification
            try:  # Attempt graceful interrupt notification and cleanup
                print("Execution interrupted by user (KeyboardInterrupt)")  # Inform terminal about user interrupt
                send_telegram_message(TELEGRAM_BOT, ["Stacking pipeline interrupted by user (KeyboardInterrupt)"])  # Notify via Telegram about interrupt
            except Exception:  # Ignore failures sending interrupt notification to avoid masking the interrupt
                pass  # No-op on notification failure
            try:  # Best-effort logger flush/close during interrupt handling
                if logger is not None:  # Only flush/close if logger exists
                    logger.flush()  # Flush pending log writes
                    logger.close()  # Close the logger file handle
            except Exception:  # Ignore logger cleanup errors during interrupt handling
                pass  # Continue to re-raise the interrupt
            raise  # Re-raise KeyboardInterrupt to preserve original exit semantics
    except BaseException as e:  # Catch everything (including SystemExit) and report
        if isinstance(e, SystemExit) and getattr(e, "code", None) in (None, 0):  # Preserve expected successful CLI exits without error notification
            raise  # Re-raise normal SystemExit success
        try:  # Try to log and notify about the fatal error
            print(f"Fatal error: {e}")  # Print the exception message to terminal for visibility
            report_stacking_execution_failure("Module entry-point failure", e, {"execution_mode": config.get("execution", {}).get("execution_mode") if "config" in locals() and config else None})  # Notify before re-raising module-level failure
        except Exception:  # If notification fails, attempt to print traceback to stderr as fallback
            try:  # Attempt fallback traceback printing for diagnostics
                traceback.print_exc()  # Print full traceback to stderr as a fallback notification
            except Exception:  # Ignore failures of the fallback printing to avoid cascading errors
                pass  # No further fallback available
        try:  # Attempt best-effort logger cleanup after fatal error
            if logger is not None:  # Only flush/close if logger initialized
                logger.flush()  # Flush pending log writes
                logger.close()  # Close the logger file handle
        except Exception:  # Ignore logger cleanup errors to avoid masking the primary failure
            pass  # No-op on cleanup failure
        raise  # Re-raise the original exception to preserve non-zero exit code and behavior
